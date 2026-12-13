#!/usr/bin/env python3
"""
Forex setup scanner -> phone push notifications (via ntfy.sh).

Scans major pairs every few minutes on 15-minute candles for three setups:
  1. Trend pullback  (EMA50/EMA200 trend + pullback to EMA50 + RSI turn)
  2. Session breakout (close beyond the Asian-session range during London/NY hours)
  3. S/R rejection   (wick rejection at prior-day high/low or recent swing levels)

It flags rule-based setups. It does NOT predict profit. Backtest and paper trade first.

Setup:
  pip install yfinance pandas requests
  export NTFY_TOPIC="pick-a-long-random-string"   # then subscribe to it in the ntfy phone app
  python forex_scanner.py --test    # sends a test push
  python forex_scanner.py           # runs forever
  python forex_scanner.py --once    # one scan, then exit
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import yfinance as yf

PAIRS = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "USD/CHF": "USDCHF=X",
    "AUD/USD": "AUDUSD=X",
    "USD/CAD": "USDCAD=X",
    "NZD/USD": "NZDUSD=X",
    "EUR/JPY": "EURJPY=X",
    "GBP/JPY": "GBPJPY=X",
    "EUR/GBP": "EURGBP=X",
}

# Crypto trades 24/7, so these are scanned through the weekend too.
CRYPTO = {
    "BTC/USD": "BTC-USD",
    "ETH/USD": "ETH-USD",
    "SOL/USD": "SOL-USD",
    "XRP/USD": "XRP-USD",
}

SCAN_EVERY_SECONDS = 300
STATE_FILE = "sent_alerts.json"
NTFY_TOPIC = os.environ.get("NTFY_TOPIC")


# ---------- indicators ----------
def add_indicators(df):
    df = df.copy()
    df["ema50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["Close"].ewm(span=200, adjust=False).mean()
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, 1e-12)
    df["rsi"] = 100 - 100 / (1 + rs)
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    return df


def fetch(ticker):
    df = yf.download(ticker, period="10d", interval="15m", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df = df.iloc[:-1]  # drop the still-forming candle
    if len(df) < 250:
        return None
    return add_indicators(df)


# ---------- setups ----------
def trend_pullback(df):
    last, prev = df.iloc[-1], df.iloc[-2]
    atr = last["atr"]
    out = []
    if last["ema50"] > last["ema200"]:
        if (
            last["Low"] <= last["ema50"] + 0.25 * atr
            and last["Close"] > last["ema50"]
            and 40 <= last["rsi"] <= 55
            and last["rsi"] > prev["rsi"]
        ):
            e = last["Close"]
            out.append(dict(setup="Trend pullback", side="LONG", entry=e, stop=e - 1.5 * atr,
                            target=e + 3 * atr, key=str(df.index[-1]),
                            note="Uptrend, dipped to EMA50, RSI turning up"))
    elif last["ema50"] < last["ema200"]:
        if (
            last["High"] >= last["ema50"] - 0.25 * atr
            and last["Close"] < last["ema50"]
            and 45 <= last["rsi"] <= 60
            and last["rsi"] < prev["rsi"]
        ):
            e = last["Close"]
            out.append(dict(setup="Trend pullback", side="SHORT", entry=e, stop=e + 1.5 * atr,
                            target=e - 3 * atr, key=str(df.index[-1]),
                            note="Downtrend, rallied to EMA50, RSI turning down"))
    return out


def session_breakout(df):
    last, prev = df.iloc[-1], df.iloc[-2]
    now = df.index[-1]
    if not (7 <= now.hour <= 15):  # London through early NY, UTC
        return []
    day = now.normalize()
    asian = df[(df.index >= day) & (df.index < day + timedelta(hours=7))]
    if len(asian) < 20:
        return []
    hi, lo = asian["High"].max(), asian["Low"].min()
    mid = (hi + lo) / 2
    atr = last["atr"]
    out = []
    e = last["Close"]
    if e > hi and prev["Close"] <= hi:
        stop = min(mid, e - atr)
        out.append(dict(setup="Asian range breakout", side="LONG", entry=e, stop=stop,
                        target=e + 2 * (e - stop), key=f"{day.date()}|L",
                        note="Closed above Asian-session high"))
    elif e < lo and prev["Close"] >= lo:
        stop = max(mid, e + atr)
        out.append(dict(setup="Asian range breakout", side="SHORT", entry=e, stop=stop,
                        target=e - 2 * (stop - e), key=f"{day.date()}|S",
                        note="Closed below Asian-session low"))
    return out


def key_levels(df, atr):
    today = df.index[-1].normalize()
    prev_day = df[(df.index >= today - timedelta(days=1)) & (df.index < today)]
    levels = []
    if not prev_day.empty:
        levels += [prev_day["High"].max(), prev_day["Low"].min()]
    recent = df.iloc[-288:]  # ~3 days of 15m candles
    highs, lows = recent["High"].values, recent["Low"].values
    for i in range(5, len(recent) - 5):
        if highs[i] == highs[i - 5:i + 6].max():
            levels.append(highs[i])
        if lows[i] == lows[i - 5:i + 6].min():
            levels.append(lows[i])
    levels.sort()
    merged = []
    for lv in levels:  # merge levels closer than 0.3 ATR
        if not merged or lv - merged[-1] > 0.3 * atr:
            merged.append(lv)
    return merged


def sr_rejection(df):
    last = df.iloc[-1]
    atr = last["atr"]
    body = max(abs(last["Close"] - last["Open"]), atr * 0.05)
    lower_wick = min(last["Open"], last["Close"]) - last["Low"]
    upper_wick = last["High"] - max(last["Open"], last["Close"])
    out = []
    for lv in key_levels(df, atr):
        if (lower_wick >= 2 * body and last["Close"] > last["Open"] and last["Close"] > lv
                and lv - 0.3 * atr <= last["Low"] <= lv + 0.2 * atr):
            e = last["Close"]
            stop = last["Low"] - 0.3 * atr
            out.append(dict(setup="Support rejection", side="LONG", entry=e, stop=stop,
                            target=e + 2 * (e - stop), key=str(df.index[-1]),
                            note=f"Bullish wick rejection at {lv:.6g}"))
            break
        if (upper_wick >= 2 * body and last["Close"] < last["Open"] and last["Close"] < lv
                and lv - 0.2 * atr <= last["High"] <= lv + 0.3 * atr):
            e = last["Close"]
            stop = last["High"] + 0.3 * atr
            out.append(dict(setup="Resistance rejection", side="SHORT", entry=e, stop=stop,
                            target=e - 2 * (stop - e), key=str(df.index[-1]),
                            note=f"Bearish wick rejection at {lv:.6g}"))
            break
    return out


# ---------- alerts ----------
def push(title, body, priority="default"):
    if not NTFY_TOPIC:
        print("NTFY_TOPIC not set.")
        return
    try:
        requests.post(
            f"https://ntfy.sh/{NTFY_TOPIC}",
            data=body.encode("utf-8"),
            headers={"Title": title, "Priority": priority, "Tags": "chart_with_upwards_trend"},
            timeout=10,
        )
    except requests.RequestException as exc:
        print("Push failed:", exc)


def load_state():
    try:
        with open(STATE_FILE) as f:
            return set(json.load(f))
    except (FileNotFoundError, json.JSONDecodeError):
        return set()


def save_state(sent):
    with open(STATE_FILE, "w") as f:
        json.dump(sorted(sent)[-2000:], f)


def market_open():
    n = datetime.now(timezone.utc)
    wd = n.weekday()
    if wd == 5:
        return False
    if wd == 4 and n.hour >= 22:
        return False
    if wd == 6 and n.hour < 22:
        return False
    return True


def scan_once(sent):
    instruments = dict(CRYPTO)
    if market_open():
        instruments.update(PAIRS)
    else:
        print("Forex closed: scanning crypto only.")
    for name, ticker in instruments.items():
        try:
            df = fetch(ticker)
            if df is None:
                print(f"{name}: no data")
                continue
            dec = 2 if name in CRYPTO else (3 if "JPY" in name else 5)
            found = trend_pullback(df) + session_breakout(df) + sr_rejection(df)
            for s in found:
                uid = f"{name}|{s['setup']}|{s['side']}|{s['key']}"
                if uid in sent:
                    continue
                sent.add(uid)
                risk = abs(s["entry"] - s["stop"])
                reward = abs(s["target"] - s["entry"])
                body = (
                    f"{s['note']}\n"
                    f"Entry ~{s['entry']:.{dec}f}\n"
                    f"Stop {s['stop']:.{dec}f}\n"
                    f"Target {s['target']:.{dec}f} (R:R {reward / risk:.1f})\n"
                    f"15m candle closed {df.index[-1].strftime('%H:%M')} UTC"
                )
                if os.environ.get("REVIEW_ALERTS") == "1":
                    try:
                        from chart_review import review_df
                        body += "\n\nAI second opinion:\n" + review_df(df, name, s)
                    except Exception as exc:
                        print("Chart review skipped:", exc)
                title = f"{name} {s['side']} - {s['setup']}"
                print(title, "|", body.replace("\n", " | "))
                push(title, body, "high")
            time.sleep(1.5)  # be polite to the data source
        except Exception as exc:  # keep scanning other pairs
            print(f"{name}: error {exc}")
    save_state(sent)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="scan once and exit")
    ap.add_argument("--test", action="store_true", help="send a test push and exit")
    args = ap.parse_args()

    if not NTFY_TOPIC:
        sys.exit("Set NTFY_TOPIC first, e.g. export NTFY_TOPIC=my-long-random-topic")
    if args.test:
        push("Forex scanner test", "If you can read this, push alerts work.")
        return

    sent = load_state()
    if args.once:
        scan_once(sent)
        return
    push("Scanner started", f"Watching {len(PAIRS)} forex pairs (weekdays) and {len(CRYPTO)} crypto pairs (24/7) on 15m candles.")
    while True:
        scan_once(sent)
        time.sleep(SCAN_EVERY_SECONDS)


if __name__ == "__main__":
    main()
