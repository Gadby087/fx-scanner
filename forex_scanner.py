#!/usr/bin/env python3
"""
Forex & Crypto setup scanner -> phone push notifications (via ntfy.sh).
Supports modes: scalping, intraday, selective, adaptive, all.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf

try:
    from signal_logger import append_signal_log
except ImportError:
    def append_signal_log(plan: dict) -> None:
        return None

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

MACRO_REFS = {
    "DXY": "DX-Y.NYB",
    "GOLD": "GC=F",
    "US10Y": "^TNX",
}

CRYPTO = {
    "BTC/USD": "BTC-USD",
    "ETH/USD": "ETH-USD",
    "SOL/USD": "SOL-USD",
    "XRP/USD": "XRP-USD",
}

MODE_CONFIGS = {
    "scalping": {
        "allowed_sessions": {"LONDON", "OVERLAP"},
        "min_rr": 1.5,
        "sl_atr": 1.2,
        "tp_atr": 1.8,
        "cooldown_hours": 2,
        "min_score": 0.65,
        "min_vol_ratio": 0.85,
    },
    "intraday": {
        "allowed_sessions": {"LONDON", "OVERLAP", "NY"},
        "min_rr": 2.0,
        "sl_atr": 1.5,
        "tp_atr": 3.0,
        "cooldown_hours": 6,
        "min_score": 0.70,
        "min_vol_ratio": 0.80,
    },
    "selective": {
        "allowed_sessions": {"LONDON", "OVERLAP", "NY"},
        "min_rr": 2.5,
        "sl_atr": 1.5,
        "tp_atr": 3.75,
        "cooldown_hours": 24,
        "min_score": 0.80,
        "min_vol_ratio": 0.90,
    },
    "adaptive": {
        "allowed_sessions": {"LONDON", "OVERLAP", "NY", "ASIA"},
        "min_rr": 1.8,
        "sl_atr": 1.4,
        "tp_atr": 2.52,
        "cooldown_hours": 4,
        "min_score": 0.68,
        "min_vol_ratio": 0.75,
    },
}

SCAN_EVERY_SECONDS = 300
STATE_FILE = "sent_alerts.json"
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "").strip()
NTFY_SERVER = os.environ.get("NTFY_SERVER", "https://ntfy.sh").rstrip("/")


def get_session_info(now_utc: datetime) -> dict:
    hour = now_utc.hour
    weekday = now_utc.weekday()  # Mon=0 .. Sun=6
    is_fx_weekend = (
        (weekday == 4 and hour >= 22)
        or (weekday == 5)
        or (weekday == 6 and hour < 22)
    )
    is_rollover = hour in (21, 22)

    if 12 <= hour < 16:
        session = "OVERLAP"
    elif 7 <= hour < 16:
        session = "LONDON"
    elif 12 <= hour < 21:
        session = "NY"
    else:
        session = "ASIA"

    return {
        "session": session,
        "is_fx_weekend": is_fx_weekend,
        "is_rollover": is_rollover,
    }


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["ema200"] = out["Close"].ewm(span=200, adjust=False).mean()

    delta = out["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, 1e-12)
    out["rsi"] = 100 - 100 / (1 + rs)

    prev_close = out["Close"].shift(1)
    tr = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - prev_close).abs(),
            (out["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    atr_base = out["atr"].rolling(50, min_periods=20).mean().replace(0, np.nan)
    out["vol_ratio"] = (out["atr"] / atr_base).fillna(1.0)
    out["ema_slope"] = out["ema50"].diff(5) / out["atr"].replace(0, np.nan)
    return out


def fetch_ohlcv(ticker: str, period: str = "30d", interval: str = "15m") -> pd.DataFrame:
    raw = yf.download(
        ticker,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=False,
        threads=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(set(raw.columns)):
        return pd.DataFrame()
    df = raw.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(df) < 220:
        return pd.DataFrame()
    return add_indicators(df)


def compute_macro_bias(macro_dfs: dict) -> dict:
    bias = {}
    for name, df in macro_dfs.items():
        if df is None or len(df) < 10:
            bias[name] = 0
            continue
        c_now = float(df["Close"].iloc[-2])
        c_prev = float(df["Close"].iloc[-6])
        if c_prev <= 0:
            bias[name] = 0
            continue
        ret_short = (c_now - c_prev) / c_prev
        if ret_short > 0.0015:
            bias[name] = 1
        elif ret_short < -0.0015:
            bias[name] = -1
        else:
            bias[name] = 0
    return bias


def macro_supports_direction(symbol: str, direction: str, macro_bias: dict) -> tuple[bool, bool]:
    """Returns (is_allowed, is_aligned)."""
    dxy = macro_bias.get("DXY", 0)
    gold = macro_bias.get("GOLD", 0)
    if direction == "LONG":
        if symbol.endswith("/USD") and symbol != "USD/CHF":
            if dxy > 0 and gold < 0:
                return False, False
            return True, (dxy < 0 or gold > 0)
        if symbol.startswith("USD/"):
            if dxy < 0:
                return False, False
            return True, (dxy > 0)
    elif direction == "SHORT":
        if symbol.endswith("/USD") and symbol != "USD/CHF":
            if dxy < 0 and gold > 0:
                return False, False
            return True, (dxy > 0 or gold < 0)
        if symbol.startswith("USD/"):
            if dxy > 0:
                return False, False
            return True, (dxy < 0)
    return True, False


def detect_setups(df: pd.DataFrame) -> list:
    c = df.iloc[-2]
    p = df.iloc[-3]
    recent = df.iloc[-26:-2]

    atr = float(c["atr"])
    close = float(c["Close"])
    open_p = float(c["Open"])
    high = float(c["High"])
    low = float(c["Low"])
    ema50 = float(c["ema50"])
    ema200 = float(c["ema200"])
    rsi = float(c["rsi"])
    prev_rsi = float(p["rsi"])
    slope = float(c["ema_slope"]) if pd.notna(c["ema_slope"]) else 0.0
    vol_ratio = float(c["vol_ratio"]) if pd.notna(c["vol_ratio"]) else 1.0

    if atr <= 0 or np.isnan(atr):
        return []

    setups = []

    if close > ema200 and ema50 > ema200 and slope > 0.15:
        near_ema50 = abs(low - ema50) <= atr * 0.65 or abs(close - ema50) <= atr * 0.5
        if near_ema50 and close > open_p and rsi > prev_rsi and 35 <= rsi <= 65:
            score = min(0.92, 0.62 + min(abs(slope) * 0.12, 0.20) + (0.08 if close > ema50 else 0.0))
            setups.append(("TREND_PULLBACK", "LONG", score, vol_ratio))

    if close < ema200 and ema50 < ema200 and slope < -0.15:
        near_ema50 = abs(high - ema50) <= atr * 0.65 or abs(close - ema50) <= atr * 0.5
        if near_ema50 and close < open_p and rsi < prev_rsi and 35 <= rsi <= 65:
            score = min(0.92, 0.62 + min(abs(slope) * 0.12, 0.20) + (0.08 if close < ema50 else 0.0))
            setups.append(("TREND_PULLBACK", "SHORT", score, vol_ratio))

    if not recent.empty:
        range_high = float(recent["High"].max())
        range_low = float(recent["Low"].min())
        if close > range_high and close > ema200 and rsi >= 52:
            setups.append(("BREAKOUT", "LONG", 0.70, vol_ratio))
        elif close < range_low and close < ema200 and rsi <= 48:
            setups.append(("BREAKOUT", "SHORT", 0.70, vol_ratio))

    body = abs(close - open_p)
    upper_wick = high - max(close, open_p)
    lower_wick = min(close, open_p) - low

    if not recent.empty:
        swing_low = float(recent["Low"].min())
        swing_high = float(recent["High"].max())
        if (
            abs(low - swing_low) <= atr * 0.35
            and lower_wick > max(body * 1.8, atr * 0.45)
            and close > open_p
            and close >= ema200 * 0.998
        ):
            setups.append(("SR_REJECTION", "LONG", 0.66, vol_ratio))
        if (
            abs(high - swing_high) <= atr * 0.35
            and upper_wick > max(body * 1.8, atr * 0.45)
            and close < open_p
            and close <= ema200 * 1.002
        ):
            setups.append(("SR_REJECTION", "SHORT", 0.66, vol_ratio))

    return setups


def build_trade_plan(
    symbol: str,
    setup_name: str,
    direction: str,
    score: float,
    df: pd.DataFrame,
    mode: str,
    session: str,
) -> dict:
    cfg = MODE_CONFIGS[mode]
    entry = float(df["Close"].iloc[-2])
    atr = float(df["atr"].iloc[-2])
    sl_dist = atr * cfg["sl_atr"]
    tp_dist = atr * cfg["tp_atr"]

    if direction == "LONG":
        sl = entry - sl_dist
        tp = entry + tp_dist
    else:
        sl = entry + sl_dist
        tp = entry - tp_dist

    rr = round(tp_dist / sl_dist, 2) if sl_dist > 0 else 0.0
    est_ev = round((score * rr) - ((1.0 - score) * 1.0) - 0.12, 3)

    return {
        "symbol": symbol,
        "mode": mode.upper(),
        "setup": setup_name,
        "direction": direction,
        "session": session,
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "rr": rr,
        "score": round(score, 2),
        "est_ev": est_ev,
    }


def load_sent_alerts(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_sent_alerts(path: str, alerts: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(alerts, f, indent=2)


def prune_expired_alerts(alerts: dict, now_ts: float, max_age_hours: int = 48) -> None:
    cutoff = now_ts - (max_age_hours * 3600)
    expired = [k for k, ts in alerts.items() if float(ts) < cutoff]
    for k in expired:
        del alerts[k]


def is_in_cooldown(alerts: dict, key: str, cooldown_hours: int, now_ts: float) -> bool:
    last_ts = alerts.get(key)
    if last_ts is None:
        return False
    return (now_ts - float(last_ts)) < (cooldown_hours * 3600)


def send_ntfy(message: str, title: str = "FX Scanner") -> bool:
    if not NTFY_TOPIC:
        print("NTFY_TOPIC not set; skipping push alert.")
        return False
    url = f"{NTFY_SERVER}/{NTFY_TOPIC}"
    try:
        resp = requests.post(
            url,
            data=message.encode("utf-8"),
            headers={"Title": title, "Priority": "default"},
            timeout=15,
        )
        return resp.ok
    except Exception as exc:
        print(f"ntfy error: {exc}")
        return False


def evaluate_universe(
    modes_to_run: list,
    session_info: dict,
    macro_bias: dict,
    alerts: dict,
    now_ts: float,
) -> list:
    dispatched = []
    universe = {}
    if not session_info["is_fx_weekend"]:
        universe.update(PAIRS)
    universe.update(CRYPTO)

    for symbol, ticker in universe.items():
        is_crypto = symbol in CRYPTO
        if not is_crypto and (session_info["is_fx_weekend"] or session_info["is_rollover"]):
            continue

        df = fetch_ohlcv(ticker)
        if df.empty:
            continue

        setups = detect_setups(df)
        if not setups:
            continue

        for setup_name, direction, base_score, vol_ratio in setups:
            macro_allowed, macro_aligned = (True, False)
            if not is_crypto:
                macro_allowed, macro_aligned = macro_supports_direction(symbol, direction, macro_bias)
                if not macro_allowed:
                    continue

            for mode in modes_to_run:
                cfg = MODE_CONFIGS[mode]
                if vol_ratio < cfg["min_vol_ratio"]:
                    continue

                eff_session = "24/7" if is_crypto else session_info["session"]
                if not is_crypto and eff_session not in cfg["allowed_sessions"]:
                    continue

                adj_score = min(0.95, base_score + (0.05 if macro_aligned else 0.0))
                if adj_score < cfg["min_score"]:
                    continue

                plan = build_trade_plan(symbol, setup_name, direction, adj_score, df, mode, eff_session)
                if plan["rr"] < cfg["min_rr"] or plan["est_ev"] <= 0:
                    continue

                alert_key = f"{symbol}:{direction}:{setup_name}:{mode}"
                if is_in_cooldown(alerts, alert_key, cfg["cooldown_hours"], now_ts):
                    continue

                msg = (
                    f"[{plan['mode']}] {plan['symbol']} {plan['direction']} ({plan['setup']})\n"
                    f"Session: {plan['session']} | Score: {plan['score']} | R:R: {plan['rr']} | Est EV: +{plan['est_ev']}R\n"
                    f"Entry: {plan['entry']:.5f} | SL: {plan['sl']:.5f} | TP: {plan['tp']:.5f}"
                )
                if send_ntfy(msg, title=f"{plan['mode']}: {plan['symbol']} {plan['direction']}"):
                    alerts[alert_key] = now_ts
                    try:
                        append_signal_log(plan)
                    except Exception as exc:
                        print(f"Signal log warning: {exc}")
                    dispatched.append(msg)
    return dispatched


def run_once(selected_mode: str = "all") -> None:
    now_utc = datetime.now(timezone.utc)
    now_ts = now_utc.timestamp()
    session_info = get_session_info(now_utc)
    alerts = load_sent_alerts(STATE_FILE)
    prune_expired_alerts(alerts, now_ts, max_age_hours=48)

    macro_dfs = {k: fetch_ohlcv(v, period="30d", interval="15m") for k, v in MACRO_REFS.items()}
    macro_bias = compute_macro_bias(macro_dfs)

    modes_to_run = list(MODE_CONFIGS.keys()) if selected_mode == "all" else [selected_mode]
    dispatched = evaluate_universe(modes_to_run, session_info, macro_bias, alerts, now_ts)
    save_sent_alerts(STATE_FILE, alerts)
    print(f"Scan complete ({now_utc.isoformat()}). Alerts sent: {len(dispatched)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Forex & Crypto setup scanner")
    parser.add_argument("--test", action="store_true", help="Send test notification and exit")
    parser.add_argument("--once", action="store_true", help="Run a single scan pass and exit")
    parser.add_argument(
        "--mode",
        default=os.environ.get("SCAN_MODE", "all").lower(),
        choices=["all", "scalping", "intraday", "selective", "adaptive"],
        help="Scanning mode profile",
    )
    args = parser.parse_args()

    if args.test:
        ok = send_ntfy("Test alert from upgraded fx-scanner.", title="FX Scanner Test")
        sys.exit(0 if ok else 1)

    if args.once:
        run_once(args.mode)
        return

    while True:
        run_once(args.mode)
        time.sleep(SCAN_EVERY_SECONDS)


if __name__ == "__main__":
    main()
