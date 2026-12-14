#!/usr/bin/env python3
"""
Backtester for forex_scanner.py. Put both files in the same folder.

Replays the scanner's exact setup rules over ~60 days of 15-minute candles (the most
Yahoo provides) and reports how each setup would have done, in R multiples
(1R = the amount risked per trade).

Realism choices:
  - Signal fires on a closed candle; the trade enters at the NEXT candle's open.
  - If stop and target are both hit inside one candle, the stop is assumed hit first.
  - A trade not resolved within 24 hours exits at the close.
  - One open trade per instrument at a time.
  - A spread cost is subtracted from every trade.

Usage:
  python backtest.py                 # all instruments
  python backtest.py --only crypto   # or: --only forex
  python backtest.py --fx-spread-bps 2 --crypto-spread-bps 8
"""
import argparse

import numpy as np
import pandas as pd
import yfinance as yf

from forex_scanner import (CRYPTO, PAIRS, add_indicators, session_breakout,
                           sr_rejection, trend_pullback)

WARMUP = 250
MAX_BARS = 96  # 24h of 15m candles
MIN_TRADES = 30

GROUP = {
    "Trend pullback": "Trend pullback",
    "Asian range breakout": "Asian range breakout",
    "Support rejection": "S/R rejection",
    "Resistance rejection": "S/R rejection",
}


def fetch_history(ticker):
    df = yf.download(ticker, period="60d", interval="15m", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    df = df.iloc[:-1]
    if len(df) < WARMUP + 100:
        return None
    return add_indicators(df)


def simulate(opens, highs, lows, closes, i, sig, spread_frac):
    """Trade a signal generated on closed candle i. Returns (R, exit_index) or None."""
    j0 = i + 1
    if j0 >= len(opens):
        return None
    risk = abs(sig["entry"] - sig["stop"])
    reward = abs(sig["target"] - sig["entry"])
    if risk <= 0:
        return None
    long = sig["side"] == "LONG"
    entry = opens[j0]
    stop = entry - risk if long else entry + risk
    target = entry + reward if long else entry - reward
    cost_r = entry * spread_frac / risk
    end = min(j0 + MAX_BARS, len(opens))
    for j in range(j0, end):
        hit_stop = lows[j] <= stop if long else highs[j] >= stop
        hit_tgt = highs[j] >= target if long else lows[j] <= target
        if hit_stop:  # conservative: stop wins ties
            return -1.0 - cost_r, j
        if hit_tgt:
            return reward / risk - cost_r, j
    last = end - 1
    r = (closes[last] - entry) / risk if long else (entry - closes[last]) / risk
    return r - cost_r, last


def run_backtest(df, name, spread_frac):
    opens, highs, lows, closes = (df[c].values for c in ("Open", "High", "Low", "Close"))
    trades = []
    busy_until = -1
    for i in range(WARMUP, len(df) - 1):
        if i <= busy_until:
            continue
        window = df.iloc[: i + 1]  # only data available at that moment
        signals = trend_pullback(window) + session_breakout(window) + sr_rejection(window)
        if not signals:
            continue
        sig = signals[0]
        res = simulate(opens, highs, lows, closes, i, sig, spread_frac)
        if res is None:
            continue
        r, exit_i = res
        busy_until = exit_i
        trades.append(dict(time=df.index[i], instrument=name, setup=GROUP[sig["setup"]],
                           side=sig["side"], r=r))
    return trades


def summarize(trades):
    t = pd.DataFrame(trades).sort_values("time")
    rows = []
    for label, g in list(t.groupby("setup")) + [("ALL SETUPS", t)]:
        r = g["r"].values
        wins, losses = r[r > 0].sum(), -r[r < 0].sum()
        equity = np.cumsum(r)
        dd = (np.maximum.accumulate(equity) - equity).max() if len(r) else 0
        half = len(r) // 2
        n = len(r)
        if n < MIN_TRADES:
            verdict = "too few trades"
        elif r.mean() <= 0:
            verdict = "losing"
        elif r[:half].mean() <= 0 or r[half:].mean() <= 0:
            verdict = "inconsistent"
        else:
            verdict = "positive in-sample"
        rows.append(dict(setup=label, trades=n, win_pct=round(100 * (r > 0).mean(), 1),
                         avg_R=round(r.mean(), 3), total_R=round(r.sum(), 1),
                         profit_factor=round(wins / losses, 2) if losses else float("inf"),
                         max_drawdown_R=round(dd, 1),
                         avgR_1st_half=round(r[:half].mean(), 3) if half else None,
                         avgR_2nd_half=round(r[half:].mean(), 3) if half else None,
                         verdict=verdict))
    return pd.DataFrame(rows), t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["forex", "crypto"], help="limit to one group")
    ap.add_argument("--fx-spread-bps", type=float, default=1.5, help="assumed forex spread cost, bps")
    ap.add_argument("--crypto-spread-bps", type=float, default=5.0, help="assumed crypto cost, bps")
    args = ap.parse_args()

    instruments = {}
    if args.only != "forex":
        instruments.update({k: (v, args.crypto_spread_bps) for k, v in CRYPTO.items()})
    if args.only != "crypto":
        instruments.update({k: (v, args.fx_spread_bps) for k, v in PAIRS.items()})

    all_trades = []
    for name, (ticker, bps) in instruments.items():
        print(f"Testing {name}...", flush=True)
        df = fetch_history(ticker)
        if df is None:
            print(f"  no data for {name}")
            continue
        tr = run_backtest(df, name, bps / 10000)
        print(f"  {len(tr)} trades")
        all_trades += tr

    if not all_trades:
        print("No trades generated.")
        return
    summary, trades = summarize(all_trades)
    trades.to_csv("backtest_trades.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\n" + summary.to_string(index=False))
    print("\nTrade log saved to backtest_trades.csv")
    print("Reminder: 60 days is a small sample. 'positive in-sample' is not proof of an edge.")


if __name__ == "__main__":
    main()
