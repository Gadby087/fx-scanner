#!/usr/bin/env python3
"""Backtest daily trend-following rules with spread and annual carry/funding drag."""

import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

FX_DAILY = {
    "EUR/USD": "EURUSD=X",
    "AUD/USD": "AUDUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
}

CRYPTO_DAILY = {
    "BTC/USD": "BTC-USD",
    "ETH/USD": "ETH-USD",
}


def add_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["ema200"] = out["Close"].ewm(span=200, adjust=False).mean()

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
    return out


def fetch_daily(ticker: str, period: str = "5y") -> pd.DataFrame:
    raw = yf.download(
        ticker,
        period=period,
        interval="1d",
        progress=False,
        auto_adjust=False,
        threads=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(df) < 220:
        return pd.DataFrame()
    return add_daily_indicators(df)


def simulate_daily_trend(
    df: pd.DataFrame,
    spread_bps: float,
    carry_drag_pct: float,
    sl_atr: float = 2.0,
    tp_atr: float = 4.0,
    max_hold_days: int = 20,
) -> list[float]:
    outcomes: list[float] = []
    cost_mult = spread_bps / 10000.0
    daily_carry_rate = (carry_drag_pct / 100.0) / 365.0

    closes = df["Close"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    ema50 = df["ema50"].to_numpy(dtype=float)
    ema200 = df["ema200"].to_numpy(dtype=float)
    atr = df["atr"].to_numpy(dtype=float)

    i = 205
    while i < len(df) - max_hold_days - 1:
        if atr[i] <= 0 or np.isnan(atr[i]) or np.isnan(ema200[i]):
            i += 1
            continue

        direction = None
        if closes[i] > ema200[i] and ema50[i] > ema200[i] and closes[i - 1] <= ema50[i - 1] and closes[i] > ema50[i]:
            direction = "LONG"
        elif closes[i] < ema200[i] and ema50[i] < ema200[i] and closes[i - 1] >= ema50[i - 1] and closes[i] < ema50[i]:
            direction = "SHORT"

        if direction is None:
            i += 1
            continue

        entry = closes[i]
        sl_dist = atr[i] * sl_atr
        tp_dist = atr[i] * tp_atr
        entry_cost_r = (entry * cost_mult) / max(sl_dist, 1e-12)

        exit_idx = i + max_hold_days
        outcome_r = None

        for j in range(i + 1, i + 1 + max_hold_days):
            held_days = j - i
            carry_r = (entry * daily_carry_rate * held_days) / max(sl_dist, 1e-12)
            if direction == "LONG":
                if lows[j] <= entry - sl_dist:
                    outcome_r = -1.0 - entry_cost_r - carry_r
                    exit_idx = j
                    break
                if highs[j] >= entry + tp_dist:
                    outcome_r = (tp_dist / sl_dist) - entry_cost_r - carry_r
                    exit_idx = j
                    break
            else:
                if highs[j] >= entry + sl_dist:
                    outcome_r = -1.0 - entry_cost_r - carry_r
                    exit_idx = j
                    break
                if lows[j] <= entry - tp_dist:
                    outcome_r = (tp_dist / sl_dist) - entry_cost_r - carry_r
                    exit_idx = j
                    break

        if outcome_r is None:
            exit_price = closes[exit_idx]
            carry_r = (entry * daily_carry_rate * max_hold_days) / max(sl_dist, 1e-12)
            raw_pnl = (exit_price - entry) if direction == "LONG" else (entry - exit_price)
            outcome_r = (raw_pnl / sl_dist) - entry_cost_r - carry_r

        outcomes.append(float(outcome_r))
        i = exit_idx + 1

    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily trend-following evaluator")
    parser.add_argument("--fx-spread-bps", type=float, default=1.5)
    parser.add_argument("--crypto-spread-bps", type=float, default=11.0)
    parser.add_argument("--carry-drag-pct", type=float, default=1.5)
    args = parser.parse_args()

    print(f"Daily trend run started at {datetime.now(timezone.utc).isoformat()}")
    print(
        f"FX cost: {args.fx_spread_bps} bps | Crypto cost: {args.crypto_spread_bps} bps "
        f"| Annual carry drag: {args.carry_drag_pct}%"
    )

    group_results: dict[str, list[float]] = {"FX_DAILY": [], "CRYPTO_DAILY": []}

    for group_name, mapping, bps in [
        ("FX_DAILY", FX_DAILY, args.fx_spread_bps),
        ("CRYPTO_DAILY", CRYPTO_DAILY, args.crypto_spread_bps),
    ]:
        for sym, ticker in mapping.items():
            df = fetch_daily(ticker)
            if df.empty:
                print(f"[{group_name}] {sym}: insufficient history")
                continue
            vals = simulate_daily_trend(
                df,
                spread_bps=bps,
                carry_drag_pct=args.carry_drag_pct,
            )
            group_results[group_name].extend(vals)
            if vals:
                win_rate = float(np.mean(np.array(vals) > 0) * 100.0)
                print(
                    f"[{group_name}] {sym:8s} | trades={len(vals):3d} "
                    f"| win={win_rate:5.1f}% | exp_R={np.mean(vals):+.3f}R"
                )

    print("\n==== RESULTS ====")
    all_vals: list[float] = []
    for group_name, vals in group_results.items():
        all_vals.extend(vals)
        if vals:
            arr = np.array(vals, dtype=float)
            win_rate = float(np.mean(arr > 0) * 100.0)
            print(f"{group_name:14s} | trades={len(arr):4d} | win={win_rate:5.1f}% | exp_R={np.mean(arr):+.3f}R")
        else:
            print(f"{group_name:14s} | trades=   0 | win=  0.0% | exp_R=+0.000R")

    if all_vals:
        arr = np.array(all_vals, dtype=float)
        win_rate = float(np.mean(arr > 0) * 100.0)
        print(f"{'COMBINED':14s} | trades={len(arr):4d} | win={win_rate:5.1f}% | exp_R={np.mean(arr):+.3f}R")


if __name__ == "__main__":
    main()
