#!/usr/bin/env python3
"""Evaluate hybrid intraday/swing setups with spread cost adjustments."""

import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

FX_SYMBOLS = {
    "EUR/USD": "EURUSD=X",
    "AUD/USD": "AUDUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
}

CRYPTO_SYMBOLS = {
    "BTC/USD": "BTC-USD",
    "ETH/USD": "ETH-USD",
}


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema20"] = out["Close"].ewm(span=20, adjust=False).mean()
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


def fetch_1h(ticker: str, period: str = "90d") -> pd.DataFrame:
    raw = yf.download(
        ticker,
        period=period,
        interval="1h",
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
    return add_indicators(df)


def simulate_hybrid(
    df: pd.DataFrame,
    spread_bps: float,
    sl_atr: float = 1.5,
    tp_atr: float = 3.0,
    max_hold_bars: int = 24,
) -> list[float]:
    outcomes: list[float] = []
    cost_mult = spread_bps / 10000.0

    closes = df["Close"].to_numpy(dtype=float)
    opens = df["Open"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    ema20 = df["ema20"].to_numpy(dtype=float)
    ema50 = df["ema50"].to_numpy(dtype=float)
    ema200 = df["ema200"].to_numpy(dtype=float)
    atr = df["atr"].to_numpy(dtype=float)

    i = 205
    while i < len(df) - max_hold_bars - 1:
        if atr[i] <= 0 or np.isnan(atr[i]) or np.isnan(ema200[i]):
            i += 1
            continue

        recent_high = np.max(highs[i - 12 : i])
        recent_low = np.min(lows[i - 12 : i])

        direction = None
        if (
            closes[i] > ema200[i]
            and ema50[i] > ema200[i]
            and closes[i] > ema20[i]
            and closes[i] > recent_high
            and closes[i] > opens[i]
        ):
            direction = "LONG"
        elif (
            closes[i] < ema200[i]
            and ema50[i] < ema200[i]
            and closes[i] < ema20[i]
            and closes[i] < recent_low
            and closes[i] < opens[i]
        ):
            direction = "SHORT"

        if direction is None:
            i += 1
            continue

        entry = closes[i]
        sl_dist = atr[i] * sl_atr
        tp_dist = atr[i] * tp_atr
        cost_r = (entry * cost_mult) / max(sl_dist, 1e-12)

        exit_idx = i + max_hold_bars
        outcome_r = None

        for j in range(i + 1, i + 1 + max_hold_bars):
            if direction == "LONG":
                if lows[j] <= entry - sl_dist:
                    outcome_r = -1.0 - cost_r
                    exit_idx = j
                    break
                if highs[j] >= entry + tp_dist:
                    outcome_r = (tp_dist / sl_dist) - cost_r
                    exit_idx = j
                    break
            else:
                if highs[j] >= entry + sl_dist:
                    outcome_r = -1.0 - cost_r
                    exit_idx = j
                    break
                if lows[j] <= entry - tp_dist:
                    outcome_r = (tp_dist / sl_dist) - cost_r
                    exit_idx = j
                    break

        if outcome_r is None:
            exit_price = closes[exit_idx]
            raw_pnl = (exit_price - entry) if direction == "LONG" else (entry - exit_price)
            outcome_r = (raw_pnl / sl_dist) - cost_r

        outcomes.append(float(outcome_r))
        i = exit_idx + 1

    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid strategy evaluator")
    parser.add_argument("--fx-spread-bps", type=float, default=1.5)
    parser.add_argument("--crypto-spread-bps", type=float, default=11.0)
    args = parser.parse_args()

    print(f"Hybrid run started at {datetime.now(timezone.utc).isoformat()}")
    print(f"FX spread: {args.fx_spread_bps} bps | Crypto spread: {args.crypto_spread_bps} bps")

    combined: list[float] = []
    for group_name, mapping, bps in [
        ("FX_HYBRID", FX_SYMBOLS, args.fx_spread_bps),
        ("CRYPTO_HYBRID", CRYPTO_SYMBOLS, args.crypto_spread_bps),
    ]:
        group_vals: list[float] = []
        for sym, ticker in mapping.items():
            df = fetch_1h(ticker)
            if df.empty:
                print(f"[{group_name}] {sym}: insufficient data")
                continue
            vals = simulate_hybrid(df, spread_bps=bps)
            group_vals.extend(vals)
            combined.extend(vals)
            if vals:
                win_rate = float(np.mean(np.array(vals) > 0) * 100.0)
                print(
                    f"[{group_name}] {sym:8s} | trades={len(vals):3d} "
                    f"| win={win_rate:5.1f}% | exp_R={np.mean(vals):+.3f}R"
                )

        if group_vals:
            arr = np.array(group_vals, dtype=float)
            win_rate = float(np.mean(arr > 0) * 100.0)
            print(f"[{group_name}] subtotal | trades={len(arr):3d} | win={win_rate:5.1f}% | exp_R={np.mean(arr):+.3f}R")

    print("\n==== RESULTS ====")
    if combined:
        arr = np.array(combined, dtype=float)
        win_rate = float(np.mean(arr > 0) * 100.0)
        print(f"HYBRID_COMBINED | trades={len(arr):4d} | win={win_rate:5.1f}% | exp_R={np.mean(arr):+.3f}R")
    else:
        print("HYBRID_COMBINED | trades=   0 | win=  0.0% | exp_R=+0.000R")


if __name__ == "__main__":
    main()
