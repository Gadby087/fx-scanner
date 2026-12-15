#!/usr/bin/env python3
"""Evaluate candlestick reversal/continuation setups with spread and cost modeling."""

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


def add_candle_features(df: pd.DataFrame) -> pd.DataFrame:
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

    out["body"] = (out["Close"] - out["Open"]).abs()
    out["range"] = (out["High"] - out["Low"]).replace(0, np.nan)
    out["upper_wick"] = out["High"] - np.maximum(out["Open"], out["Close"])
    out["lower_wick"] = np.minimum(out["Open"], out["Close"]) - out["Low"]
    return out


def fetch_yahoo_1h(ticker: str, period: str = "90d") -> pd.DataFrame:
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
    return add_candle_features(df)


def simulate_candles(
    df: pd.DataFrame,
    spread_bps: float,
    carry_drag_pct: float = 1.5,
    hold_bars: int = 8,
    sl_atr: float = 1.25,
    tp_atr: float = 2.5,
) -> list[float]:
    outcomes: list[float] = []
    cost_mult = spread_bps / 10000.0
    hourly_carry_rate = (carry_drag_pct / 100.0) / (365.0 * 24.0)

    opens = df["Open"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)
    body = df["body"].to_numpy(dtype=float)
    rng = df["range"].to_numpy(dtype=float)
    upper_wick = df["upper_wick"].to_numpy(dtype=float)
    lower_wick = df["lower_wick"].to_numpy(dtype=float)
    ema50 = df["ema50"].to_numpy(dtype=float)
    ema200 = df["ema200"].to_numpy(dtype=float)
    atr = df["atr"].to_numpy(dtype=float)

    i = 205
    limit = len(df) - hold_bars - 1
    while i < limit:
        if np.isnan(atr[i]) or atr[i] <= 0 or np.isnan(rng[i]) or rng[i] <= 0:
            i += 1
            continue

        bullish_pin = (
            closes[i] > ema200[i]
            and ema50[i] > ema200[i]
            and lower_wick[i] >= body[i] * 2.0
            and lower_wick[i] >= rng[i] * 0.55
            and closes[i] > opens[i]
        )
        bearish_pin = (
            closes[i] < ema200[i]
            and ema50[i] < ema200[i]
            and upper_wick[i] >= body[i] * 2.0
            and upper_wick[i] >= rng[i] * 0.55
            and closes[i] < opens[i]
        )

        direction = "LONG" if bullish_pin else ("SHORT" if bearish_pin else None)
        if direction is None:
            i += 1
            continue

        entry = closes[i]
        sl_dist = atr[i] * sl_atr
        tp_dist = atr[i] * tp_atr
        entry_cost_r = (entry * cost_mult) / max(sl_dist, 1e-12)

        exit_idx = i + hold_bars
        outcome_r = None

        for j in range(i + 1, i + 1 + hold_bars):
            held_bars = j - i
            carry_r = (entry * hourly_carry_rate * held_bars) / max(sl_dist, 1e-12)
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
            carry_r = (entry * hourly_carry_rate * hold_bars) / max(sl_dist, 1e-12)
            raw_pnl = (exit_price - entry) if direction == "LONG" else (entry - exit_price)
            outcome_r = (raw_pnl / sl_dist) - entry_cost_r - carry_r

        outcomes.append(float(outcome_r))
        i = exit_idx + 1

    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description="Candlestick pattern evaluator")
    parser.add_argument("--source", choices=["yahoo", "oanda"], default="yahoo")
    parser.add_argument("--days", type=int, default=1100)
    parser.add_argument("--fx-spread-bps", type=float, default=1.5)
    parser.add_argument("--crypto-spread-bps", type=float, default=11.0)
    parser.add_argument("--carry-drag-pct", type=float, default=1.5)
    args = parser.parse_args()

    if args.source == "oanda":
        raise RuntimeError("OANDA source is disabled/unconfigured; run with --source yahoo.")

    print(f"Candles run started at {datetime.now(timezone.utc).isoformat()}")
    print(
        f"Source: {args.source} | FX cost: {args.fx_spread_bps} bps "
        f"| Crypto cost: {args.crypto_spread_bps} bps | Carry drag: {args.carry_drag_pct}%"
    )

    combined: list[float] = []
    for group_name, mapping, bps in [
        ("FX_CANDLES", FX_SYMBOLS, args.fx_spread_bps),
        ("CRYPTO_CANDLES", CRYPTO_SYMBOLS, args.crypto_spread_bps),
    ]:
        for sym, ticker in mapping.items():
            df = fetch_yahoo_1h(ticker)
            if df.empty:
                print(f"[{group_name}] {sym}: insufficient 1h data")
                continue
            vals = simulate_candles(
                df,
                spread_bps=bps,
                carry_drag_pct=args.carry_drag_pct,
            )
            combined.extend(vals)
            if vals:
                arr = np.array(vals, dtype=float)
                win_rate = float(np.mean(arr > 0) * 100.0)
                print(
                    f"[{group_name}] {sym:8s} | trades={len(arr):3d} "
                    f"| win={win_rate:5.1f}% | exp_R={np.mean(arr):+.3f}R"
                )

    print("\n==== RESULTS ====")
    if combined:
        arr = np.array(combined, dtype=float)
        win_rate = float(np.mean(arr > 0) * 100.0)
        print(f"CANDLES_COMBINED | trades={len(arr):4d} | win={win_rate:5.1f}% | exp_R={np.mean(arr):+.3f}R")
    else:
        print("CANDLES_COMBINED | trades=   0 | win=  0.0% | exp_R=+0.000R")


if __name__ == "__main__":
    main()
  
