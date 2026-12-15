#!/usr/bin/env python3
"""Evaluate intraday Forex and Crypto setups with spread and slippage cost adjustments."""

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


def fetch_15m(ticker: str, period: str = "30d") -> pd.DataFrame:
    raw = yf.download(
        ticker,
        period=period,
        interval="15m",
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


def simulate_setups(
    df: pd.DataFrame,
    spread_bps: float,
    sl_atr: float = 1.5,
    tp_atr: float = 3.0,
    max_hold_bars: int = 24,
) -> dict[str, list[float]]:
    results = {"TREND_PULLBACK": [], "BREAKOUT": [], "SR_REJECTION": []}
    cost_mult = spread_bps / 10000.0

    closes = df["Close"].to_numpy(dtype=float)
    opens = df["Open"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    ema50 = df["ema50"].to_numpy(dtype=float)
    ema200 = df["ema200"].to_numpy(dtype=float)
    atr = df["atr"].to_numpy(dtype=float)

    for i in range(210, len(df) - max_hold_bars - 1):
        if atr[i] <= 0 or np.isnan(atr[i]):
            continue

        signals = []
        if closes[i] > ema200[i] and ema50[i] > ema200[i] and abs(lows[i] - ema50[i]) <= atr[i] * 0.65 and closes[i] > opens[i]:
            signals.append(("TREND_PULLBACK", "LONG"))
        elif closes[i] < ema200[i] and ema50[i] < ema200[i] and abs(highs[i] - ema50[i]) <= atr[i] * 0.65 and closes[i] < opens[i]:
            signals.append(("TREND_PULLBACK", "SHORT"))

        range_high = np.max(highs[i - 24 : i])
        range_low = np.min(lows[i - 24 : i])
        if closes[i] > range_high and closes[i] > ema200[i]:
            signals.append(("BREAKOUT", "LONG"))
        elif closes[i] < range_low and closes[i] < ema200[i]:
            signals.append(("BREAKOUT", "SHORT"))

        body = abs(closes[i] - opens[i])
        lower_wick = min(closes[i], opens[i]) - lows[i]
        upper_wick = highs[i] - max(closes[i], opens[i])
        if abs(lows[i] - range_low) <= atr[i] * 0.35 and lower_wick > max(body * 1.8, atr[i] * 0.45) and closes[i] > opens[i]:
            signals.append(("SR_REJECTION", "LONG"))
        elif abs(highs[i] - range_high) <= atr[i] * 0.35 and upper_wick > max(body * 1.8, atr[i] * 0.45) and closes[i] < opens[i]:
            signals.append(("SR_REJECTION", "SHORT"))

        for setup_name, direction in signals:
            entry = closes[i]
            sl_dist = atr[i] * sl_atr
            tp_dist = atr[i] * tp_atr
            cost_r = (entry * cost_mult) / max(sl_dist, 1e-12)

            outcome_r = None
            for j in range(i + 1, i + 1 + max_hold_bars):
                if direction == "LONG":
                    if lows[j] <= entry - sl_dist:
                        outcome_r = -1.0 - cost_r
                        break
                    if highs[j] >= entry + tp_dist:
                        outcome_r = (tp_dist / sl_dist) - cost_r
                        break
                else:
                    if highs[j] >= entry + sl_dist:
                        outcome_r = -1.0 - cost_r
                        break
                    if lows[j] <= entry - tp_dist:
                        outcome_r = (tp_dist / sl_dist) - cost_r
                        break

            if outcome_r is None:
                exit_price = closes[i + max_hold_bars]
                raw_pnl = (exit_price - entry) if direction == "LONG" else (entry - exit_price)
                outcome_r = (raw_pnl / sl_dist) - cost_r

            results[setup_name].append(float(outcome_r))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Cost-adjusted strategy evaluator")
    parser.add_argument("--crypto-spread-bps", type=float, default=11.0)
    parser.add_argument("--fx-spread-bps", type=float, default=1.5)
    args = parser.parse_args()

    now_str = datetime.now(timezone.utc).isoformat()
    print(f"Strategy evaluation started at {now_str}")
    print(f"FX spread cost: {args.fx_spread_bps} bps | Crypto spread cost: {args.crypto_spread_bps} bps")

    combined = {"TREND_PULLBACK": [], "BREAKOUT": [], "SR_REJECTION": []}

    for label, mapping, bps in [
        ("FX", FX_SYMBOLS, args.fx_spread_bps),
        ("CRYPTO", CRYPTO_SYMBOLS, args.crypto_spread_bps),
    ]:
        for sym, ticker in mapping.items():
            df = fetch_15m(ticker)
            if df.empty:
                print(f"[{label}] {sym}: no sufficient data")
                continue
            sym_res = simulate_setups(df, spread_bps=bps)
            for setup_name, vals in sym_res.items():
                combined[setup_name].extend(vals)
                if vals:
                    print(f"[{label}] {sym} | {setup_name}: n={len(vals)}, exp_R={np.mean(vals):+.3f}R")

    print("\n==== RESULTS ====")
    for setup_name, vals in combined.items():
        if vals:
            arr = np.array(vals, dtype=float)
            win_rate = float(np.mean(arr > 0) * 100.0)
            print(f"{setup_name:15s} | trades={len(arr):4d} | win={win_rate:5.1f}% | exp_R={np.mean(arr):+.3f}R")
        else:
            print(f"{setup_name:15s} | trades=   0 | win=  0.0% | exp_R=+0.000R")


if __name__ == "__main__":
    main()
