#!/usr/bin/env python3
"""Evaluate multi-horizon momentum and volatility-filtered setups with spread costs."""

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


def parse_horizons(raw: str) -> list[int]:
    out: list[int] = []
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        val = int(item)
        if val > 0:
            out.append(val)
    return out or [2, 4]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema20"] = out["Close"].ewm(span=20, adjust=False).mean()
    out["ema50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["ema200"] = out["Close"].ewm(span=200, adjust=False).mean()
    out["ret_3"] = out["Close"].pct_change(3)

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
    out["atr_med"] = out["atr"].rolling(48, min_periods=12).median()
    out["vol_ratio"] = out["atr"] / out["atr_med"].replace(0, np.nan)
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
    if len(df) < 230:
        return pd.DataFrame()
    return add_features(df)


def simulate_horizon(
    df: pd.DataFrame,
    horizon_bars: int,
    spread_bps: float,
    sl_atr: float = 1.25,
    tp_atr: float = 2.5,
) -> list[float]:
    outcomes: list[float] = []
    cost_mult = spread_bps / 10000.0

    closes = df["Close"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    ema20 = df["ema20"].to_numpy(dtype=float)
    ema50 = df["ema50"].to_numpy(dtype=float)
    ema200 = df["ema200"].to_numpy(dtype=float)
    ret3 = df["ret_3"].to_numpy(dtype=float)
    atr = df["atr"].to_numpy(dtype=float)
    vol_ratio = df["vol_ratio"].to_numpy(dtype=float)

    start_idx = 205
    end_idx = len(df) - horizon_bars - 1
    i = start_idx

    while i < end_idx:
        if (
            np.isnan(atr[i])
            or atr[i] <= 0
            or np.isnan(ema200[i])
            or np.isnan(vol_ratio[i])
            or vol_ratio[i] < 1.0
        ):
            i += 1
            continue

        direction = None
        if closes[i] > ema200[i] and ema50[i] > ema200[i] and closes[i] > ema20[i] and ret3[i] > 0:
            direction = "LONG"
        elif closes[i] < ema200[i] and ema50[i] < ema200[i] and closes[i] < ema20[i] and ret3[i] < 0:
            direction = "SHORT"

        if direction is None:
            i += 1
            continue

        entry = closes[i]
        sl_dist = atr[i] * sl_atr
        tp_dist = atr[i] * tp_atr
        cost_r = (entry * cost_mult) / max(sl_dist, 1e-12)

        exit_idx = i + horizon_bars
        outcome_r = None

        for j in range(i + 1, i + 1 + horizon_bars):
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
    parser = argparse.ArgumentParser(description="Extended multi-horizon feature miner")
    parser.add_argument("--fx-spread-bps", type=float, default=1.5)
    parser.add_argument("--crypto-spread-bps", type=float, default=11.0)
    parser.add_argument("--horizons", type=str, default="2,4")
    args = parser.parse_args()

    horizons = parse_horizons(args.horizons)
    print(f"Miner2 run started at {datetime.now(timezone.utc).isoformat()}")
    print(
        f"FX spread: {args.fx_spread_bps} bps | Crypto spread: {args.crypto_spread_bps} bps "
        f"| Horizons: {horizons}"
    )

    data_cache: dict[str, tuple[str, float, pd.DataFrame]] = {}
    for group, mapping, bps in [
        ("FX", FX_SYMBOLS, args.fx_spread_bps),
        ("CRYPTO", CRYPTO_SYMBOLS, args.crypto_spread_bps),
    ]:
        for sym, ticker in mapping.items():
            df = fetch_1h(ticker)
            if not df.empty:
                data_cache[sym] = (group, bps, df)
            else:
                print(f"[{group}] {sym}: insufficient 1h data")

    print("\n==== RESULTS ====")
    for h in horizons:
        h_vals: list[float] = []
        for sym, (group, bps, df) in data_cache.items():
            vals = simulate_horizon(df, horizon_bars=h, spread_bps=bps)
            h_vals.extend(vals)
            if vals:
                arr = np.array(vals, dtype=float)
                win_rate = float(np.mean(arr > 0) * 100.0)
                print(
                    f"H={h:2d}h | {group:6s} | {sym:8s} | trades={len(arr):3d} "
                    f"| win={win_rate:5.1f}% | exp_R={np.mean(arr):+.3f}R"
                )
        if h_vals:
            arr = np.array(h_vals, dtype=float)
            win_rate = float(np.mean(arr > 0) * 100.0)
            print(f"H={h:2d}h | COMBINED | ALL      | trades={len(arr):4d} | win={win_rate:5.1f}% | exp_R={np.mean(arr):+.3f}R")
        else:
            print(f"H={h:2d}h | COMBINED | ALL      | trades=   0 | win=  0.0% | exp_R=+0.000R")


if __name__ == "__main__":
    main()
