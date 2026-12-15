#!/usr/bin/env python3
"""Run miner, strategies, or hybrid evaluators against OANDA hourly history."""

import argparse
from datetime import datetime, timedelta, timezone
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

OANDA_FX_INSTRUMENTS = {
    "EUR/USD": "EUR_USD",
    "AUD/USD": "AUD_USD",
    "GBP/USD": "GBP_USD",
    "USD/JPY": "USD_JPY",
}

DEFAULT_FX_SPREAD_BPS = 1.5
DEFAULT_CRYPTO_SPREAD_BPS = 11.0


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


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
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


def fetch_oanda_chunk(
    session: requests.Session,
    base_url: str,
    headers: dict[str, str],
    instrument: str,
    start_dt: datetime,
    end_dt: datetime,
) -> list[dict[str, Any]]:
    params = {
        "granularity": "H1",
        "price": "M",
        "from": start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "to": end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    resp = session.get(f"{base_url}/v3/instruments/{instrument}/candles", headers=headers, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    rows: list[dict[str, Any]] = []
    for c in payload.get("candles", []):
        if not c.get("complete", False):
            continue
        mid = c.get("mid", {})
        try:
            rows.append(
                {
                    "time": c["time"],
                    "Open": float(mid["o"]),
                    "High": float(mid["h"]),
                    "Low": float(mid["l"]),
                    "Close": float(mid["c"]),
                    "Volume": float(c.get("volume", 0)),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return rows


def fetch_oanda_h1(instrument: str, days: int, token: str) -> pd.DataFrame:
    base_url = os.getenv("OANDA_API_URL", "https://api-fxtrade.oanda.com").rstrip("/")
    headers = {"Authorization": f"Bearer {token}"}
    end_all = datetime.now(timezone.utc)
    start_all = end_all - timedelta(days=days)

    all_rows: list[dict[str, Any]] = []
    chunk_days = 150
    cur_start = start_all

    with requests.Session() as session:
        while cur_start < end_all:
            cur_end = min(cur_start + timedelta(days=chunk_days), end_all)
            try:
                chunk_rows = fetch_oanda_chunk(session, base_url, headers, instrument, cur_start, cur_end)
                all_rows.extend(chunk_rows)
            except requests.RequestException as exc:
                print(f"Warning fetching {instrument} ({cur_start.date()}..{cur_end.date()}): {exc}")
            cur_start = cur_end
            time.sleep(0.15)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows).drop_duplicates(subset=["time"]).sort_values("time")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time").dropna(subset=["Open", "High", "Low", "Close"])
    if len(df) < 230:
        return pd.DataFrame()
    return add_indicators(df)


def sim_trade_r(
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    idx: int,
    direction: str,
    hold_bars: int,
    sl_atr: float,
    tp_atr: float,
    atr_val: float,
    spread_bps: float,
) -> float:
    entry = closes[idx]
    sl_dist = atr_val * sl_atr
    tp_dist = atr_val * tp_atr
    cost_r = (entry * (spread_bps / 10000.0)) / max(sl_dist, 1e-12)

    exit_idx = idx + hold_bars
    for j in range(idx + 1, idx + 1 + hold_bars):
        if direction == "LONG":
            if lows[j] <= entry - sl_dist:
                return float(-1.0 - cost_r)
            if highs[j] >= entry + tp_dist:
                return float((tp_dist / sl_dist) - cost_r)
        else:
            if highs[j] >= entry + sl_dist:
                return float(-1.0 - cost_r)
            if lows[j] <= entry - tp_dist:
                return float((tp_dist / sl_dist) - cost_r)

    exit_price = closes[exit_idx]
    raw_pnl = (exit_price - entry) if direction == "LONG" else (entry - exit_price)
    return float((raw_pnl / sl_dist) - cost_r)


def run_miner(df: pd.DataFrame, horizons: list[int], spread_bps: float) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {h: [] for h in horizons}
    closes = df["Close"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    ema20 = df["ema20"].to_numpy(dtype=float)
    ema50 = df["ema50"].to_numpy(dtype=float)
    ema200 = df["ema200"].to_numpy(dtype=float)
    ret3 = df["ret_3"].to_numpy(dtype=float)
    atr = df["atr"].to_numpy(dtype=float)
    vol_ratio = df["vol_ratio"].to_numpy(dtype=float)

    for h in horizons:
        i = 205
        limit = len(df) - h - 1
        while i < limit:
            if np.isnan(atr[i]) or atr[i] <= 0 or np.isnan(vol_ratio[i]) or vol_ratio[i] < 1.0:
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
            r_val = sim_trade_r(closes, highs, lows, i, direction, h, 1.25, 2.5, atr[i], spread_bps)
            out[h].append(r_val)
            i += h + 1
    return out


def run_strategies(df: pd.DataFrame, spread_bps: float) -> list[float]:
    closes = df["Close"].to_numpy(dtype=float)
    opens = df["Open"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    ema50 = df["ema50"].to_numpy(dtype=float)
    ema200 = df["ema200"].to_numpy(dtype=float)
    atr = df["atr"].to_numpy(dtype=float)
    hold = 12
    vals: list[float] = []

    for i in range(210, len(df) - hold - 1):
        if np.isnan(atr[i]) or atr[i] <= 0:
            continue
        direction = None
        if closes[i] > ema200[i] and ema50[i] > ema200[i] and abs(lows[i] - ema50[i]) <= atr[i] * 0.65 and closes[i] > opens[i]:
            direction = "LONG"
        elif closes[i] < ema200[i] and ema50[i] < ema200[i] and abs(highs[i] - ema50[i]) <= atr[i] * 0.65 and closes[i] < opens[i]:
            direction = "SHORT"
        if direction is not None:
            vals.append(sim_trade_r(closes, highs, lows, i, direction, hold, 1.5, 3.0, atr[i], spread_bps))
    return vals


def run_hybrid(df: pd.DataFrame, spread_bps: float) -> list[float]:
    closes = df["Close"].to_numpy(dtype=float)
    opens = df["Open"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    ema20 = df["ema20"].to_numpy(dtype=float)
    ema50 = df["ema50"].to_numpy(dtype=float)
    ema200 = df["ema200"].to_numpy(dtype=float)
    atr = df["atr"].to_numpy(dtype=float)
    hold = 16
    vals: list[float] = []
    i = 210
    while i < len(df) - hold - 1:
        if np.isnan(atr[i]) or atr[i] <= 0:
            i += 1
            continue
        rh = np.max(highs[i - 12 : i])
        rl = np.min(lows[i - 12 : i])
        direction = None
        if closes[i] > ema200[i] and ema50[i] > ema200[i] and closes[i] > ema20[i] and closes[i] > rh and closes[i] > opens[i]:
            direction = "LONG"
        elif closes[i] < ema200[i] and ema50[i] < ema200[i] and closes[i] < ema20[i] and closes[i] < rl and closes[i] < opens[i]:
            direction = "SHORT"
        if direction is not None:
            vals.append(sim_trade_r(closes, highs, lows, i, direction, hold, 1.5, 3.0, atr[i], spread_bps))
            i += hold + 1
        else:
            i += 1
    return vals


def main() -> None:
    parser = argparse.ArgumentParser(description="OANDA H1 multi-tool evaluator")
    parser.add_argument("--tool", choices=["miner", "strategies", "hybrid"], default="miner")
    parser.add_argument("--days", type=int, default=1100)
    parser.add_argument("--horizons", type=str, default="2,4")
    parser.add_argument("--fx-spread-bps", type=float, default=DEFAULT_FX_SPREAD_BPS)
    args = parser.parse_args()

    token = os.getenv("OANDA_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Missing OANDA_TOKEN environment variable. Add OANDA_TOKEN to GitHub repository secrets.")

    horizons = parse_horizons(args.horizons)
    print(f"Miner3 run started at {datetime.now(timezone.utc).isoformat()}")
    print(f"Tool: {args.tool} | Days requested: {args.days} | FX spread: {args.fx_spread_bps} bps")

    loaded: dict[str, pd.DataFrame] = {}
    for sym, inst in OANDA_FX_INSTRUMENTS.items():
        df = fetch_oanda_h1(inst, days=args.days, token=token)
        if df.empty:
            print(f"Measured {sym}: 0 bars loaded")
        else:
            loaded[sym] = df
            print(f"Measured {sym}: {len(df)} H1 bars ({df.index.min().date()} -> {df.index.max().date()})")

    print("\n==== RESULTS ====")
    if args.tool == "miner":
        for h in horizons:
            h_all: list[float] = []
            for sym, df in loaded.items():
                vals = run_miner(df, [h], args.fx_spread_bps)[h]
                h_all.extend(vals)
                if vals:
                    arr = np.array(vals, dtype=float)
                    print(f"H={h:2d}h | {sym:8s} | trades={len(arr):4d} | win={np.mean(arr > 0)*100:5.1f}% | exp_R={np.mean(arr):+.3f}R")
            if h_all:
                arr = np.array(h_all, dtype=float)
                print(f"H={h:2d}h | COMBINED | trades={len(arr):4d} | win={np.mean(arr > 0)*100:5.1f}% | exp_R={np.mean(arr):+.3f}R")
            else:
                print(f"H={h:2d}h | COMBINED | trades=   0 | win=  0.0% | exp_R=+0.000R")
    elif args.tool == "strategies":
        all_vals: list[float] = []
        for sym, df in loaded.items():
            vals = run_strategies(df, args.fx_spread_bps)
            all_vals.extend(vals)
            if vals:
                arr = np.array(vals, dtype=float)
                print(f"STRAT | {sym:8s} | trades={len(arr):4d} | win={np.mean(arr > 0)*100:5.1f}% | exp_R={np.mean(arr):+.3f}R")
        if all_vals:
            arr = np.array(all_vals, dtype=float)
            print(f"STRAT | COMBINED | trades={len(arr):4d} | win={np.mean(arr > 0)*100:5.1f}% | exp_R={np.mean(arr):+.3f}R")
    else:
        all_vals = []
        for sym, df in loaded.items():
            vals = run_hybrid(df, args.fx_spread_bps)
            all_vals.extend(vals)
            if vals:
                arr = np.array(vals, dtype=float)
                print(f"HYBRID| {sym:8s} | trades={len(arr):4d} | win={np.mean(arr > 0)*100:5.1f}% | exp_R={np.mean(arr):+.3f}R")
        if all_vals:
            arr = np.array(all_vals, dtype=float)
            print(f"HYBRID| COMBINED | trades={len(arr):4d} | win={np.mean(arr > 0)*100:5.1f}% | exp_R={np.mean(arr):+.3f}R")


if __name__ == "__main__":
    main()
