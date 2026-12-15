#!/usr/bin/env python3
"""
Cost-adjusted historical backtester for forex_scanner.py setups.
Supports market groups (--only all|forex|crypto), strategy modes,
ATR-scaled spread/slippage drag, and walk-safe slicing.
"""

import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from forex_scanner import (
    CRYPTO,
    MODE_CONFIGS,
    PAIRS,
    fetch_ohlcv,
    get_session_info,
)


def simulate_trade(
    df: pd.DataFrame,
    entry_idx: int,
    direction: str,
    sl_atr: float,
    tp_atr: float,
    cost_atr: float,
    max_bars: int = 48,
) -> float:
    entry_close = float(df["Close"].iloc[entry_idx])
    atr = float(df["atr"].iloc[entry_idx])
    if atr <= 0 or np.isnan(atr) or entry_close <= 0:
        return 0.0

    sl_dist = atr * sl_atr
    tp_dist = atr * tp_atr
    cost_dist = atr * cost_atr
    risk_total = sl_dist + cost_dist
    if risk_total <= 0:
        return 0.0

    if direction == "LONG":
        entry_px = entry_close + cost_dist * 0.5
        sl_px = entry_px - sl_dist
        tp_px = entry_px + tp_dist
    else:
        entry_px = entry_close - cost_dist * 0.5
        sl_px = entry_px + sl_dist
        tp_px = entry_px - tp_dist

    end_idx = min(len(df) - 1, entry_idx + max_bars)
    for j in range(entry_idx + 1, end_idx + 1):
        bar_high = float(df["High"].iloc[j])
        bar_low = float(df["Low"].iloc[j])

        if direction == "LONG":
            # Conservative order: if both SL and TP are hit on the same bar, SL hits first
            if bar_low <= sl_px:
                return -1.0
            if bar_high >= tp_px:
                return tp_dist / risk_total
        else:
            if bar_high >= sl_px:
                return -1.0
            if bar_low <= tp_px:
                return tp_dist / risk_total

    exit_px = float(df["Close"].iloc[end_idx])
    pnl = (exit_px - entry_px) if direction == "LONG" else (entry_px - exit_px)
    return pnl / risk_total


def evaluate_bar_setup(sub: pd.DataFrame) -> tuple[str | None, str | None, float]:
    c = sub.iloc[-2]
    p = sub.iloc[-3]
    recent = sub.iloc[-26:-2]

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

    if atr <= 0 or np.isnan(atr):
        return None, None, 0.0

    # 1. Trend pullback + momentum turn
    if close > ema200 and ema50 > ema200 and slope > 0.15:
        near_ema50 = abs(low - ema50) <= atr * 0.65 or abs(close - ema50) <= atr * 0.5
        if near_ema50 and close > open_p and rsi > prev_rsi and 35 <= rsi <= 65:
            score = min(0.92, 0.62 + min(abs(slope) * 0.12, 0.20) + (0.08 if close > ema50 else 0.0))
            return "TREND_PULLBACK", "LONG", score

    if close < ema200 and ema50 < ema200 and slope < -0.15:
        near_ema50 = abs(high - ema50) <= atr * 0.65 or abs(close - ema50) <= atr * 0.5
        if near_ema50 and close < open_p and rsi < prev_rsi and 35 <= rsi <= 65:
            score = min(0.92, 0.62 + min(abs(slope) * 0.12, 0.20) + (0.08 if close < ema50 else 0.0))
            return "TREND_PULLBACK", "SHORT", score

    # 2. Range / session breakout with momentum
    if not recent.empty:
        range_high = float(recent["High"].max())
        range_low = float(recent["Low"].min())
        if close > range_high and close > ema200 and rsi >= 52:
            return "BREAKOUT", "LONG", 0.70
        if close < range_low and close < ema200 and rsi <= 48:
            return "BREAKOUT", "SHORT", 0.70

    # 3. Structural S/R wick rejection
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
            return "SR_REJECTION", "LONG", 0.66
        if (
            abs(high - swing_high) <= atr * 0.35
            and upper_wick > max(body * 1.8, atr * 0.45)
            and close < open_p
            and close <= ema200 * 1.002
        ):
            return "SR_REJECTION", "SHORT", 0.66

    return None, None, 0.0


def backtest_symbol(
    symbol: str,
    ticker: str,
    mode: str,
    period: str = "60d",
    interval: str = "15m",
    cost_atr: float = 0.15,
) -> dict:
    cfg = MODE_CONFIGS[mode]
    is_crypto = symbol in CRYPTO
    df = fetch_ohlcv(ticker, period=period, interval=interval)
    if df.empty or len(df) < 260:
        return {
            "symbol": symbol,
            "mode": mode,
            "trades": 0,
            "win_rate": 0.0,
            "expectancy_r": 0.0,
        }

    results = []
    for i in range(210, len(df) - 50):
        ts = df.index[i]
        if isinstance(ts, pd.Timestamp):
            dt = ts.to_pydatetime()
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)
        else:
            dt = datetime.now(timezone.utc)

        s_info = get_session_info(dt)
        if not is_crypto:
            if s_info["is_fx_weekend"] or s_info["is_rollover"]:
                continue
            if s_info["session"] not in cfg["allowed_sessions"]:
                continue

        vol_ratio = float(df["vol_ratio"].iloc[i]) if pd.notna(df["vol_ratio"].iloc[i]) else 1.0
        if vol_ratio < cfg["min_vol_ratio"]:
            continue

        sub = df.iloc[: i + 2]
        setup_name, direction, score = evaluate_bar_setup(sub)
        if setup_name is None or direction is None or score < cfg["min_score"]:
            continue

        r_outcome = simulate_trade(
            df=df,
            entry_idx=i,
            direction=direction,
            sl_atr=cfg["sl_atr"],
            tp_atr=cfg["tp_atr"],
            cost_atr=cost_atr,
        )
        results.append(r_outcome)

    if not results:
        return {
            "symbol": symbol,
            "mode": mode,
            "trades": 0,
            "win_rate": 0.0,
            "expectancy_r": 0.0,
        }

    arr = np.array(results, dtype=float)
    wins = float(np.sum(arr > 0))
    return {
        "symbol": symbol,
        "mode": mode,
        "trades": int(len(arr)),
        "win_rate": round(wins / len(arr), 3),
        "expectancy_r": round(float(np.mean(arr)), 3),
    }


def select_universe(only: str) -> dict[str, str]:
    if only == "forex":
        return dict(PAIRS)
    if only == "crypto":
        return dict(CRYPTO)
    return {**PAIRS, **CRYPTO}


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest scanner setups")
    parser.add_argument(
        "--only",
        default="all",
        choices=["all", "forex", "crypto"],
        help="Market group to backtest",
    )
    parser.add_argument(
        "--mode",
        default="intraday",
        choices=["all", *MODE_CONFIGS.keys()],
        help="Strategy mode profile",
    )
    parser.add_argument("--period", default="60d", help="Lookback period for yfinance")
    parser.add_argument("--interval", default="15m", help="Bar interval for yfinance")
    parser.add_argument(
        "--cost-atr",
        type=float,
        default=0.15,
        help="Spread + slippage cost in ATR units",
    )
    args = parser.parse_args()

    universe = select_universe(args.only)
    modes = list(MODE_CONFIGS.keys()) if args.mode == "all" else [args.mode]

    for mode in modes:
        for sym, tkr in universe.items():
            stats = backtest_symbol(
                symbol=sym,
                ticker=tkr,
                mode=mode,
                period=args.period,
                interval=args.interval,
                cost_atr=args.cost_atr,
            )
            print(
                f"{stats['symbol']:8s} | mode={stats['mode']:9s} | trades={stats['trades']:3d} | "
                f"win_rate={stats['win_rate']:.3f} | exp_R={stats['expectancy_r']:+.3f}"
            )


if __name__ == "__main__":
    main()
