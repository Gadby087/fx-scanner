#!/usr/bin/env python3
"""Forex/Crypto Scanner AI prioritizing trend-aligned pullbacks & rejections with BOS/CHOCH/FVG/Sweep/OB/VP."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import requests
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

CONTEXT_TICKERS = {
    "dxy": "DX-Y.NYB",
    "gold": "GC=F",
    "btc": "BTC-USD",
}


def log(msg: str) -> None:
    print(msg, flush=True)


def parse_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "y"}:
        return True
    if text in {"0", "false", "no", "off", "n"}:
        return False
    return default


def compute_net_r_estimate(
    entry: float,
    sl_dist: float,
    tp_dist: float,
    spread_bps: float,
    slippage_bps: float,
    carry_drag_pct: float,
    hold_hours: float,
) -> float:
    safe_sl = max(sl_dist, 1e-12)
    gross_rr = tp_dist / safe_sl
    total_bps = spread_bps + slippage_bps
    entry_exit_cost_r = (entry * (total_bps / 10000.0)) / safe_sl
    hourly_carry_rate = (carry_drag_pct / 100.0) / (365.0 * 24.0)
    carry_cost_r = (entry * hourly_carry_rate * max(hold_hours, 0.0)) / safe_sl
    return float(gross_rr - entry_exit_cost_r - carry_cost_r)


def compute_volume_profile_metrics(
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    volumes: np.ndarray,
    current_price: float,
    atr: float,
    bins: int = 24,
) -> dict[str, float]:
    """Build rolling volume-at-price profile to find POC, Value Area bounds, and HVN friction."""
    if len(closes) < 20 or atr <= 0:
        return {"poc": current_price, "vp_score": 0.50, "hvn_conflict": 0.0}

    low_min = float(np.min(lows))
    high_max = float(np.max(highs))
    if high_max <= low_min:
        return {"poc": current_price, "vp_score": 0.50, "hvn_conflict": 0.0}

    typical = (highs + lows + closes) / 3.0
    weights = np.where(volumes > 0, volumes, 1.0)
    hist, edges = np.histogram(typical, bins=bins, range=(low_min, high_max), weights=weights)

    if hist.sum() <= 0:
        return {"poc": current_price, "vp_score": 0.50, "hvn_conflict": 0.0}

    poc_idx = int(np.argmax(hist))
    poc_price = float(0.5 * (edges[poc_idx] + edges[poc_idx + 1]))

    hvn_thresh = float(np.percentile(hist, 80))
    hvn_centers = [
        float(0.5 * (edges[i] + edges[i + 1]))
        for i, val in enumerate(hist)
        if val >= hvn_thresh and val > 0
    ]

    near_hvn = any(abs(current_price - c) <= atr * 0.25 for c in hvn_centers)
    hvn_conflict = 1.0 if near_hvn else 0.0

    near_poc = abs(current_price - poc_price) <= atr * 0.65
    dist_poc_atr = abs(current_price - poc_price) / max(atr, 1e-12)
    vp_score = float(
        np.clip(
            0.55
            + (0.20 if near_poc else min(dist_poc_atr, 2.0) * 0.12)
            - hvn_conflict * 0.22,
            0.15,
            1.0,
        )
    )

    return {"poc": poc_price, "vp_score": vp_score, "hvn_conflict": hvn_conflict}


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema20"] = out["Close"].ewm(span=20, adjust=False).mean()
    out["ema50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["ema200"] = out["Close"].ewm(span=200, adjust=False).mean()
    out["ema50_slope"] = out["ema50"].diff(3)
    out["mom_4"] = out["Close"].pct_change(4)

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
    out["atr_med"] = out["atr"].rolling(72, min_periods=18).median()
    out["vol_ratio"] = out["atr"] / out["atr_med"].replace(0, np.nan)

    vol_col = out["Volume"] if "Volume" in out.columns else pd.Series(0.0, index=out.index)
    vol_num = pd.to_numeric(vol_col, errors="coerce").fillna(0.0)
    vol_med = vol_num.rolling(48, min_periods=12).median()
    out["participation_ratio"] = np.where(
        vol_med > 0, vol_num / vol_med.replace(0, np.nan), out["vol_ratio"]
    )

    out["swing_high_16"] = out["High"].shift(1).rolling(16, min_periods=8).max()
    out["swing_low_16"] = out["Low"].shift(1).rolling(16, min_periods=8).min()
    out["prev_swing_high"] = out["swing_high_16"].shift(1)
    out["prev_swing_low"] = out["swing_low_16"].shift(1)

    high_lag2 = out["High"].shift(2)
    low_lag2 = out["Low"].shift(2)
    out["bull_fvg_low"] = high_lag2
    out["bull_fvg_high"] = out["Low"]
    out["has_bull_fvg"] = (out["Low"] > high_lag2) & (
        (out["Low"] - high_lag2) >= out["atr"] * 0.15
    )

    out["bear_fvg_high"] = low_lag2
    out["bear_fvg_low"] = out["High"]
    out["has_bear_fvg"] = (out["High"] < low_lag2) & (
        (low_lag2 - out["High"]) >= out["atr"] * 0.15
    )

    candle_range = (out["High"] - out["Low"]).replace(0, np.nan)
    body = (out["Close"] - out["Open"]).abs()
    upper_wick = out["High"] - out[["Open", "Close"]].max(axis=1)
    lower_wick = out[["Open", "Close"]].min(axis=1) - out["Low"]

    out["body_ratio"] = body / candle_range
    out["lower_wick_ratio"] = lower_wick / candle_range
    out["upper_wick_ratio"] = upper_wick / candle_range
    return out


def to_utc_datetime(ts_val: Any) -> datetime:
    ts = pd.Timestamp(ts_val)
    if ts.tzinfo:
        return ts.to_pydatetime().astimezone(timezone.utc)
    return ts.to_pydatetime().replace(tzinfo=timezone.utc)


def fetch_1h(ticker: str, period: str = "60d") -> pd.DataFrame:
    try:
        raw = yf.download(
            ticker,
            period=period,
            interval="1h",
            progress=False,
            auto_adjust=False,
            threads=False,
        )
    except Exception as exc:
        log(f"[DATA_ERR] ticker={ticker}: {exc}")
        return pd.DataFrame()

    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(df) < 220:
        return pd.DataFrame()
    return add_indicators(df)


def classify_session(ts_utc: datetime) -> tuple[str, float, bool]:
    hour = ts_utc.hour
    if 12 <= hour < 16:
        return "LDN_NY_OVERLAP", 1.00, True
    if 7 <= hour < 12:
        return "LONDON", 0.90, True
    if 16 <= hour < 21:
        return "NEW_YORK", 0.85, True
    return "ASIAN_OFFPEAK", 0.50, False


def get_macro_alignment(
    context_dfs: dict[str, pd.DataFrame], symbol: str, direction: str
) -> float:
    score = 0.55
    dxy_df = context_dfs.get("dxy")
    if dxy_df is not None and len(dxy_df) >= 12:
        dxy_ret = float(dxy_df["Close"].iloc[-1] / dxy_df["Close"].iloc[-5] - 1.0)
        if symbol.endswith("/USD"):
            aligned = (direction == "LONG" and dxy_ret <= 0) or (
                direction == "SHORT" and dxy_ret >= 0
            )
            score += 0.20 if aligned else -0.10
        elif symbol.startswith("USD/"):
            aligned = (direction == "LONG" and dxy_ret >= 0) or (
                direction == "SHORT" and dxy_ret <= 0
            )
            score += 0.20 if aligned else -0.10

    btc_df = context_dfs.get("btc")
    if btc_df is not None and len(btc_df) >= 12 and symbol in CRYPTO_SYMBOLS:
        btc_ret = float(btc_df["Close"].iloc[-1] / btc_df["Close"].iloc[-5] - 1.0)
        aligned = (direction == "LONG" and btc_ret >= 0) or (
            direction == "SHORT" and btc_ret <= 0
        )
        score += 0.20 if aligned else -0.10

    return float(np.clip(score, 0.0, 1.0))


def detect_smc_and_pullback_rejection(
    df: pd.DataFrame, idx_pos: int, direction: str, atr: float, entry: float
) -> dict[str, Any]:
    """Evaluate BOS, CHOCH, Liquidity Sweep, Valid OB, FVG, Pullback quality, and Rejection quality."""
    row = df.iloc[idx_pos]
    prev1 = df.iloc[idx_pos - 1] if idx_pos >= 1 else row

    open_px = float(row["Open"])
    high_px = float(row["High"])
    low_px = float(row["Low"])
    ema20 = float(row["ema20"])
    ema50 = float(row["ema50"])
    ema200 = float(row["ema200"])

    lower_wick_ratio = (
        float(row["lower_wick_ratio"]) if pd.notna(row["lower_wick_ratio"]) else 0.0
    )
    upper_wick_ratio = (
        float(row["upper_wick_ratio"]) if pd.notna(row["upper_wick_ratio"]) else 0.0
    )
    body_ratio = float(row["body_ratio"]) if pd.notna(row["body_ratio"]) else 0.0

    swing_high = (
        float(row["swing_high_16"]) if pd.notna(row["swing_high_16"]) else high_px
    )
    swing_low = float(row["swing_low_16"]) if pd.notna(row["swing_low_16"]) else low_px
    prev_swing_high = (
        float(row["prev_swing_high"]) if pd.notna(row["prev_swing_high"]) else swing_high
    )
    prev_swing_low = (
        float(row["prev_swing_low"]) if pd.notna(row["prev_swing_low"]) else swing_low
    )

    bos = False
    choch = False
    liq_sweep = False
    valid_ob = False
    fvg_present = False
    ob_anchor_price: float | None = None
    invalidation_price: float | None = None

    pullback_valid = False
    rejection_valid = False
    pullback_quality = 0.0
    rejection_quality = 0.0

    if direction == "LONG":
        bos = entry > swing_high
        choch = (
            float(prev1["Close"]) < float(prev1["ema200"]) or swing_high < prev_swing_high
        ) and (entry > swing_high or low_px <= swing_low)

        swept_low = min(low_px, float(prev1["Low"])) < min(swing_low, prev_swing_low)
        reclaimed = entry > swing_low and entry > open_px
        liq_sweep = swept_low and reclaimed

        look_start = max(idx_pos - 8, 1)
        for k in range(idx_pos - 1, look_start - 1, -1):
            k_row = df.iloc[k]
            next_row = df.iloc[k + 1]
            is_bear_candle = float(k_row["Close"]) < float(k_row["Open"])
            impulse_after = float(next_row["Close"]) > float(k_row["High"]) and (
                float(next_row["Close"]) - float(next_row["Open"])
            ) >= atr * 0.65
            ob_low = float(k_row["Low"])
            ob_high = float(k_row["High"])
            not_blown_through = entry >= ob_low - atr * 0.15
            touching_or_above = entry >= ob_low and low_px <= ob_high + atr * 0.35
            if is_bear_candle and impulse_after and not_blown_through and touching_or_above:
                valid_ob = True
                ob_anchor_price = ob_low
                break

        for k in range(max(idx_pos - 3, 2), idx_pos + 1):
            k_row = df.iloc[k]
            if bool(k_row.get("has_bull_fvg", False)):
                fvg_low = float(k_row["bull_fvg_low"])
                fvg_high = float(k_row["bull_fvg_high"])
                if entry >= fvg_low and low_px <= fvg_high + atr * 0.25:
                    fvg_present = True
                    break

        # Valid trend pullback: retraced into EMA20-EMA50 / demand / OB / FVG zone and held above EMA200
        in_pullback_zone = (
            low_px <= max(ema20, ema50) + atr * 0.25
            and entry >= min(ema20, ema50) - atr * 0.45
            and entry > ema200
        )
        bullish_continuation_close = entry > open_px and (
            entry >= ema20 * 0.999 or valid_ob or fvg_present
        )
        if in_pullback_zone and bullish_continuation_close and low_px > swing_low - atr * 0.6:
            pullback_valid = True
            zone_dist = abs(entry - ema20) / max(atr, 1e-12)
            pullback_quality = float(
                np.clip(
                    0.55
                    + (0.20 if valid_ob or fvg_present else 0.05)
                    + max(0.0, 0.25 - zone_dist * 0.15),
                    0.0,
                    1.0,
                )
            )

        # Valid trend rejection: strong lower wick or sweep+reclaim rejecting downward pressure in an uptrend
        strong_lower_wick = lower_wick_ratio >= 0.42 and entry > open_px and entry > ema200
        if (strong_lower_wick or liq_sweep) and (
            valid_ob or fvg_present or low_px <= ema50 + atr * 0.35
        ):
            rejection_valid = True
            rejection_quality = float(
                np.clip(
                    0.50
                    + min(lower_wick_ratio * 0.65, 0.30)
                    + (0.15 if liq_sweep else 0.0)
                    + (0.10 if valid_ob or fvg_present else 0.0),
                    0.0,
                    1.0,
                )
            )

        invalidation_price = (
            min(low_px, ob_anchor_price) if ob_anchor_price is not None else low_px
        )

    else:  # SHORT
        bos = entry < swing_low
        choch = (
            float(prev1["Close"]) > float(prev1["ema200"]) or swing_low > prev_swing_low
        ) and (entry < swing_low or high_px >= swing_high)

        swept_high = max(high_px, float(prev1["High"])) > max(
            swing_high, prev_swing_high
        )
        reclaimed_short = entry < swing_high and entry < open_px
        liq_sweep = swept_high and reclaimed_short

        look_start = max(idx_pos - 8, 1)
        for k in range(idx_pos - 1, look_start - 1, -1):
            k_row = df.iloc[k]
            next_row = df.iloc[k + 1]
            is_bull_candle = float(k_row["Close"]) > float(k_row["Open"])
            impulse_down = float(next_row["Close"]) < float(k_row["Low"]) and (
                float(k_row["Open"]) - float(next_row["Close"])
            ) >= atr * 0.65
            ob_low = float(k_row["Low"])
            ob_high = float(k_row["High"])
            not_blown_through = entry <= ob_high + atr * 0.15
            touching_or_below = entry <= ob_high and high_px >= ob_low - atr * 0.35
            if is_bull_candle and impulse_down and not_blown_through and touching_or_below:
                valid_ob = True
                ob_anchor_price = ob_high
                break

        for k in range(max(idx_pos - 3, 2), idx_pos + 1):
            k_row = df.iloc[k]
            if bool(k_row.get("has_bear_fvg", False)):
                fvg_low = float(k_row["bear_fvg_low"])
                fvg_high = float(k_row["bear_fvg_high"])
                if entry <= fvg_high and high_px >= fvg_low - atr * 0.25:
                    fvg_present = True
                    break

        in_pullback_zone = (
            high_px >= min(ema20, ema50) - atr * 0.25
            and entry <= max(ema20, ema50) + atr * 0.45
            and entry < ema200
        )
        bearish_continuation_close = entry < open_px and (
            entry <= ema20 * 1.001 or valid_ob or fvg_present
        )
        if in_pullback_zone and bearish_continuation_close and high_px < swing_high + atr * 0.6:
            pullback_valid = True
            zone_dist = abs(entry - ema20) / max(atr, 1e-12)
            pullback_quality = float(
                np.clip(
                    0.55
                    + (0.20 if valid_ob or fvg_present else 0.05)
                    + max(0.0, 0.25 - zone_dist * 0.15),
                    0.0,
                    1.0,
                )
            )

        strong_upper_wick = upper_wick_ratio >= 0.42 and entry < open_px and entry < ema200
        if (strong_upper_wick or liq_sweep) and (
            valid_ob or fvg_present or high_px >= ema50 - atr * 0.35
        ):
            rejection_valid = True
            rejection_quality = float(
                np.clip(
                    0.50
                    + min(upper_wick_ratio * 0.65, 0.30)
                    + (0.15 if liq_sweep else 0.0)
                    + (0.10 if valid_ob or fvg_present else 0.0),
                    0.0,
                    1.0,
                )
            )

        invalidation_price = (
            max(high_px, ob_anchor_price) if ob_anchor_price is not None else high_px
        )

    struct_shift_pts = 0.30 if (bos and choch) else (0.26 if (bos or choch) else 0.0)
    sweep_pts = 0.25 if liq_sweep else 0.0
    ob_pts = 0.25 if valid_ob else 0.0
    fvg_pts = 0.20 if fvg_present else 0.0

    smc_score = float(np.clip(struct_shift_pts + sweep_pts + ob_pts + fvg_pts, 0.0, 1.0))

    if pullback_valid and rejection_valid:
        pattern_mode = "TREND_PULLBACK_REJECTION"
        pattern_score = max(pullback_quality, rejection_quality)
    elif rejection_valid:
        pattern_mode = "TREND_REJECTION"
        pattern_score = rejection_quality
    elif pullback_valid:
        pattern_mode = "TREND_PULLBACK"
        pattern_score = pullback_quality
    else:
        pattern_mode = ""
        pattern_score = 0.0

    confirmations = [
        name
        for name, flag in [
            ("PULLBACK", pullback_valid),
            ("REJECTION", rejection_valid),
            ("BOS", bos),
            ("CHOCH", choch),
            ("LIQ_SWEEP", liq_sweep),
            ("OB", valid_ob),
            ("FVG", fvg_present),
        ]
        if flag
    ]

    return {
        "pattern_mode": pattern_mode,
        "pattern_score": pattern_score,
        "pullback_valid": pullback_valid,
        "rejection_valid": rejection_valid,
        "smc_score": smc_score,
        "bos": bos,
        "choch": choch,
        "liq_sweep": liq_sweep,
        "valid_ob": valid_ob,
        "fvg_present": fvg_present,
        "ob_anchor_price": ob_anchor_price,
        "invalidation_price": invalidation_price,
        "body_ratio": body_ratio,
        "confirmations": confirmations,
    }


def evaluate_bar(
    idx_pos: int,
    symbol: str,
    group: str,
    df: pd.DataFrame,
    context_dfs: dict[str, pd.DataFrame],
    spread_bps: float,
    slippage_bps: float,
    carry_drag_pct: float,
    active_sessions_only: bool,
    now_utc: datetime,
    min_vol_ratio: float = 0.85,
    hold_hours: int = 12,
    sl_atr: float = 1.4,
    tp_atr: float = 2.8,
) -> dict[str, Any] | None:
    if idx_pos < 25:
        return None

    row = df.iloc[idx_pos]

    entry = float(row["Close"])
    ema20 = float(row["ema20"])
    ema50 = float(row["ema50"])
    ema200 = float(row["ema200"])
    ema50_slope = float(row["ema50_slope"]) if pd.notna(row["ema50_slope"]) else 0.0
    mom4 = float(row["mom_4"]) if pd.notna(row["mom_4"]) else 0.0
    atr = float(row["atr"])
    vol_ratio = float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else 0.0
    part_ratio = (
        float(row["participation_ratio"]) if pd.notna(row["participation_ratio"]) else 1.0
    )

    if np.isnan(atr) or atr <= 0 or np.isnan(ema200) or vol_ratio < min_vol_ratio:
        return None

    dt_utc = to_utc_datetime(df.index[idx_pos])
    session_name, session_score, is_active_session = classify_session(dt_utc)

    if active_sessions_only and not is_active_session:
        return None

    # Active trend alignment: price and moving averages ordered with non-adverse slope
    bull_trend = (
        entry > ema200
        and ema20 >= ema50 * 0.998
        and ema50 >= ema200 * 0.997
        and ema50_slope >= -atr * 0.02
        and mom4 > -0.002
    )
    bear_trend = (
        entry < ema200
        and ema20 <= ema50 * 1.002
        and ema50 <= ema200 * 1.003
        and ema50_slope <= atr * 0.02
        and mom4 < 0.002
    )

    bull_setup = (
        detect_smc_and_pullback_rejection(df, idx_pos, "LONG", atr, entry)
        if bull_trend
        else None
    )
    bear_setup = (
        detect_smc_and_pullback_rejection(df, idx_pos, "SHORT", atr, entry)
        if bear_trend
        else None
    )

    direction = None
    setup_data = None
    if (
        bull_setup
        and (bull_setup["pullback_valid"] or bull_setup["rejection_valid"])
        and len(bull_setup["confirmations"]) >= 2
    ):
        direction = "LONG"
        setup_data = bull_setup
    elif (
        bear_setup
        and (bear_setup["pullback_valid"] or bear_setup["rejection_valid"])
        and len(bear_setup["confirmations"]) >= 2
    ):
        direction = "SHORT"
        setup_data = bear_setup

    if direction is None or setup_data is None:
        return None

    win_slice = df.iloc[max(idx_pos - 72, 0) : idx_pos + 1]
    vp = compute_volume_profile_metrics(
        closes=win_slice["Close"].to_numpy(dtype=float),
        highs=win_slice["High"].to_numpy(dtype=float),
        lows=win_slice["Low"].to_numpy(dtype=float),
        volumes=pd.to_numeric(win_slice.get("Volume", 0.0), errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=float),
        current_price=entry,
        atr=atr,
    )

    # Stop loss anchored to valid invalidation/OB boundary with ATR buffer, bounded for tradeability
    inv_px = setup_data["invalidation_price"]
    if inv_px is not None:
        raw_dist = (
            abs(entry - inv_px) + atr * 0.30
            if direction == "LONG"
            else abs(inv_px - entry) + atr * 0.30
        )
        sl_dist = float(np.clip(raw_dist, atr * 0.90, atr * (sl_atr * 1.15)))
    else:
        sl_dist = atr * sl_atr

    tp_dist = max(atr * tp_atr, sl_dist * 1.6)
    stop_loss = (entry - sl_dist) if direction == "LONG" else (entry + sl_dist)
    take_profit = (entry + tp_dist) if direction == "LONG" else (entry - tp_dist)

    est_net_r = compute_net_r_estimate(
        entry=entry,
        sl_dist=sl_dist,
        tp_dist=tp_dist,
        spread_bps=spread_bps,
        slippage_bps=slippage_bps,
        carry_drag_pct=carry_drag_pct,
        hold_hours=float(hold_hours),
    )

    trend_mom_score = float(
        np.clip(
            (abs(entry - ema200) / max(atr * 2.5, 1e-12)) * 0.65
            + min(abs(mom4) * 90.0, 0.35),
            0.0,
            1.0,
        )
    )
    vol_part_score = float(
        np.clip(
            ((vol_ratio - 0.75) / 1.15) * 0.65
            + (np.clip(part_ratio, 0.5, 2.0) / 2.0) * 0.35,
            0.0,
            1.0,
        )
    )
    macro_score = get_macro_alignment(context_dfs, symbol, direction)
    vp_score = float(vp["vp_score"])
    smc_score = float(setup_data["smc_score"])
    pattern_score = float(setup_data["pattern_score"])

    raw_conviction = (
        pattern_score * 0.24
        + smc_score * 0.32
        + vp_score * 0.16
        + vol_part_score * 0.12
        + session_score * 0.08
        + trend_mom_score * 0.05
        + macro_score * 0.03
    ) * 100.0
    conviction_score = round(float(np.clip(raw_conviction, 0.0, 99.9)), 1)

    confluence_bonus = (
        (smc_score - 0.50) * 16.0
        + (pattern_score - 0.50) * 12.0
        + (vp_score - 0.50) * 8.0
    )
    raw_win_prob = (
        46.0
        + (conviction_score - 55.0) * 0.30
        + confluence_bonus
        + max(est_net_r - 1.2, 0.0) * 2.5
        - vp["hvn_conflict"] * 3.5
    )
    win_prob_pct = round(float(np.clip(raw_win_prob, 45.0, 84.0)), 1)

    bar_ts = dt_utc.strftime("%Y-%m-%d %H:%M UTC")
    bar_age_hours = round(max((now_utc - dt_utc).total_seconds() / 3600.0, 0.0), 1)
    signal_id = hashlib.sha256(
        f"{symbol}|{dt_utc.isoformat()}|{direction}|{setup_data['pattern_mode']}".encode(
            "utf-8"
        )
    ).hexdigest()[:10]

    setup_label = f"{setup_data['pattern_mode']}:{'+'.join(setup_data['confirmations'])}"

    return {
        "signal_id": signal_id,
        "created_at": now_utc.isoformat(),
        "utc_date": dt_utc.strftime("%Y-%m-%d"),
        "bar_timestamp": bar_ts,
        "bar_age_hours": bar_age_hours,
        "session": session_name,
        "active_session": is_active_session,
        "setup": setup_label,
        "pattern_mode": setup_data["pattern_mode"],
        "confirmations": ",".join(setup_data["confirmations"]),
        "smc_score": round(smc_score, 2),
        "vp_score": round(vp_score, 2),
        "poc": round(float(vp["poc"]), 6),
        "group": group,
        "symbol": symbol,
        "direction": direction,
        "entry": round(entry, 6),
        "stop_loss": round(stop_loss, 6),
        "take_profit": round(take_profit, 6),
        "est_net_r": round(est_net_r, 3),
        "win_prob_pct": win_prob_pct,
        "conviction_score": conviction_score,
        "approval_required": True,
        "status": "PENDING_APPROVAL",
    }


def evaluate_lookback(
    symbol: str,
    group: str,
    df: pd.DataFrame,
    context_dfs: dict[str, pd.DataFrame],
    lookback_bars: int,
    spread_bps: float,
    slippage_bps: float,
    carry_drag_pct: float,
    active_sessions_only: bool,
    now_utc: datetime,
) -> dict[str, Any] | None:
    bars_to_check = max(int(lookback_bars), 1)
    start_pos = max(len(df) - bars_to_check, 0)
    best_cand: dict[str, Any] | None = None

    for pos in range(start_pos, len(df)):
        cand = evaluate_bar(
            idx_pos=pos,
            symbol=symbol,
            group=group,
            df=df,
            context_dfs=context_dfs,
            spread_bps=spread_bps,
            slippage_bps=slippage_bps,
            carry_drag_pct=carry_drag_pct,
            active_sessions_only=active_sessions_only,
            now_utc=now_utc,
        )
        if cand is None:
            continue
        if best_cand is None or (
            cand["win_prob_pct"],
            cand["conviction_score"],
            cand["est_net_r"],
        ) > (
            best_cand["win_prob_pct"],
            best_cand["conviction_score"],
            best_cand["est_net_r"],
        ):
            best_cand = cand

    return best_cand


def load_prior_alerts(signals_file: str) -> dict[str, dict[str, float]]:
    path = Path(signals_file)
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        log(f"[WARN] Could not read {signals_file}: {exc}")
        return {}
    if df.empty or "signal_id" not in df.columns:
        return {}

    prior: dict[str, dict[str, float]] = {}
    for _, row in df.iterrows():
        sid = str(row.get("signal_id", "")).strip()
        if not sid:
            continue
        win_p = (
            float(row["win_prob_pct"])
            if "win_prob_pct" in df.columns and pd.notna(row["win_prob_pct"])
            else 0.0
        )
        conv = (
            float(row["conviction_score"])
            if "conviction_score" in df.columns and pd.notna(row["conviction_score"])
            else 0.0
        )
        prior[sid] = {"win_prob_pct": win_p, "conviction_score": conv}
    return prior


def should_alert_candidate(
    cand: dict[str, Any], prior_alerts: dict[str, dict[str, float]]
) -> bool:
    sid = str(cand["signal_id"])
    if sid not in prior_alerts:
        return True
    prev = prior_alerts[sid]
    win_gain = float(cand["win_prob_pct"]) - prev.get("win_prob_pct", 0.0)
    conv_gain = float(cand["conviction_score"]) - prev.get("conviction_score", 0.0)
    return win_gain >= 3.0 or conv_gain >= 5.0


def append_signals_csv(path_str: str, candidates: list[dict[str, Any]]) -> None:
    if not candidates:
        return
    path = Path(path_str)
    df_new = pd.DataFrame(candidates)
    if path.exists():
        try:
            df_old = pd.read_csv(path)
            merged = pd.concat([df_old, df_new], ignore_index=True)
            merged.to_csv(path, index=False)
            return
        except Exception as exc:
            log(f"[WARN] Rewriting {path_str} due to read/merge issue: {exc}")
    df_new.to_csv(path, index=False)


def write_approval_queue(
    path_str: str,
    candidates: list[dict[str, Any]],
    current_session: str,
    session_active: bool,
    max_per_session: int,
) -> None:
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "policy": "MANUAL_APPROVAL_REQUIRED_TOP_PER_ACTIVE_SESSION",
        "priority_factors": [
            "TREND_PULLBACK",
            "TREND_REJECTION",
            "BOS",
            "CHOCH",
            "FVG",
            "LIQ_SWEEP",
            "OB",
            "VOLUME_PROFILE",
        ],
        "current_utc_session": current_session,
        "active_session_window": session_active,
        "max_per_session": max_per_session,
        "daily_limit_enabled": False,
        "session_run_lockout_enabled": False,
        "candidates": candidates,
    }
    Path(path_str).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def send_ntfy_alert(candidates: list[dict[str, Any]], session_name: str) -> None:
    topic = (os.getenv("NTFY_TOPIC") or "").strip()
    server = (os.getenv("NTFY_SERVER") or "https://ntfy.sh").strip().rstrip("/")
    if not candidates:
        log("[NTFY] No new qualifying setups to alert.")
        return
    if not topic:
        log("[NTFY] NTFY_TOPIC not set; skipping push alert.")
        return

    lines = [
        f"[{c['signal_id']}] {c['symbol']} {c['direction']} ({c['setup']}) | Win {c['win_prob_pct']:.1f}% | "
        f"Entry {c['entry']} | SL {c['stop_loss']} | TP {c['take_profit']} | "
        f"NetR {c['est_net_r']:+.2f}R | Score {c['conviction_score']} | Bar {c['bar_timestamp']} ({c['bar_age_hours']}h)"
        for c in candidates
    ]
    body = (
        f"Top {len(candidates)} trend pullback/rejection setup(s) [{session_name}]:\n"
        + "\n".join(lines)
    )
    headers = {
        "Title": f"Scanner AI ({session_name}): {len(candidates)} Top Setup(s)",
        "Priority": "high",
        "Tags": "chart_with_upwards_trend,fire",
    }
    try:
        resp = requests.post(
            f"{server}/{topic}", data=body.encode("utf-8"), headers=headers, timeout=15
        )
        resp.raise_for_status()
        log(f"[NTFY] Sent alert to '{server}/{topic}' for {len(candidates)} signal(s).")
    except requests.RequestException as exc:
        log(f"[NTFY_WARN] Failed to send alert: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Forex/Crypto Scanner AI recognizing trend pullbacks & rejections with BOS/CHOCH/FVG/Sweep/OB/VP"
    )
    parser.add_argument("--fx-spread-bps", type=float, default=1.5)
    parser.add_argument("--crypto-spread-bps", type=float, default=11.0)
    parser.add_argument("--slippage-bps", type=float, default=0.5)
    parser.add_argument("--carry-drag-pct", type=float, default=1.5)
    parser.add_argument("--min-conviction", type=float, default=55.0)
    parser.add_argument("--min-net-r", type=float, default=1.00)
    parser.add_argument("--min-win-prob", type=float, default=52.0)
    parser.add_argument("--max-bar-age-hours", type=float, default=6.0)
    parser.add_argument("--lookback-bars", type=int, default=3)
    parser.add_argument("--active-sessions-only", type=str, default="true")
    parser.add_argument("--max-per-session", type=int, default=2)
    parser.add_argument("--signals-file", type=str, default="signals_log.csv")
    parser.add_argument("--queue-file", type=str, default="pending_approval.json")
    args = parser.parse_args()

    active_sessions_only = parse_bool(args.active_sessions_only, default=True)
    lookback_bars = max(int(args.lookback_bars), 1)
    max_per_session = max(int(args.max_per_session), 1)

    now_utc = datetime.now(timezone.utc)
    today_str = now_utc.strftime("%Y-%m-%d")
    current_session, _, session_active = classify_session(now_utc)
    prior_alerts = load_prior_alerts(args.signals_file)

    log(f"Forex Scanner AI started at {now_utc.isoformat()} | UTC Date: {today_str}")
    log(
        f"Session: {current_session} (active={session_active}) "
        f"| active_sessions_only={active_sessions_only} | lookback_bars={lookback_bars}"
    )
    log(
        f"Mode: Trend Pullback & Rejection + BOS/CHOCH/FVG/Sweep/OB/VP "
        f"| top {max_per_session} per active session"
    )

    context_dfs: dict[str, pd.DataFrame] = {}
    for ctx_key, ctx_ticker in CONTEXT_TICKERS.items():
        ctx_df = fetch_1h(ctx_ticker, period="60d")
        if ctx_df.empty:
            log(f"[DATA_WARN] context={ctx_key} ({ctx_ticker}) returned empty/short 1H series")
        else:
            last_ctx_dt = to_utc_datetime(ctx_df.index[-1])
            age_h = (now_utc - last_ctx_dt).total_seconds() / 3600.0
            log(
                f"[DATA_OK] context={ctx_key:4s} last_bar={last_ctx_dt.strftime('%Y-%m-%d %H:%M UTC')} "
                f"(age={age_h:.1f}h)"
            )
            context_dfs[ctx_key] = ctx_df

    evaluated: list[dict[str, Any]] = []
    if active_sessions_only and not session_active:
        log(
            f"[SESSION] Outside active session windows ({current_session}); skipping new alerts."
        )
    else:
        for group, mapping, bps in [
            ("FX", FX_SYMBOLS, args.fx_spread_bps),
            ("CRYPTO", CRYPTO_SYMBOLS, args.crypto_spread_bps),
        ]:
            for sym, ticker in mapping.items():
                df = fetch_1h(ticker, period="60d")
                if df.empty:
                    log(f"[DATA_WARN] {sym:8s} ({ticker}): empty or <220 1H bars")
                    continue
                last_bar_dt = to_utc_datetime(df.index[-1])
                bar_age_h = (now_utc - last_bar_dt).total_seconds() / 3600.0
                if bar_age_h > args.max_bar_age_hours:
                    log(
                        f"[DATA_STALE] {sym:8s}: latest bar {last_bar_dt.strftime('%Y-%m-%d %H:%M UTC')} "
                        f"is {bar_age_h:.1f}h old (> {args.max_bar_age_hours}h limit)"
                    )

                cand = evaluate_lookback(
                    symbol=sym,
                    group=group,
                    df=df,
                    context_dfs=context_dfs,
                    lookback_bars=lookback_bars,
                    spread_bps=bps,
                    slippage_bps=args.slippage_bps,
                    carry_drag_pct=args.carry_drag_pct,
                    active_sessions_only=active_sessions_only,
                    now_utc=now_utc,
                )
                if cand is None:
                    log(
                        f"[SCAN] {sym:8s}: no trend pullback/rejection setup in last {lookback_bars} bar(s) "
                        f"(last_bar={last_bar_dt.strftime('%H:%M UTC')}, age={bar_age_h:.1f}h)"
                    )
                    continue
                evaluated.append(cand)

    evaluated.sort(
        key=lambda x: (x["win_prob_pct"], x["conviction_score"], x["est_net_r"]),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    if not active_sessions_only or session_active:
        for cand in evaluated:
            if not should_alert_candidate(cand, prior_alerts):
                continue
            if (
                cand["win_prob_pct"] >= args.min_win_prob
                and cand["conviction_score"] >= args.min_conviction
                and cand["est_net_r"] >= args.min_net_r
            ):
                selected.append(cand)
                if len(selected) >= max_per_session:
                    break

    for c in evaluated:
        is_sel = any(s["signal_id"] == c["signal_id"] for s in selected)
        log(
            f"[SCAN] {c['symbol']:8s} | {c['direction']:5s} | {c['session']:14s} "
            f"| {c['setup']:34s} | win%={c['win_prob_pct']:4.1f}% | score={c['conviction_score']:4.1f} "
            f"| smc={c['smc_score']:.2f} vp={c['vp_score']:.2f} | net_R={c['est_net_r']:+.3f}R "
            f"| age={c['bar_age_hours']:4.1f}h | id={c['signal_id']} | selected={is_sel}"
        )

    append_signals_csv(args.signals_file, selected)
    write_approval_queue(
        path_str=args.queue_file,
        candidates=selected,
        current_session=current_session,
        session_active=session_active,
        max_per_session=max_per_session,
    )
    send_ntfy_alert(selected, current_session)

    log("\n==== RESULTS ====")
    log(
        f"SESSION_SIGNALS | queued_now={len(selected):2d} | max_per_session={max_per_session} "
        f"| session={current_session} | daily_cap=NONE | approval=MANUAL"
    )
    for c in selected:
        log(
            f"SIGNAL | id={c['signal_id']} | {c['symbol']:8s} | {c['direction']:5s} "
            f"| win%={c['win_prob_pct']:4.1f}% | entry={c['entry']} | SL={c['stop_loss']} "
            f"| TP={c['take_profit']} | net_R={c['est_net_r']:+.3f}R | score={c['conviction_score']:4.1f} "
            f"| bar={c['bar_timestamp']} | {c['session']} | {c['setup']}"
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"[FATAL] {type(exc).__name__}: {exc}")
        sys.exit(1)
