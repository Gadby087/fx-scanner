#!/usr/bin/env python3
"""Forex/Crypto Scanner AI with marked-up live chart alerts + closed-loop outcome tracking & self-rating."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import yfinance as yf

FX_SYMBOLS = {
    "EUR/USD": "EURUSD=X",
    "AUD/USD": "AUDUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "EUR/JPY": "EURJPY=X",
    "USD/CHF": "USDCHF=X",
    "USD/CAD": "USDCAD=X",
    "GBP/JPY": "GBPJPY=X",
    "NZD/USD": "NZDUSD=X",
    "EUR/GBP": "EURGBP=X",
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

LEDGER_COLUMNS = [
    "signal_id",
    "created_at",
    "bar_timestamp",
    "symbol",
    "group",
    "direction",
    "session",
    "setup",
    "pattern_mode",
    "confirmations",
    "entry",
    "stop_loss",
    "take_profit",
    "poc",
    "est_net_r",
    "win_prob_pct",
    "conviction_score",
    "outcome",
    "realized_r",
    "exit_reason",
    "bars_held",
    "resolved_at",
]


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


def _clean_ntfy_header(text: str, max_len: int = 240) -> str:
    single_line = " ".join(str(text).replace("\r", " ").replace("\n", " ").split())
    ascii_only = single_line.encode("ascii", "ignore").decode("ascii")
    return ascii_only[:max_len].strip()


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
    """Build rolling volume-at-price profile to find POC and HVN friction."""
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
    prev_upper_wick = (
        float(prev1["upper_wick_ratio"]) if pd.notna(prev1["upper_wick_ratio"]) else 0.0
    )
    prev_lower_wick = (
        float(prev1["lower_wick_ratio"]) if pd.notna(prev1["lower_wick_ratio"]) else 0.0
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

    ob_zone: dict[str, Any] | None = None
    fvg_zone: dict[str, Any] | None = None
    sweep_point: dict[str, Any] | None = None
    bos_level: float | None = None
    choch_level: float | None = None

    pullback_valid = False
    rejection_valid = False
    pullback_quality = 0.0
    rejection_quality = 0.0

    safe_atr = max(atr, 1e-12)
    ext_from_ema20_atr = abs(entry - ema20) / safe_atr
    not_overextended_close = ext_from_ema20_atr <= 1.15

    no_post_spike_chop = not (
        prev_upper_wick >= 0.45 and float(prev1["High"]) - entry > atr * 0.70
    ) and not (
        prev_lower_wick >= 0.45 and entry - float(prev1["Low"]) > atr * 0.70
    )

    if direction == "LONG":
        bos = entry > swing_high
        if bos:
            bos_level = swing_high
        choch = (
            float(prev1["Close"]) < float(prev1["ema200"]) or swing_high < prev_swing_high
        ) and (entry > swing_high or low_px <= swing_low)
        if choch:
            choch_level = prev_swing_high if swing_high < prev_swing_high else swing_high

        swept_low = min(low_px, float(prev1["Low"])) < min(swing_low, prev_swing_low)
        reclaimed = (
            entry > swing_low
            and entry > open_px
            and not_overextended_close
            and no_post_spike_chop
        )
        liq_sweep = swept_low and reclaimed
        if liq_sweep:
            sweep_idx = idx_pos if low_px <= float(prev1["Low"]) else idx_pos - 1
            sweep_px = min(low_px, float(prev1["Low"]))
            sweep_point = {"idx": sweep_idx, "price": sweep_px, "level": swing_low}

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
            ob_mid = 0.5 * (ob_low + ob_high)
            close_to_ob = abs(entry - ob_mid) <= atr * 1.35
            not_blown_through = entry >= ob_low - atr * 0.15
            touching_or_above = entry >= ob_low and low_px <= ob_high + atr * 0.35
            if (
                is_bear_candle
                and impulse_after
                and not_blown_through
                and touching_or_above
                and close_to_ob
            ):
                valid_ob = True
                ob_anchor_price = ob_low
                ob_zone = {"start_idx": k, "low": ob_low, "high": ob_high}
                break

        for k in range(max(idx_pos - 3, 2), idx_pos + 1):
            k_row = df.iloc[k]
            if bool(k_row.get("has_bull_fvg", False)):
                fvg_low = float(k_row["bull_fvg_low"])
                fvg_high = float(k_row["bull_fvg_high"])
                if entry >= fvg_low and low_px <= fvg_high + atr * 0.25:
                    fvg_present = True
                    fvg_zone = {"start_idx": max(k - 2, 0), "low": fvg_low, "high": fvg_high}
                    break

        not_late_spike = not (
            (high_px - entry) > atr * 0.65 or upper_wick_ratio >= 0.45
        )
        in_pullback_zone = (
            low_px <= max(ema20, ema50) + atr * 0.20
            and entry >= min(ema20, ema50) - atr * 0.35
            and entry > ema200
            and not_overextended_close
            and not_late_spike
            and no_post_spike_chop
        )
        bullish_continuation_close = entry > open_px and (
            entry >= ema20 * 0.999 or valid_ob or fvg_present
        )
        if in_pullback_zone and bullish_continuation_close and low_px > swing_low - atr * 0.5:
            pullback_valid = True
            zone_dist = abs(entry - ema20) / safe_atr
            pullback_quality = float(
                np.clip(
                    0.58
                    + (0.20 if valid_ob or fvg_present else 0.05)
                    + max(0.0, 0.22 - zone_dist * 0.16),
                    0.0,
                    1.0,
                )
            )

        strong_lower_wick = (
            lower_wick_ratio >= 0.45
            and entry > open_px
            and entry > ema200
            and not_overextended_close
            and not_late_spike
            and no_post_spike_chop
        )
        if (strong_lower_wick or liq_sweep) and (
            valid_ob or fvg_present or low_px <= ema50 + atr * 0.30
        ):
            rejection_valid = True
            rejection_quality = float(
                np.clip(
                    0.52
                    + min(lower_wick_ratio * 0.65, 0.30)
                    + (0.15 if liq_sweep else 0.0)
                    + (0.10 if valid_ob or fvg_present else 0.0),
                    0.0,
                    1.0,
                )
            )

        if ob_anchor_price is not None and abs(entry - ob_anchor_price) <= atr * 1.8:
            invalidation_price = min(low_px, ob_anchor_price)
        else:
            invalidation_price = max(low_px, swing_low) if low_px < swing_low - atr * 0.7 else low_px

    else:
        bos = entry < swing_low
        if bos:
            bos_level = swing_low
        choch = (
            float(prev1["Close"]) > float(prev1["ema200"]) or swing_low > prev_swing_low
        ) and (entry < swing_low or high_px >= swing_high)
        if choch:
            choch_level = prev_swing_low if swing_low > prev_swing_low else swing_low

        swept_high = max(high_px, float(prev1["High"])) > max(
            swing_high, prev_swing_high
        )
        reclaimed_short = (
            entry < swing_high
            and entry < open_px
            and not_overextended_close
            and no_post_spike_chop
        )
        liq_sweep = swept_high and reclaimed_short
        if liq_sweep:
            sweep_idx = idx_pos if high_px >= float(prev1["High"]) else idx_pos - 1
            sweep_px = max(high_px, float(prev1["High"]))
            sweep_point = {"idx": sweep_idx, "price": sweep_px, "level": swing_high}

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
            ob_mid = 0.5 * (ob_low + ob_high)
            close_to_ob = abs(entry - ob_mid) <= atr * 1.35
            not_blown_through = entry <= ob_high + atr * 0.15
            touching_or_below = entry <= ob_high and high_px >= ob_low - atr * 0.35
            if (
                is_bull_candle
                and impulse_down
                and not_blown_through
                and touching_or_below
                and close_to_ob
            ):
                valid_ob = True
                ob_anchor_price = ob_high
                ob_zone = {"start_idx": k, "low": ob_low, "high": ob_high}
                break

        for k in range(max(idx_pos - 3, 2), idx_pos + 1):
            k_row = df.iloc[k]
            if bool(k_row.get("has_bear_fvg", False)):
                fvg_low = float(k_row["bear_fvg_low"])
                fvg_high = float(k_row["bear_fvg_high"])
                if entry <= fvg_high and high_px >= fvg_low - atr * 0.25:
                    fvg_present = True
                    fvg_zone = {"start_idx": max(k - 2, 0), "low": fvg_low, "high": fvg_high}
                    break

        not_late_rebound = not (
            (entry - low_px) > atr * 0.65 or lower_wick_ratio >= 0.45
        )
        in_pullback_zone = (
            high_px >= min(ema20, ema50) - atr * 0.20
            and entry <= max(ema20, ema50) + atr * 0.35
            and entry < ema200
            and not_overextended_close
            and not_late_rebound
            and no_post_spike_chop
        )
        bearish_continuation_close = entry < open_px and (
            entry <= ema20 * 1.001 or valid_ob or fvg_present
        )
        if in_pullback_zone and bearish_continuation_close and high_px < swing_high + atr * 0.5:
            pullback_valid = True
            zone_dist = abs(entry - ema20) / safe_atr
            pullback_quality = float(
                np.clip(
                    0.58
                    + (0.20 if valid_ob or fvg_present else 0.05)
                    + max(0.0, 0.22 - zone_dist * 0.16),
                    0.0,
                    1.0,
                )
            )

        strong_upper_wick = (
            upper_wick_ratio >= 0.45
            and entry < open_px
            and entry < ema200
            and not_overextended_close
            and not_late_rebound
            and no_post_spike_chop
        )
        if (strong_upper_wick or liq_sweep) and (
            valid_ob or fvg_present or high_px >= ema50 - atr * 0.30
        ):
            rejection_valid = True
            rejection_quality = float(
                np.clip(
                    0.52
                    + min(upper_wick_ratio * 0.65, 0.30)
                    + (0.15 if liq_sweep else 0.0)
                    + (0.10 if valid_ob or fvg_present else 0.0),
                    0.0,
                    1.0,
                )
            )

        if ob_anchor_price is not None and abs(ob_anchor_price - entry) <= atr * 1.8:
            invalidation_price = max(high_px, ob_anchor_price)
        else:
            invalidation_price = min(high_px, swing_high) if high_px > swing_high + atr * 0.7 else high_px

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
        "chart_meta": {
            "idx_pos": idx_pos,
            "bos_level": bos_level,
            "choch_level": choch_level,
            "ob_zone": ob_zone,
            "fvg_zone": fvg_zone,
            "sweep_point": sweep_point,
        },
    }


def _draw_trendline(
    ax: plt.Axes, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, is_long: bool
) -> None:
    n_bars = len(closes)
    if n_bars < 8:
        return

    series = lows if is_long else highs
    pivots: list[tuple[int, float]] = []
    for i in range(2, n_bars - 2):
        window = series[i - 2 : i + 3]
        if is_long and series[i] == np.min(window):
            pivots.append((i, float(series[i])))
        elif not is_long and series[i] == np.max(window):
            pivots.append((i, float(series[i])))

    if len(pivots) >= 2:
        (x1, y1), (x2, y2) = pivots[0], pivots[-1]
        if x2 > x1:
            slope = (y2 - y1) / (x2 - x1)
            x_end = n_bars - 0.5
            y_end = y2 + slope * (x_end - x2)
            ax.plot(
                [x1, x_end],
                [y1, y_end],
                color="#38bdf8" if is_long else "#fb7185",
                linestyle="--",
                linewidth=1.5,
                alpha=0.92,
                zorder=4,
            )
            ax.text(
                float(np.clip(x1 + 0.3, 0.5, max(0.5, n_bars - 12.0))),
                y1,
                " TRENDLINE",
                color="#7dd3fc" if is_long else "#fda4af",
                fontsize=7.5,
                fontweight="bold",
                va="top" if is_long else "bottom",
                clip_on=True,
                zorder=6,
            )
            return

    x_arr = np.arange(n_bars, dtype=float)
    slope, intercept = np.polyfit(x_arr, closes, 1)
    y_fit = slope * x_arr + intercept
    ax.plot(
        [0, n_bars - 0.5],
        [y_fit[0], y_fit[-1]],
        color="#38bdf8" if is_long else "#fb7185",
        linestyle="--",
        linewidth=1.4,
        alpha=0.85,
        zorder=4,
    )


def render_signal_chart(
    df: pd.DataFrame, cand: dict[str, Any], out_dir: str = "charts"
) -> str | None:
    try:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        meta = cand.get("_chart_meta", {})
        sig_idx = int(meta.get("idx_pos", len(df) - 1))

        end_idx = min(len(df), sig_idx + 2)
        start_idx = max(0, end_idx - 48)
        sub = df.iloc[start_idx:end_idx].copy()
        if sub.empty:
            return None

        n_bars = len(sub)
        x = np.arange(n_bars)
        sig_rel_x = max(0, min(n_bars - 1, sig_idx - start_idx))
        is_long = cand["direction"] == "LONG"

        fig, ax = plt.subplots(figsize=(11.8, 6.4), dpi=150)
        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#0f172a")

        opens = sub["Open"].to_numpy(dtype=float)
        highs = sub["High"].to_numpy(dtype=float)
        lows = sub["Low"].to_numpy(dtype=float)
        closes = sub["Close"].to_numpy(dtype=float)

        for i in range(n_bars):
            bull = closes[i] >= opens[i]
            color = "#22c55e" if bull else "#ef4444"
            ax.plot([i, i], [lows[i], highs[i]], color=color, linewidth=1.1, zorder=3)
            body_bottom = min(opens[i], closes[i])
            body_h = max(abs(closes[i] - opens[i]), (highs[i] - lows[i]) * 0.03 + 1e-9)
            ax.add_patch(
                Rectangle(
                    (i - 0.32, body_bottom),
                    0.64,
                    body_h,
                    facecolor=color,
                    edgecolor=color,
                    zorder=4,
                )
            )

        if "ema20" in sub.columns:
            ax.plot(x, sub["ema20"].to_numpy(dtype=float), color="#38bdf8", linewidth=1.0, alpha=0.65)
        if "ema50" in sub.columns:
            ax.plot(x, sub["ema50"].to_numpy(dtype=float), color="#f59e0b", linewidth=1.0, alpha=0.65)

        _draw_trendline(ax, highs, lows, closes, is_long=is_long)

        ob_zone = meta.get("ob_zone")
        if ob_zone:
            ob_x0 = max(0, int(ob_zone["start_idx"]) - start_idx)
            ob_low = float(ob_zone["low"])
            ob_high = float(ob_zone["high"])
            ax.add_patch(
                Rectangle(
                    (ob_x0, ob_low),
                    max(1, n_bars - 1 - ob_x0 + 0.6),
                    max(ob_high - ob_low, 1e-9),
                    facecolor="#a855f7",
                    edgecolor="#c084fc",
                    alpha=0.22,
                    linestyle="--",
                    linewidth=1.0,
                    zorder=2,
                )
            )
            ax.text(
                float(np.clip(ob_x0 + 0.3, 0.8, max(0.8, n_bars - 16.0))),
                ob_high,
                f" OB/OD ({ob_low:.5g}-{ob_high:.5g})",
                color="#e9d5ff",
                fontsize=8,
                fontweight="bold",
                ha="left",
                va="bottom",
                clip_on=True,
                zorder=6,
            )

        fvg_zone = meta.get("fvg_zone")
        if fvg_zone:
            fvg_x0 = max(0, int(fvg_zone["start_idx"]) - start_idx)
            fvg_low = float(fvg_zone["low"])
            fvg_high = float(fvg_zone["high"])
            ax.add_patch(
                Rectangle(
                    (fvg_x0, fvg_low),
                    max(1, n_bars - 1 - fvg_x0 + 0.6),
                    max(fvg_high - fvg_low, 1e-9),
                    facecolor="#06b6d4",
                    edgecolor="#22d3ee",
                    alpha=0.18,
                    linestyle=":",
                    linewidth=1.0,
                    zorder=2,
                )
            )
            ax.text(
                float(np.clip(fvg_x0 + 0.3, 0.8, max(0.8, n_bars - 12.0))),
                fvg_low,
                " VALID FVG",
                color="#67e8f9",
                fontsize=8,
                fontweight="bold",
                ha="left",
                va="top",
                clip_on=True,
                zorder=6,
            )

        bos_lvl = meta.get("bos_level")
        if bos_lvl is not None:
            line_x0 = max(0, sig_rel_x - 16)
            ax.plot([line_x0, n_bars - 0.5], [float(bos_lvl), float(bos_lvl)], color="#f472b6", linestyle="-.", linewidth=1.2, zorder=5)
            ax.text(float(np.clip(line_x0 + 0.3, 0.8, max(0.8, n_bars - 14.0))), float(bos_lvl), f" BOS ({float(bos_lvl):.5g})", color="#f9a8d4", fontsize=8, fontweight="bold", ha="left", va="bottom", clip_on=True, zorder=6)

        choch_lvl = meta.get("choch_level")
        if choch_lvl is not None:
            line_x0 = max(0, sig_rel_x - 20)
            ax.plot([line_x0, n_bars - 0.5], [float(choch_lvl), float(choch_lvl)], color="#c084fc", linestyle=":", linewidth=1.3, zorder=5)
            ax.text(float(np.clip(line_x0 + 0.3, 0.8, max(0.8, n_bars - 15.0))), float(choch_lvl), f" CHOCH ({float(choch_lvl):.5g})", color="#d8b4fe", fontsize=8, fontweight="bold", ha="left", va="top", clip_on=True, zorder=6)

        sweep_pt = meta.get("sweep_point")
        if sweep_pt:
            sw_x = max(0, min(n_bars - 1, int(sweep_pt["idx"]) - start_idx))
            sw_px = float(sweep_pt["price"])
            ax.scatter([sw_x], [sw_px], color="#facc15", s=75, marker="v" if not is_long else "^", zorder=6)
            ax.annotate("VALID LIQ SWEEP", xy=(sw_x, sw_px), xytext=(sw_x, sw_px), color="#fde047", fontsize=8, fontweight="bold", ha="center", va="top" if is_long else "bottom", clip_on=True)

        poc = float(cand["poc"])
        ax.axhline(poc, color="#fb923c", linestyle=":", linewidth=1.25, alpha=0.9, zorder=3)
        ax.text(0.2, poc, f" VP POC: {poc:.5g}", color="#fdba74", fontsize=8, fontweight="bold", ha="left", va="bottom", clip_on=True, zorder=6)

        entry = float(cand["entry"])
        sl = float(cand["stop_loss"])
        tp = float(cand["take_profit"])

        ax.axhline(entry, color="#e2e8f0", linestyle="-", linewidth=1.3, zorder=5)
        ax.axhline(sl, color="#f43f5e", linestyle="--", linewidth=1.3, zorder=5)
        ax.axhline(tp, color="#10b981", linestyle="--", linewidth=1.3, zorder=5)

        ax.scatter([sig_rel_x], [entry], color="#22c55e" if is_long else "#ef4444", edgecolor="#ffffff", linewidth=0.8, s=95, marker="^" if is_long else "v", zorder=7)

        conf_text = cand.get("confirmations", "").replace(",", "+") or "CONFIRMED"
        ax.text(
            max(0.5, sig_rel_x - 0.6),
            entry,
            f"ENTRY CONF: {conf_text} ",
            color="#f8fafc",
            fontsize=7.5,
            fontweight="bold",
            ha="right",
            va="bottom" if is_long else "top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#1e293b", edgecolor="#38bdf8", alpha=0.9),
            clip_on=True,
            zorder=8,
        )

        right_x = n_bars - 0.3
        ax.text(right_x, entry, f" ENTRY {entry:.5g}", color="#f8fafc", fontsize=8.5, fontweight="bold", ha="left", va="center", clip_on=True)
        ax.text(right_x, sl, f" SL {sl:.5g}", color="#fda4af", fontsize=8.5, fontweight="bold", ha="left", va="center", clip_on=True)
        ax.text(right_x, tp, f" TP {tp:.5g}", color="#6ee7b7", fontsize=8.5, fontweight="bold", ha="left", va="center", clip_on=True)

        tick_step = max(1, n_bars // 8)
        tick_positions = list(range(0, n_bars, tick_step))
        tick_labels = [to_utc_datetime(sub.index[idx]).strftime("%m-%d %H:%M") for idx in tick_positions]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, color="#94a3b8", fontsize=8)
        ax.tick_params(axis="y", colors="#94a3b8", labelsize=8)
        ax.set_xlim(-1.4, n_bars + 6.2)

        all_levels = [lows.min(), highs.max(), entry, sl, tp, poc]
        y_min, y_max = min(all_levels), max(all_levels)
        pad = max((y_max - y_min) * 0.09, 1e-6)
        ax.set_ylim(y_min - pad, y_max + pad)

        ax.grid(True, color="#1e293b", linestyle="-", linewidth=0.6, alpha=0.8)
        for spine in ax.spines.values():
            spine.set_color("#334155")

        grade = cand.get("rating_grade", "N/A")
        title = (
            f"{cand['symbol']} {cand['direction']} | {cand['setup']} | "
            f"Win {cand['win_prob_pct']:.1f}% | NetR {cand['est_net_r']:+.2f}R | "
            f"Score {cand['conviction_score']} | Grade {grade} ({cand['session']})"
        )
        ax.set_title(title, color="#f8fafc", fontsize=10, fontweight="bold", pad=10)

        safe_sym = cand["symbol"].replace("/", "_")
        out_path = Path(out_dir) / f"{safe_sym}_{cand['signal_id']}.png"
        plt.tight_layout()
        fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        return str(out_path)
    except Exception as exc:
        log(f"[CHART_WARN] Could not render chart for {cand.get('symbol')}: {exc}")
        return None


def _passes_pre_alert_sanity(cand: dict[str, Any], atr: float) -> bool:
    entry = float(cand["entry"])
    sl = float(cand["stop_loss"])
    tp = float(cand["take_profit"])
    direction = cand["direction"]
    min_gap = max(atr * 0.15, 1e-6)

    if direction == "LONG":
        return sl < entry - min_gap and tp > entry + min_gap
    return sl > entry + min_gap and tp < entry - min_gap


def load_ledger(ledger_path: str) -> pd.DataFrame:
    path = Path(ledger_path)
    if not path.exists():
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        log(f"[LEDGER_WARN] Could not read {ledger_path}: {exc}")
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    for col in LEDGER_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[LEDGER_COLUMNS].copy()


def save_ledger(ledger_path: str, df: pd.DataFrame) -> None:
    Path(ledger_path).parent.mkdir(parents=True, exist_ok=True)
    df[LEDGER_COLUMNS].to_csv(ledger_path, index=False)


def resolve_open_alerts(
    ledger_df: pd.DataFrame,
    symbol_dfs: dict[str, pd.DataFrame],
    now_utc: datetime,
    max_hold_bars: int = 24,
) -> tuple[pd.DataFrame, int]:
    """Evaluate unresolved alerts against subsequent 1H bars (conservative SL-first on ties)."""
    if ledger_df.empty:
        return ledger_df, 0

    df = ledger_df.copy()
    resolved_count = 0

    for idx, row in df.iterrows():
        outcome = str(row.get("outcome", "PENDING") or "PENDING").strip().upper()
        if outcome != "PENDING":
            continue

        symbol = str(row.get("symbol", "")).strip()
        sym_df = symbol_dfs.get(symbol)
        if sym_df is None or sym_df.empty:
            continue

        try:
            created_dt = to_utc_datetime(row.get("bar_timestamp") or row.get("created_at"))
        except Exception:
            continue

        entry = float(row["entry"])
        sl = float(row["stop_loss"])
        tp = float(row["take_profit"])
        direction = str(row["direction"]).strip().upper()
        sl_dist = max(abs(entry - sl), 1e-12)

        sub_bars = sym_df[sym_df.index > created_dt]
        if sub_bars.empty:
            continue

        bars_seen = 0
        hit_outcome: str | None = None
        realized_r: float | None = None
        exit_reason: str | None = None

        for _, bar in sub_bars.iterrows():
            bars_seen += 1
            hi = float(bar["High"])
            lo = float(bar["Low"])
            cl = float(bar["Close"])

            if direction == "LONG":
                sl_hit = lo <= sl
                tp_hit = hi >= tp
                if sl_hit and tp_hit:
                    hit_outcome = "LOSS"
                    realized_r = -1.0
                    exit_reason = "SL_AND_TP_SAME_BAR_CONSERVATIVE"
                    break
                if sl_hit:
                    hit_outcome = "LOSS"
                    realized_r = -1.0
                    exit_reason = "SL_HIT"
                    break
                if tp_hit:
                    hit_outcome = "WIN"
                    realized_r = round((tp - entry) / sl_dist, 3)
                    exit_reason = "TP_HIT"
                    break
                if bars_seen >= max_hold_bars:
                    hit_outcome = "EXPIRED"
                    realized_r = round((cl - entry) / sl_dist, 3)
                    exit_reason = f"TIMEOUT_{max_hold_bars}B"
                    break
            else:
                sl_hit = hi >= sl
                tp_hit = lo <= tp
                if sl_hit and tp_hit:
                    hit_outcome = "LOSS"
                    realized_r = -1.0
                    exit_reason = "SL_AND_TP_SAME_BAR_CONSERVATIVE"
                    break
                if sl_hit:
                    hit_outcome = "LOSS"
                    realized_r = -1.0
                    exit_reason = "SL_HIT"
                    break
                if tp_hit:
                    hit_outcome = "WIN"
                    realized_r = round((entry - tp) / sl_dist, 3)
                    exit_reason = "TP_HIT"
                    break
                if bars_seen >= max_hold_bars:
                    hit_outcome = "EXPIRED"
                    realized_r = round((entry - cl) / sl_dist, 3)
                    exit_reason = f"TIMEOUT_{max_hold_bars}B"
                    break

        if hit_outcome is not None:
            df.at[idx, "outcome"] = hit_outcome
            df.at[idx, "realized_r"] = realized_r
            df.at[idx, "exit_reason"] = exit_reason
            df.at[idx, "bars_held"] = bars_seen
            df.at[idx, "resolved_at"] = now_utc.isoformat()
            resolved_count += 1

    return df, resolved_count


def _grade_from_rating(rating: float) -> str:
    if rating >= 85.0:
        return "A+"
    if rating >= 75.0:
        return "A"
    if rating >= 65.0:
        return "B"
    if rating >= 55.0:
        return "C"
    return "D"


def _bucket_stats(sub: pd.DataFrame) -> dict[str, Any]:
    closed = sub[sub["outcome"].isin(["WIN", "LOSS", "EXPIRED"])].copy()
    total_alerts = int(len(sub))
    wins = int((closed["outcome"] == "WIN").sum())
    losses = int((closed["outcome"] == "LOSS").sum())
    expired = int((closed["outcome"] == "EXPIRED").sum())
    pending = int((sub["outcome"] == "PENDING").sum())
    decisive = wins + losses

    r_vals = pd.to_numeric(closed["realized_r"], errors="coerce").dropna()
    gross_win_r = float(r_vals[r_vals > 0].sum()) if not r_vals.empty else 0.0
    gross_loss_r = float(abs(r_vals[r_vals < 0].sum())) if not r_vals.empty else 0.0
    profit_factor = (
        round(gross_win_r / gross_loss_r, 2)
        if gross_loss_r > 0
        else (round(gross_win_r, 2) if gross_win_r > 0 else 1.0)
    )
    avg_r = float(r_vals.mean()) if not r_vals.empty else 0.0
    win_rate = (wins / decisive) if decisive > 0 else 0.50

    # Bayesian shrinkage toward 50% win rate & 0.0R expectancy until sample size grows
    prior_n = 8.0
    smoothed_wr = (wins + prior_n * 0.50) / (decisive + prior_n)
    smoothed_avg_r = (float(r_vals.sum()) + prior_n * 0.0) / (len(r_vals) + prior_n)

    rating = float(
        np.clip(
            smoothed_wr * 60.0
            + np.clip((smoothed_avg_r + 0.5) / 1.5, 0.0, 1.0) * 25.0
            + np.clip(profit_factor / 2.5, 0.0, 1.0) * 15.0,
            0.0,
            100.0,
        )
    )

    return {
        "total_alerts": total_alerts,
        "pending": pending,
        "wins": wins,
        "losses": losses,
        "expired": expired,
        "decisive": decisive,
        "win_rate_pct": round(win_rate * 100.0, 1),
        "avg_realized_r": round(avg_r, 3),
        "profit_factor": profit_factor,
        "smoothed_win_rate": round(smoothed_wr, 4),
        "smoothed_avg_r": round(smoothed_avg_r, 4),
        "rating_score": round(rating, 1),
        "grade": _grade_from_rating(rating),
    }


def compute_self_rating(ledger_df: pd.DataFrame) -> dict[str, Any]:
    overall = _bucket_stats(ledger_df if not ledger_df.empty else pd.DataFrame(columns=LEDGER_COLUMNS))

    by_session: dict[str, Any] = {}
    by_symbol: dict[str, Any] = {}
    by_setup: dict[str, Any] = {}

    if not ledger_df.empty:
        for sess, g in ledger_df.groupby("session", dropna=True):
            by_session[str(sess)] = _bucket_stats(g)
        for sym, g in ledger_df.groupby("symbol", dropna=True):
            by_symbol[str(sym)] = _bucket_stats(g)
        for mode, g in ledger_df.groupby("pattern_mode", dropna=True):
            by_setup[str(mode)] = _bucket_stats(g)

    # Recent streak check (last 5 decisive outcomes)
    recent_streak = "NEUTRAL"
    streak_delta_win_pct = 0.0
    if not ledger_df.empty:
        dec = ledger_df[ledger_df["outcome"].isin(["WIN", "LOSS"])].tail(5)
        if len(dec) >= 3:
            last_3 = list(dec["outcome"].tail(3))
            if all(o == "LOSS" for o in last_3):
                recent_streak = "COLD_3L"
                streak_delta_win_pct = -3.5
            elif all(o == "WIN" for o in last_3):
                recent_streak = "HOT_3W"
                streak_delta_win_pct = +2.0

    return {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "overall": overall,
        "recent_streak": recent_streak,
        "streak_delta_win_pct": streak_delta_win_pct,
        "by_session": by_session,
        "by_symbol": by_symbol,
        "by_setup": by_setup,
    }


def apply_feedback_calibration(
    cand: dict[str, Any],
    rating_report: dict[str, Any],
    base_min_conviction: float,
) -> tuple[dict[str, Any], float]:
    """Adjust candidate probability, conviction, and effective min-conviction floor from prior alert outcomes."""
    out = dict(cand)
    sess_stats = rating_report["by_session"].get(str(cand["session"]))
    sym_stats = rating_report["by_symbol"].get(str(cand["symbol"]))
    setup_stats = rating_report["by_setup"].get(str(cand["pattern_mode"]))

    deltas_win: list[float] = []
    deltas_conv: list[float] = []
    floor_adj = 0.0

    for stats, weight in [(sess_stats, 0.50), (sym_stats, 0.30), (setup_stats, 0.20)]:
        if not stats or stats["decisive"] < 2:
            continue
        wr_edge = (stats["smoothed_win_rate"] - 0.52) * 18.0 * weight
        r_edge = np.clip(stats["smoothed_avg_r"], -0.8, 1.2) * 6.0 * weight
        deltas_win.append(float(wr_edge + r_edge))
        deltas_conv.append(float((stats["rating_score"] - 60.0) * 0.22 * weight))
        if stats["decisive"] >= 4 and stats["rating_score"] < 48.0:
            floor_adj += 4.0 * weight
        elif stats["decisive"] >= 4 and stats["rating_score"] >= 75.0:
            floor_adj -= 2.0 * weight

    streak_win_adj = float(rating_report.get("streak_delta_win_pct", 0.0))
    total_win_adj = float(np.clip(sum(deltas_win) + streak_win_adj, -8.0, 6.0))
    total_conv_adj = float(np.clip(sum(deltas_conv) + streak_win_adj * 1.4, -10.0, 8.0))

    out["win_prob_pct"] = round(
        float(np.clip(float(out["win_prob_pct"]) + total_win_adj, 45.0, 86.0)), 1
    )
    out["conviction_score"] = round(
        float(np.clip(float(out["conviction_score"]) + total_conv_adj, 0.0, 99.9)), 1
    )

    overall = rating_report.get("overall", {})
    out["rating_score"] = overall.get("rating_score", 50.0)
    out["rating_grade"] = overall.get("grade", "C")
    out["feedback_win_adj"] = round(total_win_adj, 2)
    out["feedback_conv_adj"] = round(total_conv_adj, 2)

    effective_min_conv = float(np.clip(base_min_conviction + floor_adj, 55.0, 82.0))
    return out, effective_min_conv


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

    cand = {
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
        "_chart_meta": setup_data["chart_meta"],
    }
    return cand if _passes_pre_alert_sanity(cand, atr) else None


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


def strip_internal_fields(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in c.items() if not k.startswith("_")} for c in candidates]


def append_signals_csv(path_str: str, candidates: list[dict[str, Any]]) -> None:
    clean = strip_internal_fields(candidates)
    if not clean:
        return
    path = Path(path_str)
    df_new = pd.DataFrame(clean)
    if path.exists():
        try:
            df_old = pd.read_csv(path)
            merged = pd.concat([df_old, df_new], ignore_index=True)
            merged.to_csv(path, index=False)
            return
        except Exception as exc:
            log(f"[WARN] Rewriting {path_str} due to read/merge issue: {exc}")
    df_new.to_csv(path, index=False)


def append_to_ledger(ledger_df: pd.DataFrame, candidates: list[dict[str, Any]]) -> pd.DataFrame:
    if not candidates:
        return ledger_df
    existing_ids = set(ledger_df["signal_id"].astype(str)) if not ledger_df.empty else set()
    rows = []
    for c in candidates:
        sid = str(c["signal_id"])
        if sid in existing_ids:
            continue
        rows.append(
            {
                "signal_id": sid,
                "created_at": c["created_at"],
                "bar_timestamp": c["bar_timestamp"],
                "symbol": c["symbol"],
                "group": c["group"],
                "direction": c["direction"],
                "session": c["session"],
                "setup": c["setup"],
                "pattern_mode": c["pattern_mode"],
                "confirmations": c["confirmations"],
                "entry": c["entry"],
                "stop_loss": c["stop_loss"],
                "take_profit": c["take_profit"],
                "poc": c["poc"],
                "est_net_r": c["est_net_r"],
                "win_prob_pct": c["win_prob_pct"],
                "conviction_score": c["conviction_score"],
                "outcome": "PENDING",
                "realized_r": np.nan,
                "exit_reason": "",
                "bars_held": 0,
                "resolved_at": "",
            }
        )
    if not rows:
        return ledger_df
    return pd.concat([ledger_df, pd.DataFrame(rows)], ignore_index=True)


def write_approval_queue(
    path_str: str,
    candidates: list[dict[str, Any]],
    current_session: str,
    session_active: bool,
    max_per_session: int,
    rating_report: dict[str, Any],
) -> None:
    clean = strip_internal_fields(candidates)
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "policy": "MANUAL_APPROVAL_REQUIRED_TOP_PER_ACTIVE_SESSION_SELF_RATED",
        "current_utc_session": current_session,
        "active_session_window": session_active,
        "max_per_session": max_per_session,
        "scanner_rating": rating_report["overall"],
        "recent_streak": rating_report["recent_streak"],
        "candidates": clean,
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

    for c in candidates:
        summary_msg = _clean_ntfy_header(
            f"[{c['signal_id']}] {c['symbol']} {c['direction']} ({c['setup']}) | "
            f"Win {c['win_prob_pct']:.1f}% | E {c['entry']} | SL {c['stop_loss']} | "
            f"TP {c['take_profit']} | NetR {c['est_net_r']:+.2f}R | "
            f"Score {c['conviction_score']} | Rating {c.get('rating_grade', 'C')} ({c.get('rating_score', 50.0)})",
            max_len=360,
        )
        title_msg = _clean_ntfy_header(
            f"{c['symbol']} {c['direction']} ({session_name}) Win {c['win_prob_pct']:.1f}%",
            max_len=120,
        )
        base_headers = {
            "Title": title_msg,
            "Priority": "high",
            "Tags": "chart_with_upwards_trend",
        }
        chart_path = c.get("chart_path")
        sent_image = False

        if chart_path and Path(chart_path).exists():
            img_headers = {
                **base_headers,
                "Filename": _clean_ntfy_header(Path(chart_path).name, max_len=80),
                "Message": summary_msg,
            }
            try:
                with open(chart_path, "rb") as img_fh:
                    resp = requests.put(
                        f"{server}/{topic}",
                        data=img_fh,
                        headers=img_headers,
                        timeout=25,
                    )
                resp.raise_for_status()
                sent_image = True
                log(f"[NTFY] Sent annotated chart alert for {c['symbol']} [{c['signal_id']}] to '{server}/{topic}'.")
            except requests.RequestException as exc:
                log(f"[NTFY_WARN] Image PUT failed for {c['symbol']}: {exc}; retrying text alert.")

        if not sent_image:
            try:
                resp = requests.post(
                    f"{server}/{topic}",
                    data=summary_msg.encode("utf-8"),
                    headers=base_headers,
                    timeout=15,
                )
                resp.raise_for_status()
                log(f"[NTFY] Sent text alert for {c['symbol']} [{c['signal_id']}] to '{server}/{topic}'.")
            except requests.RequestException as exc:
                log(f"[NTFY_WARN] Failed to send alert for {c['symbol']}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Forex/Crypto Scanner AI with self-rating outcome feedback loop"
    )
    parser.add_argument("--fx-spread-bps", type=float, default=1.5)
    parser.add_argument("--crypto-spread-bps", type=float, default=11.0)
    parser.add_argument("--slippage-bps", type=float, default=0.5)
    parser.add_argument("--carry-drag-pct", type=float, default=1.5)
    parser.add_argument("--min-conviction", type=float, default=64.0)
    parser.add_argument("--min-net-r", type=float, default=1.25)
    parser.add_argument("--min-win-prob", type=float, default=56.0)
    parser.add_argument("--max-bar-age-hours", type=float, default=6.0)
    parser.add_argument("--max-hold-bars", type=int, default=24)
    parser.add_argument("--lookback-bars", type=int, default=3)
    parser.add_argument("--active-sessions-only", type=str, default="true")
    parser.add_argument("--max-per-session", type=int, default=2)
    parser.add_argument("--signals-file", type=str, default="signals_log.csv")
    parser.add_argument("--ledger-file", type=str, default="alert_ledger.csv")
    parser.add_argument("--rating-file", type=str, default="performance_rating.json")
    parser.add_argument("--queue-file", type=str, default="pending_approval.json")
    parser.add_argument("--charts-dir", type=str, default="charts")
    args = parser.parse_args()

    active_sessions_only = parse_bool(args.active_sessions_only, default=True)
    lookback_bars = max(int(args.lookback_bars), 1)
    max_per_session = max(int(args.max_per_session), 1)
    max_hold_bars = max(int(args.max_hold_bars), 4)

    now_utc = datetime.now(timezone.utc)
    today_str = now_utc.strftime("%Y-%m-%d")
    current_session, _, session_active = classify_session(now_utc)
    prior_alerts = load_prior_alerts(args.signals_file)
    ledger_df = load_ledger(args.ledger_file)

    log(f"Forex Scanner AI started at {now_utc.isoformat()} | UTC Date: {today_str}")
    log(f"Session: {current_session} (active={session_active}) | active_sessions_only={active_sessions_only}")

    context_dfs: dict[str, pd.DataFrame] = {}
    for ctx_key, ctx_ticker in CONTEXT_TICKERS.items():
        ctx_df = fetch_1h(ctx_ticker, period="60d")
        if not ctx_df.empty:
            context_dfs[ctx_key] = ctx_df

    evaluated: list[dict[str, Any]] = []
    symbol_dfs: dict[str, pd.DataFrame] = {}

    # Always fetch symbol 1H data so prior PENDING alerts can be resolved even during off-peak hours
    for group, mapping, bps in [
        ("FX", FX_SYMBOLS, args.fx_spread_bps),
        ("CRYPTO", CRYPTO_SYMBOLS, args.crypto_spread_bps),
    ]:
        for sym, ticker in mapping.items():
            df = fetch_1h(ticker, period="60d")
            if df.empty:
                log(f"[DATA_WARN] {sym:8s} ({ticker}): empty or <220 1H bars")
                continue
            symbol_dfs[sym] = df

            if active_sessions_only and not session_active:
                continue

            last_bar_dt = to_utc_datetime(df.index[-1])
            bar_age_h = (now_utc - last_bar_dt).total_seconds() / 3600.0
            if bar_age_h > args.max_bar_age_hours:
                log(f"[DATA_STALE] {sym:8s}: latest bar is {bar_age_h:.1f}h old")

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
            if cand is not None:
                evaluated.append(cand)

    ledger_df, resolved_count = resolve_open_alerts(
        ledger_df=ledger_df,
        symbol_dfs=symbol_dfs,
        now_utc=now_utc,
        max_hold_bars=max_hold_bars,
    )
    rating_report = compute_self_rating(ledger_df)
    Path(args.rating_file).write_text(json.dumps(rating_report, indent=2), encoding="utf-8")

    ov = rating_report["overall"]
    log(
        f"[RATING] resolved_now={resolved_count} | W={ov['wins']} L={ov['losses']} "
        f"EXP={ov['expired']} PENDING={ov['pending']} | WR={ov['win_rate_pct']:.1f}% "
        f"| avg_R={ov['avg_realized_r']:+.3f}R | PF={ov['profit_factor']:.2f} "
        f"| grade={ov['grade']} ({ov['rating_score']}) | streak={rating_report['recent_streak']}"
    )

    calibrated: list[tuple[dict[str, Any], float]] = []
    for cand in evaluated:
        cal_cand, eff_min_conv = apply_feedback_calibration(
            cand=cand,
            rating_report=rating_report,
            base_min_conviction=args.min_conviction,
        )
        calibrated.append((cal_cand, eff_min_conv))

    calibrated.sort(
        key=lambda item: (
            item[0]["win_prob_pct"],
            item[0]["conviction_score"],
            item[0]["est_net_r"],
        ),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    if not active_sessions_only or session_active:
        for cand, eff_min_conv in calibrated:
            if not should_alert_candidate(cand, prior_alerts):
                continue
            if (
                cand["win_prob_pct"] >= args.min_win_prob
                and cand["conviction_score"] >= eff_min_conv
                and cand["est_net_r"] >= args.min_net_r
            ):
                sym_df = symbol_dfs.get(cand["symbol"])
                if sym_df is not None:
                    cand["chart_path"] = render_signal_chart(sym_df, cand, out_dir=args.charts_dir)
                selected.append(cand)
                if len(selected) >= max_per_session:
                    break

    for c, eff_min_conv in calibrated:
        is_sel = any(s["signal_id"] == c["signal_id"] for s in selected)
        log(
            f"[SCAN] {c['symbol']:8s} | {c['direction']:5s} | {c['session']:14s} "
            f"| win%={c['win_prob_pct']:4.1f}% (adj {c['feedback_win_adj']:+.2f}) "
            f"| score={c['conviction_score']:4.1f} (floor {eff_min_conv:.1f}) "
            f"| net_R={c['est_net_r']:+.3f}R | selected={is_sel}"
        )

    ledger_df = append_to_ledger(ledger_df, selected)
    save_ledger(args.ledger_file, ledger_df)
    append_signals_csv(args.signals_file, selected)
    write_approval_queue(
        path_str=args.queue_file,
        candidates=selected,
        current_session=current_session,
        session_active=session_active,
        max_per_session=max_per_session,
        rating_report=rating_report,
    )
    send_ntfy_alert(selected, current_session)

    log("\n==== RESULTS ====")
    log(
        f"SESSION_SIGNALS | queued_now={len(selected):2d} | max_per_session={max_per_session} "
        f"| session={current_session} | scanner_grade={ov['grade']} ({ov['rating_score']})"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"[FATAL] {type(exc).__name__}: {exc}")
        sys.exit(1)
