#!/usr/bin/env python3
"""Forex/Crypto Scanner AI v4.5: 1-4B SMC window + sweep-enforced retests + NA-safe CSV loading + guaranteed RESULTS output."""

import argparse
from datetime import datetime, timedelta, timezone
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

NEWS_CALENDAR_URLS = [
    "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
    "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
]

NA_VALUES = ["NA", "N/A", "na", "n/a", "null", "NULL", "None", "NONE", "nan", "NaN", ""]

LEDGER_COLUMNS = [
    "signal_id",
    "created_at",
    "bar_timestamp",
    "symbol",
    "group",
    "direction",
    "session",
    "setup",
    "tier",
    "entry_mode",
    "pattern_mode",
    "confirmations",
    "entry",
    "fill_price",
    "stop_loss",
    "take_profit",
    "poc",
    "regime",
    "pd_zone",
    "mtf_4h_bias",
    "est_net_r",
    "raw_win_prob_pct",
    "win_prob_pct",
    "conviction_score",
    "outcome",
    "realized_r",
    "exit_reason",
    "bars_held",
    "resolved_at",
]

NUMERIC_LEDGER_COLUMNS = [
    "entry",
    "fill_price",
    "stop_loss",
    "take_profit",
    "poc",
    "est_net_r",
    "raw_win_prob_pct",
    "win_prob_pct",
    "conviction_score",
    "realized_r",
    "bars_held",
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


def to_utc_datetime(ts_val: Any) -> datetime:
    ts = pd.Timestamp(ts_val)
    if ts.tzinfo:
        return ts.to_pydatetime().astimezone(timezone.utc)
    return ts.to_pydatetime().replace(tzinfo=timezone.utc)


def symbol_currencies(symbol: str) -> set[str]:
    parts = [p.strip().upper() for p in symbol.split("/")]
    out = {p for p in parts if p}
    if "BTC" in out or "ETH" in out:
        out.add("CRYPTO")
    return out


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
    if len(closes) < 20 or atr <= 0:
        return {"poc": current_price, "vp_score": 0.50, "hvn_conflict": 0.0, "poc_dist_atr": 99.0}

    low_min, high_max = float(np.min(lows)), float(np.max(highs))
    if high_max <= low_min:
        return {"poc": current_price, "vp_score": 0.50, "hvn_conflict": 0.0, "poc_dist_atr": 99.0}

    typical = (highs + lows + closes) / 3.0
    weights = np.where(volumes > 0, volumes, 1.0)
    hist, edges = np.histogram(typical, bins=bins, range=(low_min, high_max), weights=weights)
    if hist.sum() <= 0:
        return {"poc": current_price, "vp_score": 0.50, "hvn_conflict": 0.0, "poc_dist_atr": 99.0}

    poc_idx = int(np.argmax(hist))
    poc_price = float(0.5 * (edges[poc_idx] + edges[poc_idx + 1]))

    hvn_thresh = float(np.percentile(hist, 80))
    hvn_centers = [
        float(0.5 * (edges[i] + edges[i + 1]))
        for i, val in enumerate(hist)
        if val >= hvn_thresh and val > 0
    ]
    hvn_conflict = 1.0 if any(abs(current_price - c) <= atr * 0.25 for c in hvn_centers) else 0.0

    poc_dist_atr = abs(current_price - poc_price) / max(atr, 1e-12)
    near_poc = poc_dist_atr <= 0.85
    vp_score = float(
        np.clip(
            0.55
            + (0.25 if near_poc else min(poc_dist_atr, 2.0) * 0.08)
            - hvn_conflict * 0.22,
            0.15,
            1.0,
        )
    )
    return {
        "poc": poc_price,
        "vp_score": vp_score,
        "hvn_conflict": hvn_conflict,
        "poc_dist_atr": float(poc_dist_atr),
    }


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

    high_lag2, low_lag2 = out["High"].shift(2), out["Low"].shift(2)
    out["bull_fvg_low"], out["bull_fvg_high"] = high_lag2, out["Low"]
    out["has_bull_fvg"] = (out["Low"] > high_lag2) & ((out["Low"] - high_lag2) >= out["atr"] * 0.15)
    out["bear_fvg_high"], out["bear_fvg_low"] = low_lag2, out["High"]
    out["has_bear_fvg"] = (out["High"] < low_lag2) & ((low_lag2 - out["High"]) >= out["atr"] * 0.15)

    candle_range = (out["High"] - out["Low"]).replace(0, np.nan)
    body = (out["Close"] - out["Open"]).abs()
    out["body_ratio"] = body / candle_range
    out["lower_wick_ratio"] = (out[["Open", "Close"]].min(axis=1) - out["Low"]) / candle_range
    out["upper_wick_ratio"] = (out["High"] - out[["Open", "Close"]].max(axis=1)) / candle_range
    return out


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


def compute_4h_bias(df_1h: pd.DataFrame, at_dt: datetime) -> str:
    sub = df_1h[df_1h.index <= at_dt]
    if len(sub) < 40:
        return "NEUTRAL"
    ohlc = (
        sub[["Open", "High", "Low", "Close"]]
        .resample("4h", label="left", closed="left")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        .dropna()
    )
    if len(ohlc) < 25:
        return "NEUTRAL"
    ema20 = ohlc["Close"].ewm(span=20, adjust=False).mean()
    ema50 = ohlc["Close"].ewm(span=50, adjust=False).mean()
    c, e20, e50 = float(ohlc["Close"].iloc[-1]), float(ema20.iloc[-1]), float(ema50.iloc[-1])
    if c > e20 and e20 >= e50 * 0.999:
        return "BULLISH"
    if c < e20 and e20 <= e50 * 1.001:
        return "BEARISH"
    return "NEUTRAL"


def compute_premium_discount(df: pd.DataFrame, idx_pos: int, price: float) -> tuple[str, float]:
    win = df.iloc[max(idx_pos - 48, 0) : idx_pos + 1]
    hi, lo = float(win["High"].max()), float(win["Low"].min())
    if hi <= lo:
        return "EQUILIBRIUM", 0.50
    pos = float(np.clip((price - lo) / (hi - lo), 0.0, 1.0))
    if pos <= 0.48:
        return "DISCOUNT", pos
    if pos >= 0.52:
        return "PREMIUM", pos
    return "EQUILIBRIUM", pos


def classify_regime(df: pd.DataFrame, idx_pos: int) -> tuple[str, float, float]:
    row = df.iloc[idx_pos]
    vol_ratio = float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else 1.0
    atr_prev = float(df["atr"].iloc[max(idx_pos - 6, 0)])
    atr_now = float(row["atr"])
    atr_growth = (atr_now / max(atr_prev, 1e-12)) - 1.0

    if vol_ratio >= 1.35 or atr_growth >= 0.25:
        return "EXPANSION", 1.50, 3.20
    if vol_ratio <= 0.95 and atr_growth <= 0.05:
        return "COMPRESSION", 1.15, 2.40
    return "TREND", 1.30, 2.80


def fetch_high_impact_events() -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for url in NEWS_CALENDAR_URLS:
        try:
            resp = requests.get(url, timeout=8)
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            rows = resp.json()
            if not isinstance(rows, list):
                continue
            for r in rows:
                if str(r.get("impact", "")).strip().lower() != "high":
                    continue
                ccy = str(r.get("country", "")).strip().upper()
                dt_str = str(r.get("date", "")).strip()
                if not ccy or not dt_str:
                    continue
                try:
                    ev_dt = to_utc_datetime(dt_str)
                except Exception:
                    continue
                events.append({"currency": ccy, "title": str(r.get("title", "")).strip(), "time_utc": ev_dt})
        except Exception as exc:
            log(f"[NEWS_WARN] Calendar fetch skipped ({url}): {exc}")
    return events


def is_news_blackout(symbol: str, bar_dt: datetime, events: list[dict[str, Any]], window_minutes: int = 45) -> tuple[bool, str]:
    ccys = symbol_currencies(symbol)
    delta = timedelta(minutes=max(window_minutes, 5))
    for ev in events:
        if ev["currency"] in ccys and abs(bar_dt - ev["time_utc"]) <= delta:
            return True, f"{ev['currency']}:{ev['title']}"
    return False, ""


def classify_session(ts_utc: datetime, group: str = "FX", crypto_24_7: bool = True) -> tuple[str, float, bool]:
    if group == "CRYPTO" and crypto_24_7:
        return "CRYPTO_24_7", 0.85, True
    hour = ts_utc.hour
    if 12 <= hour < 16:
        return "LDN_NY_OVERLAP", 1.00, True
    if 7 <= hour < 12:
        return "LONDON", 0.90, True
    if 16 <= hour < 21:
        return "NEW_YORK", 0.85, True
    return "ASIAN_OFFPEAK", 0.50, False


def get_macro_alignment(context_dfs: dict[str, pd.DataFrame], symbol: str, direction: str) -> float:
    score = 0.55
    dxy_df = context_dfs.get("dxy")
    if dxy_df is not None and len(dxy_df) >= 12:
        dxy_ret = float(dxy_df["Close"].iloc[-1] / dxy_df["Close"].iloc[-5] - 1.0)
        if symbol.endswith("/USD"):
            score += 0.20 if ((direction == "LONG" and dxy_ret <= 0) or (direction == "SHORT" and dxy_ret >= 0)) else -0.10
        elif symbol.startswith("USD/"):
            score += 0.20 if ((direction == "LONG" and dxy_ret >= 0) or (direction == "SHORT" and dxy_ret <= 0)) else -0.10

    btc_df = context_dfs.get("btc")
    if btc_df is not None and len(btc_df) >= 12 and symbol in CRYPTO_SYMBOLS:
        btc_ret = float(btc_df["Close"].iloc[-1] / btc_df["Close"].iloc[-5] - 1.0)
        score += 0.20 if ((direction == "LONG" and btc_ret >= 0) or (direction == "SHORT" and btc_ret <= 0)) else -0.10

    return float(np.clip(score, 0.0, 1.0))


def detect_smc_window(
    df: pd.DataFrame,
    idx_pos: int,
    direction: str,
    atr: float,
    entry: float,
    window_bars: int = 4,
) -> dict[str, Any]:
    """Evaluate SMC structure across a 1-4 1H candle window ending at idx_pos."""
    win_len = int(np.clip(window_bars, 1, 4))
    start_pos = max(1, idx_pos - win_len + 1)
    win_df = df.iloc[start_pos : idx_pos + 1]

    row = df.iloc[idx_pos]
    prev1 = df.iloc[idx_pos - 1] if idx_pos >= 1 else row

    high_px, low_px = float(row["High"]), float(row["Low"])
    ema20, ema200 = float(row["ema20"]), float(row["ema200"])

    win_low = float(win_df["Low"].min())
    win_high = float(win_df["High"].max())
    max_lower_wick = float(pd.to_numeric(win_df["lower_wick_ratio"], errors="coerce").fillna(0.0).max())
    max_upper_wick = float(pd.to_numeric(win_df["upper_wick_ratio"], errors="coerce").fillna(0.0).max())
    body_ratio = float(row["body_ratio"]) if pd.notna(row["body_ratio"]) else 0.0

    swing_high = float(row["swing_high_16"]) if pd.notna(row["swing_high_16"]) else high_px
    swing_low = float(row["swing_low_16"]) if pd.notna(row["swing_low_16"]) else low_px
    prev_swing_high = float(row["prev_swing_high"]) if pd.notna(row["prev_swing_high"]) else swing_high
    prev_swing_low = float(row["prev_swing_low"]) if pd.notna(row["prev_swing_low"]) else swing_low

    bos = choch = liq_sweep = valid_ob = fvg_present = False
    ob_anchor_price = invalidation_price = None
    ob_zone = fvg_zone = sweep_point = None
    bos_level = choch_level = None
    pullback_valid = rejection_valid = False
    pullback_quality = rejection_quality = 0.0

    safe_atr = max(atr, 1e-12)
    not_overextended_close = (abs(entry - ema20) / safe_atr) <= 1.35
    no_post_spike_chop = not (
        float(prev1.get("upper_wick_ratio", 0.0) or 0.0) >= 0.48 and float(prev1["High"]) - entry > atr * 0.85
    ) and not (
        float(prev1.get("lower_wick_ratio", 0.0) or 0.0) >= 0.48 and entry - float(prev1["Low"]) > atr * 0.85
    )

    if direction == "LONG":
        bos = win_high > swing_high
        if bos:
            bos_level = swing_high
        choch = (float(prev1["Close"]) < float(prev1["ema200"]) or swing_high < prev_swing_high) and (win_high > swing_high or win_low <= swing_low)
        if choch:
            choch_level = prev_swing_high if swing_high < prev_swing_high else swing_high

        swept_low = win_low < min(swing_low, prev_swing_low)
        liq_sweep = swept_low and entry > swing_low and not_overextended_close and no_post_spike_chop
        if liq_sweep:
            sweep_idx = int(df.index.get_loc(win_df["Low"].idxmin()))
            sweep_point = {"idx": sweep_idx, "price": win_low, "level": swing_low}

        for k in range(idx_pos - 1, max(idx_pos - 8, 1) - 1, -1):
            k_row, next_row = df.iloc[k], df.iloc[k + 1]
            impulse_after = float(next_row["Close"]) > float(k_row["High"]) and (float(next_row["Close"]) - float(next_row["Open"])) >= atr * 0.55
            ob_low, ob_high = float(k_row["Low"]), float(k_row["High"])
            if float(k_row["Close"]) < float(k_row["Open"]) and impulse_after and entry >= ob_low - atr * 0.25 and win_low <= ob_high + atr * 0.45 and abs(entry - 0.5 * (ob_low + ob_high)) <= atr * 1.65:
                valid_ob = True
                ob_anchor_price = ob_low
                ob_zone = {"start_idx": k, "low": ob_low, "high": ob_high}
                break

        for k in range(max(idx_pos - 4, 2), idx_pos + 1):
            k_row = df.iloc[k]
            if bool(k_row.get("has_bull_fvg", False)):
                fvg_low, fvg_high = float(k_row["bull_fvg_low"]), float(k_row["bull_fvg_high"])
                if entry >= fvg_low - atr * 0.15 and win_low <= fvg_high + atr * 0.35:
                    fvg_present = True
                    fvg_zone = {"start_idx": max(k - 2, 0), "low": fvg_low, "high": fvg_high}
                    break

        not_late_spike = not ((high_px - entry) > atr * 0.80 or float(row.get("upper_wick_ratio", 0.0) or 0.0) >= 0.52)
        if win_low <= float(row["ema50"]) + atr * 0.45 and not_overextended_close and not_late_spike and no_post_spike_chop:
            pullback_valid = True
            pullback_quality = float(np.clip(0.60 + (0.20 if valid_ob or fvg_present else 0.05), 0.0, 1.0))

        strong_lower_wick = max_lower_wick >= 0.35 and not_overextended_close and not_late_spike and no_post_spike_chop
        if (strong_lower_wick or liq_sweep) and (valid_ob or fvg_present or win_low <= float(row["ema50"]) + atr * 0.45):
            rejection_valid = True
            rejection_quality = float(np.clip(0.55 + min(max_lower_wick * 0.60, 0.28) + (0.15 if liq_sweep else 0.0), 0.0, 1.0))

        invalidation_price = min(win_low, ob_anchor_price) if (ob_anchor_price is not None and abs(entry - ob_anchor_price) <= atr * 1.9) else win_low
    else:
        bos = win_low < swing_low
        if bos:
            bos_level = swing_low
        choch = (float(prev1["Close"]) > float(prev1["ema200"]) or swing_low > prev_swing_low) and (win_low < swing_low or win_high >= swing_high)
        if choch:
            choch_level = prev_swing_low if swing_low > prev_swing_low else swing_low

        swept_high = win_high > max(swing_high, prev_swing_high)
        liq_sweep = swept_high and entry < swing_high and not_overextended_close and no_post_spike_chop
        if liq_sweep:
            sweep_idx = int(df.index.get_loc(win_df["High"].idxmax()))
            sweep_point = {"idx": sweep_idx, "price": win_high, "level": swing_high}

        for k in range(idx_pos - 1, max(idx_pos - 8, 1) - 1, -1):
            k_row, next_row = df.iloc[k], df.iloc[k + 1]
            impulse_down = float(next_row["Close"]) < float(k_row["Low"]) and (float(k_row["Open"]) - float(next_row["Close"])) >= atr * 0.55
            ob_low, ob_high = float(k_row["Low"]), float(k_row["High"])
            if float(k_row["Close"]) > float(k_row["Open"]) and impulse_down and entry <= ob_high + atr * 0.25 and win_high >= ob_low - atr * 0.45 and abs(entry - 0.5 * (ob_low + ob_high)) <= atr * 1.65:
                valid_ob = True
                ob_anchor_price = ob_high
                ob_zone = {"start_idx": k, "low": ob_low, "high": ob_high}
                break

        for k in range(max(idx_pos - 4, 2), idx_pos + 1):
            k_row = df.iloc[k]
            if bool(k_row.get("has_bear_fvg", False)):
                fvg_low, fvg_high = float(k_row["bear_fvg_low"]), float(k_row["bear_fvg_high"])
                if entry <= fvg_high + atr * 0.15 and win_high >= fvg_low - atr * 0.35:
                    fvg_present = True
                    fvg_zone = {"start_idx": max(k - 2, 0), "low": fvg_low, "high": fvg_high}
                    break

        not_late_rebound = not ((entry - low_px) > atr * 0.80 or float(row.get("lower_wick_ratio", 0.0) or 0.0) >= 0.52)
        if win_high >= float(row["ema50"]) - atr * 0.45 and not_overextended_close and not_late_rebound and no_post_spike_chop:
            pullback_valid = True
            pullback_quality = float(np.clip(0.60 + (0.20 if valid_ob or fvg_present else 0.05), 0.0, 1.0))

        strong_upper_wick = max_upper_wick >= 0.35 and not_overextended_close and not_late_rebound and no_post_spike_chop
        if (strong_upper_wick or liq_sweep) and (valid_ob or fvg_present or win_high >= float(row["ema50"]) - atr * 0.45):
            rejection_valid = True
            rejection_quality = float(np.clip(0.55 + min(max_upper_wick * 0.60, 0.28) + (0.15 if liq_sweep else 0.0), 0.0, 1.0))

        invalidation_price = max(win_high, ob_anchor_price) if (ob_anchor_price is not None and abs(ob_anchor_price - entry) <= atr * 1.9) else win_high

    struct_shift_pts = 0.30 if (bos and choch) else (0.26 if (bos or choch) else 0.0)
    smc_score = float(np.clip(struct_shift_pts + (0.25 if liq_sweep else 0.0) + (0.25 if valid_ob else 0.0) + (0.20 if fvg_present else 0.0), 0.0, 1.0))

    if pullback_valid and rejection_valid:
        pattern_mode, pattern_score = "TREND_PULLBACK_REJECTION", max(pullback_quality, rejection_quality)
    elif rejection_valid:
        pattern_mode, pattern_score = "TREND_REJECTION", rejection_quality
    elif pullback_valid:
        pattern_mode, pattern_score = "TREND_PULLBACK", pullback_quality
    else:
        pattern_mode, pattern_score = "", 0.0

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
        "liq_sweep": liq_sweep,
        "valid_ob": valid_ob,
        "fvg_present": fvg_present,
        "smc_score": smc_score,
        "invalidation_price": invalidation_price,
        "body_ratio": body_ratio,
        "confirmations": confirmations,
        "window_bars": win_len,
        "chart_meta": {
            "idx_pos": idx_pos,
            "bos_level": bos_level,
            "choch_level": choch_level,
            "ob_zone": ob_zone,
            "fvg_zone": fvg_zone,
            "sweep_point": sweep_point,
        },
    }


def detect_support_rejection_retest(
    df: pd.DataFrame,
    idx_pos: int,
    atr: float,
    tol_atr: float = 0.45,
    window_bars: int = 4,
) -> dict[str, Any] | None:
    """Detect horizontal support/resistance retest ONLY when backed by a valid 1-4B liquidity sweep."""
    if idx_pos < 28:
        return None
    win_len = int(np.clip(window_bars, 1, 4))
    start_pos = max(1, idx_pos - win_len + 1)
    win_df = df.iloc[start_pos : idx_pos + 1]

    hist = df.iloc[max(0, start_pos - 36) : start_pos]
    if len(hist) < 16:
        return None

    row = df.iloc[idx_pos]
    prev = df.iloc[idx_pos - 1]
    close_px = float(row["Close"])
    open_px = float(row["Open"])
    win_low = float(win_df["Low"].min())
    win_high = float(win_df["High"].max())
    max_lower_wick = float(pd.to_numeric(win_df["lower_wick_ratio"], errors="coerce").fillna(0.0).max())
    max_upper_wick = float(pd.to_numeric(win_df["upper_wick_ratio"], errors="coerce").fillna(0.0).max())
    tol = max(atr * tol_atr, 1e-6)
    min_sweep = max(atr * 0.05, 1e-6)

    prior_lows = hist["Low"].to_numpy(float)
    sup_level = float(np.percentile(prior_lows, 15))
    touches_sup = int(np.sum(np.abs(prior_lows - sup_level) <= tol))
    swept_sup = (win_low < sup_level - min_sweep) and (win_low >= sup_level - atr * 1.35)
    if (
        touches_sup >= 2
        and swept_sup
        and close_px > sup_level
        and (close_px >= open_px or max_lower_wick >= 0.32)
    ):
        sweep_idx = int(df.index.get_loc(win_df["Low"].idxmin()))
        inv = min(win_low, float(prev["Low"])) - atr * 0.20
        return {
            "direction": "LONG",
            "pattern_mode": "SUPPORT_RETEST",
            "tier": "A_RETEST" if max_lower_wick >= 0.35 else "B_RETEST",
            "confirmations": ["SUPPORT_RETEST", "LIQ_SWEEP", f"TOUCHES_{touches_sup}"],
            "liq_sweep": True,
            "invalidation_price": inv,
            "pattern_score": float(np.clip(0.66 + min(max_lower_wick * 0.5, 0.20) + min(touches_sup * 0.04, 0.14), 0.0, 1.0)),
            "smc_score": 0.72,
            "window_bars": win_len,
            "chart_meta": {
                "idx_pos": idx_pos,
                "ob_zone": {"start_idx": max(0, sweep_idx - 2), "low": sup_level - tol * 0.4, "high": sup_level + tol * 0.4},
                "sweep_point": {"idx": sweep_idx, "price": win_low, "level": sup_level},
            },
        }

    prior_highs = hist["High"].to_numpy(float)
    res_level = float(np.percentile(prior_highs, 85))
    touches_res = int(np.sum(np.abs(prior_highs - res_level) <= tol))
    swept_res = (win_high > res_level + min_sweep) and (win_high <= res_level + atr * 1.35)
    if (
        touches_res >= 2
        and swept_res
        and close_px < res_level
        and (close_px <= open_px or max_upper_wick >= 0.32)
    ):
        sweep_idx = int(df.index.get_loc(win_df["High"].idxmax()))
        inv = max(win_high, float(prev["High"])) + atr * 0.20
        return {
            "direction": "SHORT",
            "pattern_mode": "REJECTION_RETEST",
            "tier": "A_RETEST" if max_upper_wick >= 0.35 else "B_RETEST",
            "confirmations": ["REJECTION_RETEST", "LIQ_SWEEP", f"TOUCHES_{touches_res}"],
            "liq_sweep": True,
            "invalidation_price": inv,
            "pattern_score": float(np.clip(0.66 + min(max_upper_wick * 0.5, 0.20) + min(touches_res * 0.04, 0.14), 0.0, 1.0)),
            "smc_score": 0.72,
            "window_bars": win_len,
            "chart_meta": {
                "idx_pos": idx_pos,
                "ob_zone": {"start_idx": max(0, sweep_idx - 2), "low": res_level - tol * 0.4, "high": res_level + tol * 0.4},
                "sweep_point": {"idx": sweep_idx, "price": win_high, "level": res_level},
            },
        }
    return None


def evaluate_confluence_tier(
    direction: str,
    pd_pos: float,
    max_discount_pos: float,
    setup: dict[str, Any],
    poc_dist_atr: float,
    poc_tolerance_atr: float,
    strict_confluence: bool,
) -> tuple[bool, str, int]:
    zone_ok = (pd_pos <= max_discount_pos + 0.05) if direction == "LONG" else (pd_pos >= (1.0 - max_discount_pos - 0.05))
    sweep_ok = bool(setup.get("liq_sweep"))
    zone_bounce_ok = bool(setup.get("valid_ob") or setup.get("fvg_present"))
    poc_ok = poc_dist_atr <= max(poc_tolerance_atr, 1.15)

    pts = sum(1 for flag in [zone_ok, sweep_ok, zone_bounce_ok, poc_ok] if flag)
    if strict_confluence:
        passed = (pts >= 3) and (zone_bounce_ok or sweep_ok)
    else:
        passed = (pts >= 2) and (setup.get("pullback_valid") or setup.get("rejection_valid"))

    tier = "A+" if pts == 4 else ("A" if pts == 3 else "B")
    return passed, tier, pts


def resolve_entry_price(direction: str, close_price: float, atr: float, setup: dict[str, Any], entry_mode: str) -> tuple[float, str]:
    if entry_mode != "retest":
        return close_price, "market"
    meta = setup.get("chart_meta", {})
    zone = meta.get("ob_zone") or meta.get("fvg_zone")
    if not zone:
        return close_price, "market"
    mid = 0.5 * (float(zone["low"]) + float(zone["high"]))
    if abs(close_price - mid) <= atr * 0.90:
        if direction == "LONG" and mid <= close_price * 1.003:
            return mid, "retest"
        if direction == "SHORT" and mid >= close_price * 0.997:
            return mid, "retest"
    return close_price, "market"


def build_rr_targets(direction: str, entry: float, invalidation_price: float | None, atr: float, regime_sl_atr: float, target_rr: float) -> tuple[float, float, float, float]:
    if invalidation_price is not None:
        raw_sl = (abs(entry - invalidation_price) + atr * 0.25) if direction == "LONG" else (abs(invalidation_price - entry) + atr * 0.25)
        sl_dist = float(np.clip(raw_sl, atr * 0.75, atr * (regime_sl_atr * 1.25)))
    else:
        sl_dist = atr * regime_sl_atr
    tp_dist = sl_dist * max(target_rr, 1.5)
    stop_loss = (entry - sl_dist) if direction == "LONG" else (entry + sl_dist)
    take_profit = (entry + tp_dist) if direction == "LONG" else (entry - tp_dist)
    return stop_loss, take_profit, sl_dist, tp_dist


def _draw_trendline(ax: plt.Axes, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, is_long: bool) -> None:
    n_bars = len(closes)
    if n_bars < 8:
        return
    series = lows if is_long else highs
    pivots = [
        (i, float(series[i]))
        for i in range(2, n_bars - 2)
        if series[i] == (np.min(series[i - 2 : i + 3]) if is_long else np.max(series[i - 2 : i + 3]))
    ]
    if len(pivots) >= 2 and pivots[-1][0] > pivots[0][0]:
        (x1, y1), (x2, y2) = pivots[0], pivots[-1]
        slope = (y2 - y1) / (x2 - x1)
        ax.plot([x1, n_bars - 0.5], [y1, y2 + slope * (n_bars - 0.5 - x2)], color="#38bdf8" if is_long else "#fb7185", linestyle="--", linewidth=1.5, alpha=0.92, zorder=4)


def render_signal_chart(df: pd.DataFrame, cand: dict[str, Any], out_dir: str = "charts") -> str | None:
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

        opens, highs, lows, closes = sub["Open"].to_numpy(float), sub["High"].to_numpy(float), sub["Low"].to_numpy(float), sub["Close"].to_numpy(float)
        for i in range(n_bars):
            color = "#22c55e" if closes[i] >= opens[i] else "#ef4444"
            ax.plot([i, i], [lows[i], highs[i]], color=color, linewidth=1.1, zorder=3)
            ax.add_patch(Rectangle((i - 0.32, min(opens[i], closes[i])), 0.64, max(abs(closes[i] - opens[i]), (highs[i] - lows[i]) * 0.03 + 1e-9), facecolor=color, edgecolor=color, zorder=4))

        if "ema20" in sub.columns:
            ax.plot(x, sub["ema20"].to_numpy(float), color="#38bdf8", linewidth=1.0, alpha=0.65)
        if "ema50" in sub.columns:
            ax.plot(x, sub["ema50"].to_numpy(float), color="#f59e0b", linewidth=1.0, alpha=0.65)
        _draw_trendline(ax, highs, lows, closes, is_long=is_long)

        if meta.get("ob_zone"):
            oz = meta["ob_zone"]
            ox0 = max(0, int(oz["start_idx"]) - start_idx)
            ax.add_patch(Rectangle((ox0, float(oz["low"])), max(1, n_bars - 1 - ox0 + 0.6), max(float(oz["high"]) - float(oz["low"]), 1e-9), facecolor="#a855f7", edgecolor="#c084fc", alpha=0.22, linestyle="--", linewidth=1.0, zorder=2))

        if meta.get("sweep_point"):
            sp = meta["sweep_point"]
            sx = int(sp["idx"]) - start_idx
            if 0 <= sx < n_bars:
                ax.scatter([sx], [float(sp["price"])], color="#facc15", edgecolor="#0f172a", linewidth=0.9, s=80, marker="o", zorder=6)

        poc = float(cand["poc"])
        entry, sl, tp = float(cand["entry"]), float(cand["stop_loss"]), float(cand["take_profit"])
        ax.axhline(poc, color="#fb923c", linestyle=":", linewidth=1.35, alpha=0.95, zorder=3)
        ax.axhline(entry, color="#e2e8f0", linestyle="-", linewidth=1.3, zorder=5)
        ax.axhline(sl, color="#f43f5e", linestyle="--", linewidth=1.3, zorder=5)
        ax.axhline(tp, color="#10b981", linestyle="--", linewidth=1.3, zorder=5)
        ax.scatter([sig_rel_x], [entry], color="#22c55e" if is_long else "#ef4444", edgecolor="#ffffff", linewidth=0.8, s=95, marker="^" if is_long else "v", zorder=7)

        right_x = n_bars - 0.3
        ax.text(right_x, entry, f" ENTRY {entry:.5g}", color="#f8fafc", fontsize=8.5, fontweight="bold", va="center", clip_on=True)
        ax.text(right_x, sl, f" SL {sl:.5g}", color="#fda4af", fontsize=8.5, fontweight="bold", va="center", clip_on=True)
        ax.text(right_x, tp, f" TP {tp:.5g}", color="#6ee7b7", fontsize=8.5, fontweight="bold", va="center", clip_on=True)
        ax.text(right_x, poc, f" POC {poc:.5g}", color="#fdba74", fontsize=8.0, fontweight="bold", va="center", clip_on=True)

        tick_step = max(1, n_bars // 8)
        tick_pos = list(range(0, n_bars, tick_step))
        ax.set_xticks(tick_pos)
        ax.set_xticklabels([to_utc_datetime(sub.index[i]).strftime("%m-%d %H:%M") for i in tick_pos], color="#94a3b8", fontsize=8)
        ax.set_xlim(-1.4, n_bars + 6.5)
        all_lvls = [lows.min(), highs.max(), entry, sl, tp, poc]
        pad = max((max(all_lvls) - min(all_lvls)) * 0.09, 1e-6)
        ax.set_ylim(min(all_lvls) - pad, max(all_lvls) + pad)
        cap_badge = f" | {cand['cap_note']}" if cand.get("cap_note") and cand["cap_note"] != "WITHIN_LIMITS" else ""
        ax.set_title(
            f"{cand['symbol']} {cand['direction']} | {cand['pattern_mode']} ({cand['tier']}) | 4H:{cand['mtf_4h_bias']} | {cand['pd_zone']} | "
            f"Win {cand['win_prob_pct']:.1f}% | NetR {cand['est_net_r']:+.2f}R | Score {cand['conviction_score']}{cap_badge}",
            color="#f8fafc", fontsize=8.8, fontweight="bold", pad=10,
        )
        out_path = Path(out_dir) / f"{cand['symbol'].replace('/', '_')}_{cand['signal_id']}.png"
        plt.tight_layout()
        fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        return str(out_path)
    except Exception as exc:
        log(f"[CHART_WARN] {cand.get('symbol')}: {exc}")
        return None


def _passes_pre_alert_sanity(cand: dict[str, Any], atr: float) -> bool:
    entry, sl, tp = float(cand["entry"]), float(cand["stop_loss"]), float(cand["take_profit"])
    min_gap = max(atr * 0.12, 1e-6)
    return (sl < entry - min_gap and tp > entry + min_gap) if cand["direction"] == "LONG" else (sl > entry + min_gap and tp < entry - min_gap)


def _safe_float(val: Any, default: float = np.nan) -> float:
    num = pd.to_numeric(val, errors="coerce")
    if pd.isna(num) or not np.isfinite(float(num)):
        return default
    return float(num)


def load_ledger(ledger_path: str) -> pd.DataFrame:
    path = Path(ledger_path)
    if not path.exists():
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    df = pd.read_csv(path, na_values=NA_VALUES, keep_default_na=True)
    for col in LEDGER_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    for num_col in NUMERIC_LEDGER_COLUMNS:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
    return df[LEDGER_COLUMNS].copy()


def save_ledger(ledger_path: str, df: pd.DataFrame) -> None:
    Path(ledger_path).parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for col in LEDGER_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    for num_col in NUMERIC_LEDGER_COLUMNS:
        out[num_col] = pd.to_numeric(out[num_col], errors="coerce")
    out[LEDGER_COLUMNS].to_csv(ledger_path, index=False, na_rep="")


def resolve_open_alerts(ledger_df: pd.DataFrame, symbol_dfs: dict[str, pd.DataFrame], now_utc: datetime, max_hold_bars: int = 24) -> tuple[pd.DataFrame, int]:
    if ledger_df.empty:
        return ledger_df, 0
    df = ledger_df.copy()
    resolved_count = 0
    for idx, row in df.iterrows():
        if str(row.get("outcome", "PENDING")).strip().upper() != "PENDING":
            continue
        sym_df = symbol_dfs.get(str(row.get("symbol", "")).strip())
        if sym_df is None or sym_df.empty:
            continue
        created_dt = to_utc_datetime(row.get("bar_timestamp") or row.get("created_at"))
        fill_val = _safe_float(row.get("fill_price"))
        entry = fill_val if np.isfinite(fill_val) and fill_val > 0 else _safe_float(row.get("entry"))
        sl, tp = _safe_float(row.get("stop_loss")), _safe_float(row.get("take_profit"))
        if not (np.isfinite(entry) and np.isfinite(sl) and np.isfinite(tp)):
            continue
        direction = str(row["direction"]).strip().upper()
        sl_dist = max(abs(entry - sl), 1e-12)
        sub_bars = sym_df[sym_df.index > created_dt]
        if sub_bars.empty:
            continue
        bars_seen = 0
        for _, bar in sub_bars.iterrows():
            bars_seen += 1
            hi, lo, cl = float(bar["High"]), float(bar["Low"]), float(bar["Close"])
            sl_hit = (lo <= sl) if direction == "LONG" else (hi >= sl)
            tp_hit = (hi >= tp) if direction == "LONG" else (lo <= tp)
            if sl_hit and tp_hit:
                df.loc[idx, ["outcome", "realized_r", "exit_reason", "bars_held", "resolved_at"]] = ["LOSS", -1.0, "SL_TP_TIE_CONSERVATIVE", bars_seen, now_utc.isoformat()]
                resolved_count += 1
                break
            if sl_hit:
                df.loc[idx, ["outcome", "realized_r", "exit_reason", "bars_held", "resolved_at"]] = ["LOSS", -1.0, "SL_HIT", bars_seen, now_utc.isoformat()]
                resolved_count += 1
                break
            if tp_hit:
                rr = round((tp - entry) / sl_dist if direction == "LONG" else (entry - tp) / sl_dist, 3)
                df.loc[idx, ["outcome", "realized_r", "exit_reason", "bars_held", "resolved_at"]] = ["WIN", rr, "TP_HIT", bars_seen, now_utc.isoformat()]
                resolved_count += 1
                break
            if bars_seen >= max_hold_bars:
                rr = round((cl - entry) / sl_dist if direction == "LONG" else (entry - cl) / sl_dist, 3)
                df.loc[idx, ["outcome", "realized_r", "exit_reason", "bars_held", "resolved_at"]] = ["EXPIRED", rr, f"TIMEOUT_{max_hold_bars}B", bars_seen, now_utc.isoformat()]
                resolved_count += 1
                break
    return df, resolved_count


def _grade_from_rating(rating: float) -> str:
    return "A+" if rating >= 85 else ("A" if rating >= 75 else ("B" if rating >= 65 else ("C" if rating >= 55 else "D")))


def _bucket_stats(sub: pd.DataFrame) -> dict[str, Any]:
    closed = sub[sub["outcome"].isin(["WIN", "LOSS", "MANUAL_WIN", "MANUAL_LOSS", "EXPIRED"])].copy()
    wins = int(closed["outcome"].isin(["WIN", "MANUAL_WIN"]).sum())
    losses = int(closed["outcome"].isin(["LOSS", "MANUAL_LOSS"]).sum())
    expired = int((closed["outcome"] == "EXPIRED").sum())
    pending = int((sub["outcome"] == "PENDING").sum())
    decisive = wins + losses

    r_vals = pd.to_numeric(closed["realized_r"], errors="coerce").dropna()
    gross_win = float(r_vals[r_vals > 0].sum()) if not r_vals.empty else 0.0
    gross_loss = float(abs(r_vals[r_vals < 0].sum())) if not r_vals.empty else 0.0
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (round(gross_win, 2) if gross_win > 0 else 1.0)
    avg_r = float(r_vals.mean()) if not r_vals.empty else 0.0
    win_rate = (wins / decisive) if decisive > 0 else 0.50

    prior_n = 12.0
    smoothed_wr = (wins + prior_n * 0.50) / (decisive + prior_n)
    smoothed_avg_r = (float(r_vals.sum()) + prior_n * 0.0) / (len(r_vals) + prior_n)

    dec_rows = sub[sub["outcome"].isin(["WIN", "LOSS", "MANUAL_WIN", "MANUAL_LOSS"])]
    brier = 0.25
    if not dec_rows.empty and "raw_win_prob_pct" in dec_rows.columns:
        p = pd.to_numeric(dec_rows["raw_win_prob_pct"], errors="coerce").fillna(55.0) / 100.0
        y = dec_rows["outcome"].isin(["WIN", "MANUAL_WIN"]).astype(float)
        brier = round(float(np.mean((p - y) ** 2)), 4)

    rating = float(np.clip(smoothed_wr * 60.0 + np.clip((smoothed_avg_r + 0.5) / 1.5, 0.0, 1.0) * 25.0 + np.clip(pf / 2.5, 0.0, 1.0) * 15.0, 0.0, 100.0))
    return {
        "total_alerts": int(len(sub)),
        "pending": pending,
        "wins": wins,
        "losses": losses,
        "expired": expired,
        "decisive": decisive,
        "win_rate_pct": round(win_rate * 100.0, 1),
        "avg_realized_r": round(avg_r, 3),
        "profit_factor": pf,
        "brier_score": brier,
        "smoothed_win_rate": round(smoothed_wr, 4),
        "smoothed_avg_r": round(smoothed_avg_r, 4),
        "rating_score": round(rating, 1),
        "grade": _grade_from_rating(rating),
    }


def compute_self_rating(ledger_df: pd.DataFrame) -> dict[str, Any]:
    overall = _bucket_stats(ledger_df if not ledger_df.empty else pd.DataFrame(columns=LEDGER_COLUMNS))
    by_session, by_symbol, by_setup = {}, {}, {}
    if not ledger_df.empty:
        for k, g in ledger_df.groupby("session", dropna=True):
            by_session[str(k)] = _bucket_stats(g)
        for k, g in ledger_df.groupby("symbol", dropna=True):
            by_symbol[str(k)] = _bucket_stats(g)
        for k, g in ledger_df.groupby("pattern_mode", dropna=True):
            by_setup[str(k)] = _bucket_stats(g)

    recent_streak, streak_delta, drift_flag = "NEUTRAL", 0.0, "OK"
    if not ledger_df.empty:
        dec = ledger_df[ledger_df["outcome"].isin(["WIN", "LOSS", "MANUAL_WIN", "MANUAL_LOSS"])]
        if len(dec) >= 3:
            last3 = ["WIN" if x in {"WIN", "MANUAL_WIN"} else "LOSS" for x in dec["outcome"].tail(3)]
            if all(o == "LOSS" for o in last3):
                recent_streak, streak_delta = "COLD_3L", -2.0
            elif all(o == "WIN" for o in last3):
                recent_streak, streak_delta = "HOT_3W", 2.0
        if len(dec) >= 12:
            last12_wr = sum(1 for x in dec["outcome"].tail(12) if x in {"WIN", "MANUAL_WIN"}) / 12.0
            if last12_wr < 0.35:
                drift_flag = "NEGATIVE_DRIFT"
                streak_delta -= 1.5

    return {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "overall": overall,
        "recent_streak": recent_streak,
        "drift_flag": drift_flag,
        "streak_delta_win_pct": round(streak_delta, 2),
        "by_session": by_session,
        "by_symbol": by_symbol,
        "by_setup": by_setup,
    }


def apply_feedback_calibration(cand: dict[str, Any], rating_report: dict[str, Any], base_min_conviction: float) -> tuple[dict[str, Any], float]:
    out = dict(cand)
    deltas_win, deltas_conv = [], []
    floor_adj = 0.0
    for stats, weight in [
        (rating_report["by_session"].get(str(cand["session"])), 0.50),
        (rating_report["by_symbol"].get(str(cand["symbol"])), 0.30),
        (rating_report["by_setup"].get(str(cand["pattern_mode"])), 0.20),
    ]:
        if not stats or stats["decisive"] < 4:
            continue
        deltas_win.append(float((stats["smoothed_win_rate"] - 0.50) * 14.0 * weight + np.clip(stats["smoothed_avg_r"], -0.6, 1.2) * 5.0 * weight))
        deltas_conv.append(float((stats["rating_score"] - 55.0) * 0.18 * weight))
        if stats["decisive"] >= 8 and stats["rating_score"] < 45.0:
            floor_adj += 2.5 * weight
        elif stats["decisive"] >= 6 and stats["rating_score"] >= 75.0:
            floor_adj -= 2.0 * weight

    streak_adj = float(rating_report.get("streak_delta_win_pct", 0.0))
    win_adj = float(np.clip(sum(deltas_win) + streak_adj, -4.5, 6.0))
    conv_adj = float(np.clip(sum(deltas_conv) + streak_adj * 1.2, -5.0, 8.0))
    out["raw_win_prob_pct"] = out["win_prob_pct"]
    out["win_prob_pct"] = round(float(np.clip(float(out["win_prob_pct"]) + win_adj, 45.0, 88.0)), 1)
    out["conviction_score"] = round(float(np.clip(float(out["conviction_score"]) + conv_adj, 0.0, 99.9)), 1)
    overall = rating_report.get("overall", {})
    out["rating_score"] = overall.get("rating_score", 50.0)
    out["rating_grade"] = overall.get("grade", "C")
    out["feedback_win_adj"] = round(win_adj, 2)
    return out, float(np.clip(base_min_conviction + floor_adj, 50.0, 76.0))


def check_currency_exposure(cand: dict[str, Any], ledger_df: pd.DataFrame, selected: list[dict[str, Any]], max_exposure: int) -> bool:
    ccys = symbol_currencies(str(cand["symbol"]))
    counts = {c: 0 for c in ccys}
    if not ledger_df.empty:
        pending = ledger_df[ledger_df["outcome"] == "PENDING"]
        for _, r in pending.iterrows():
            for c in symbol_currencies(str(r.get("symbol", ""))):
                if c in counts:
                    counts[c] += 1
    for s in selected:
        for c in symbol_currencies(str(s.get("symbol", ""))):
            if c in counts:
                counts[c] += 1
    return all(v < max_exposure for v in counts.values())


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
    news_events: list[dict[str, Any]],
    news_window_min: int,
    strict_confluence: bool = True,
    max_discount_pos: float = 0.50,
    poc_tolerance_atr: float = 0.85,
    entry_mode: str = "retest",
    target_rr: float = 2.5,
    sweep_window_bars: int = 4,
    alert_retests: bool = True,
    crypto_24_7: bool = True,
    min_vol_ratio: float = 0.72,
    hold_hours: int = 16,
) -> dict[str, Any] | None:
    if idx_pos < 28:
        return None
    row = df.iloc[idx_pos]
    close_px = float(row["Close"])
    ema20, ema50, ema200 = float(row["ema20"]), float(row["ema50"]), float(row["ema200"])
    ema50_slope = float(row["ema50_slope"]) if pd.notna(row["ema50_slope"]) else 0.0
    mom4 = float(row["mom_4"]) if pd.notna(row["mom_4"]) else 0.0
    atr = float(row["atr"])
    vol_ratio = float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else 0.0
    part_ratio = float(row["participation_ratio"]) if pd.notna(row["participation_ratio"]) else 1.0
    if np.isnan(atr) or atr <= 0 or np.isnan(ema200) or vol_ratio < min_vol_ratio:
        return None

    dt_utc = to_utc_datetime(df.index[idx_pos])
    blocked, _ = is_news_blackout(symbol, dt_utc, news_events, news_window_min)
    if blocked:
        return None

    session_name, session_score, is_active_session = classify_session(dt_utc, group=group, crypto_24_7=crypto_24_7)
    if active_sessions_only and not is_active_session:
        return None

    bias_4h = compute_4h_bias(df, dt_utc)
    pd_zone, pd_pos = compute_premium_discount(df, idx_pos, close_px)
    regime, regime_sl_atr, _ = classify_regime(df, idx_pos)

    win_slice = df.iloc[max(idx_pos - 72, 0) : idx_pos + 1]
    vp = compute_volume_profile_metrics(
        win_slice["Close"].to_numpy(float),
        win_slice["High"].to_numpy(float),
        win_slice["Low"].to_numpy(float),
        pd.to_numeric(win_slice.get("Volume", 0.0), errors="coerce").fillna(0.0).to_numpy(float),
        close_px,
        atr,
    )

    bull_trend = close_px > ema200 and ema20 >= ema50 * 0.996 and ema50 >= ema200 * 0.995 and ema50_slope >= -atr * 0.03 and mom4 > -0.004
    bear_trend = close_px < ema200 and ema20 <= ema50 * 1.004 and ema50 <= ema200 * 1.005 and ema50_slope <= atr * 0.03 and mom4 < 0.004

    bull_setup = detect_smc_window(df, idx_pos, "LONG", atr, close_px, window_bars=sweep_window_bars) if bull_trend else None
    bear_setup = detect_smc_window(df, idx_pos, "SHORT", atr, close_px, window_bars=sweep_window_bars) if bear_trend else None

    direction = setup_data = None
    tier = "B"
    if bull_setup:
        ok, t_lbl, _ = evaluate_confluence_tier("LONG", pd_pos, max_discount_pos, bull_setup, vp["poc_dist_atr"], poc_tolerance_atr, strict_confluence)
        if ok:
            direction, setup_data, tier = "LONG", bull_setup, t_lbl
    if direction is None and bear_setup:
        ok, t_lbl, _ = evaluate_confluence_tier("SHORT", pd_pos, max_discount_pos, bear_setup, vp["poc_dist_atr"], poc_tolerance_atr, strict_confluence)
        if ok:
            direction, setup_data, tier = "SHORT", bear_setup, t_lbl

    if direction is None and alert_retests:
        retest = detect_support_rejection_retest(df, idx_pos, atr, window_bars=sweep_window_bars)
        if retest:
            direction = retest["direction"]
            tier = retest["tier"]
            setup_data = retest

    if direction is None or setup_data is None:
        return None

    entry, used_entry_mode = resolve_entry_price(direction, close_px, atr, setup_data, entry_mode)
    stop_loss, take_profit, sl_dist, tp_dist = build_rr_targets(
        direction=direction,
        entry=entry,
        invalidation_price=setup_data["invalidation_price"],
        atr=atr,
        regime_sl_atr=regime_sl_atr,
        target_rr=target_rr,
    )

    est_net_r = compute_net_r_estimate(entry, sl_dist, tp_dist, spread_bps, slippage_bps, carry_drag_pct, float(hold_hours))
    mtf_bonus = 0.08 if ((direction == "LONG" and bias_4h == "BULLISH") or (direction == "SHORT" and bias_4h == "BEARISH")) else (-0.04 if bias_4h != "NEUTRAL" else 0.0)
    pd_bonus = 0.08 if ((direction == "LONG" and pd_zone == "DISCOUNT") or (direction == "SHORT" and pd_zone == "PREMIUM")) else 0.0
    poc_bonus = 0.08 if vp["poc_dist_atr"] <= poc_tolerance_atr else 0.0
    tier_bonus = 0.08 if tier == "A+" else (0.04 if tier in {"A", "A_RETEST"} else 0.0)

    trend_mom = float(np.clip((abs(close_px - ema200) / max(atr * 2.5, 1e-12)) * 0.65 + min(abs(mom4) * 90.0, 0.35), 0.0, 1.0))
    vol_part = float(np.clip(((vol_ratio - 0.65) / 1.15) * 0.65 + (np.clip(part_ratio, 0.5, 2.0) / 2.0) * 0.35, 0.0, 1.0))
    macro_score = get_macro_alignment(context_dfs, symbol, direction)

    raw_conv = (
        setup_data["pattern_score"] * 0.22
        + setup_data["smc_score"] * 0.28
        + vp["vp_score"] * 0.16
        + vol_part * 0.10
        + session_score * 0.08
        + trend_mom * 0.05
        + macro_score * 0.03
        + max(0.0, mtf_bonus + pd_bonus + poc_bonus + tier_bonus) * 0.45
    ) * 100.0
    conviction_score = round(float(np.clip(raw_conv, 0.0, 99.9)), 1)

    win_prob_pct = round(
        float(np.clip(
            51.0 + (conviction_score - 55.0) * 0.30
            + (setup_data["smc_score"] - 0.50) * 14.0
            + (setup_data["pattern_score"] - 0.50) * 12.0
            + (mtf_bonus + pd_bonus + poc_bonus + tier_bonus) * 26.0
            + max(est_net_r - 1.5, 0.0) * 2.0
            - vp["hvn_conflict"] * 2.0,
            49.0, 86.0,
        )),
        1,
    )

    bar_ts = dt_utc.strftime("%Y-%m-%d %H:%M UTC")
    zone_bucket = round(entry / max(atr * 0.5, 1e-9), 1)
    sid = hashlib.sha256(f"{symbol}|{direction}|{setup_data['pattern_mode']}|{used_entry_mode}|{zone_bucket}".encode()).hexdigest()[:10]
    conf_list = list(setup_data["confirmations"]) + (["POC_BOUNCE"] if vp["poc_dist_atr"] <= poc_tolerance_atr else [])

    cand = {
        "signal_id": sid,
        "created_at": now_utc.isoformat(),
        "utc_date": dt_utc.strftime("%Y-%m-%d"),
        "bar_timestamp": bar_ts,
        "bar_age_hours": round(max((now_utc - dt_utc).total_seconds() / 3600.0, 0.0), 1),
        "session": session_name,
        "active_session": is_active_session,
        "setup": f"{setup_data['pattern_mode']}:{setup_data.get('window_bars', 2)}B:{'+'.join(conf_list)}",
        "tier": tier,
        "window_bars": setup_data.get("window_bars", 2),
        "entry_mode": used_entry_mode,
        "pattern_mode": setup_data["pattern_mode"],
        "confirmations": ",".join(conf_list),
        "regime": regime,
        "mtf_4h_bias": bias_4h,
        "pd_zone": f"{pd_zone}({pd_pos:.2f})",
        "poc_dist_atr": round(vp["poc_dist_atr"], 2),
        "trade_plan": f"TARGET_{target_rr:.1f}R_BE_at_1R_PARTIAL_at_2R",
        "poc": round(float(vp["poc"]), 6),
        "group": group,
        "symbol": symbol,
        "direction": direction,
        "entry": round(entry, 6),
        "fill_price": np.nan,
        "stop_loss": round(stop_loss, 6),
        "take_profit": round(take_profit, 6),
        "est_net_r": round(est_net_r, 3),
        "raw_win_prob_pct": win_prob_pct,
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
    news_events: list[dict[str, Any]],
    news_window_min: int,
    strict_confluence: bool,
    max_discount_pos: float,
    poc_tolerance_atr: float,
    entry_mode: str,
    target_rr: float,
    sweep_window_bars: int,
    alert_retests: bool,
    crypto_24_7: bool,
) -> dict[str, Any] | None:
    best = None
    tier_rank = {"A+": 4, "A": 3, "A_RETEST": 3, "B": 2, "B_RETEST": 2}
    for pos in range(max(len(df) - max(lookback_bars, 1), 0), len(df)):
        cand = evaluate_bar(
            pos, symbol, group, df, context_dfs, spread_bps, slippage_bps, carry_drag_pct,
            active_sessions_only, now_utc, news_events, news_window_min,
            strict_confluence=strict_confluence,
            max_discount_pos=max_discount_pos,
            poc_tolerance_atr=poc_tolerance_atr,
            entry_mode=entry_mode,
            target_rr=target_rr,
            sweep_window_bars=sweep_window_bars,
            alert_retests=alert_retests,
            crypto_24_7=crypto_24_7,
        )
        if cand is None:
            continue
        key = (tier_rank.get(cand["tier"], 0), cand["est_net_r"], cand["conviction_score"])
        best_key = (tier_rank.get(best["tier"], 0), best["est_net_r"], best["conviction_score"]) if best else None
        if best is None or key > best_key:
            best = cand
    return best


def load_prior_alerts(signals_file: str) -> dict[str, dict[str, float]]:
    path = Path(signals_file)
    if not path.exists():
        return {}
    df = pd.read_csv(path, na_values=NA_VALUES, keep_default_na=True)
    if df.empty or "signal_id" not in df.columns:
        return {}
    out: dict[str, dict[str, float]] = {}
    for _, r in df.iterrows():
        sid = str(r.get("signal_id", "")).strip()
        if not sid or sid.lower() in {"nan", "none", "na"}:
            continue
        out[sid] = {
            "win_prob_pct": _safe_float(r.get("win_prob_pct"), 0.0),
            "conviction_score": _safe_float(r.get("conviction_score"), 0.0),
        }
    return out


def should_alert_candidate(cand: dict[str, Any], prior_alerts: dict[str, dict[str, float]]) -> bool:
    sid = str(cand["signal_id"])
    if sid not in prior_alerts:
        return True
    prev = prior_alerts[sid]
    return (float(cand["win_prob_pct"]) - prev.get("win_prob_pct", 0.0) >= 2.0) or (float(cand["conviction_score"]) - prev.get("conviction_score", 0.0) >= 3.5)


def strip_internal_fields(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in c.items() if not k.startswith("_")} for c in candidates]


def append_signals_csv(path_str: str, candidates: list[dict[str, Any]]) -> None:
    clean = strip_internal_fields(candidates)
    if not clean:
        return
    path = Path(path_str)
    df_new = pd.DataFrame(clean)
    if path.exists():
        df_old = pd.read_csv(path, na_values=NA_VALUES, keep_default_na=True)
        df_new = pd.concat([df_old, df_new], ignore_index=True)
    df_new.to_csv(path, index=False, na_rep="")


def append_to_ledger(ledger_df: pd.DataFrame, candidates: list[dict[str, Any]]) -> pd.DataFrame:
    if not candidates:
        return ledger_df
    existing = set(ledger_df["signal_id"].astype(str)) if not ledger_df.empty else set()
    rows = []
    for c in candidates:
        sid = str(c["signal_id"])
        if sid in existing:
            continue
        rows.append(
            {col: c.get(col, np.nan) for col in LEDGER_COLUMNS if col not in {"outcome", "realized_r", "exit_reason", "bars_held", "resolved_at"}}
            | {"outcome": "PENDING", "realized_r": np.nan, "exit_reason": "", "bars_held": 0, "resolved_at": ""}
        )
    return pd.concat([ledger_df, pd.DataFrame(rows)], ignore_index=True) if rows else ledger_df


def write_approval_queue(path_str: str, candidates: list[dict[str, Any]], current_session: str, session_active: bool, max_per_session: int, rating_report: dict[str, Any], enforce_caps: bool, strict_confluence: bool, target_rr: float, entry_mode: str, sweep_window_bars: int, alert_retests: bool) -> None:
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "policy": "WINDOW_1_4B_SMC_PLUS_SWEEP_RETEST_ALERTS",
        "strict_confluence": strict_confluence,
        "alert_retests": alert_retests,
        "enforce_caps": enforce_caps,
        "sweep_window_bars": sweep_window_bars,
        "entry_mode": entry_mode,
        "target_rr": target_rr,
        "current_utc_session": current_session,
        "active_session_window": session_active,
        "max_per_session": max_per_session,
        "scanner_rating": rating_report["overall"],
        "recent_streak": rating_report["recent_streak"],
        "drift_flag": rating_report["drift_flag"],
        "candidates": strip_internal_fields(candidates),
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
        cap_tag = f" | WARN:{c['cap_note']}" if c.get("cap_note") and c["cap_note"] != "WITHIN_LIMITS" else ""
        msg = _clean_ntfy_header(
            f"[{c['signal_id']}] {c['symbol']} {c['direction']} {c['pattern_mode']} ({c['tier']}, {c['entry_mode']}) | "
            f"Win {c['win_prob_pct']:.1f}% | E {c['entry']} | SL {c['stop_loss']} | TP {c['take_profit']} | NetR {c['est_net_r']:+.2f}R{cap_tag}",
            max_len=360,
        )
        title = _clean_ntfy_header(f"{c['symbol']} {c['direction']} {c['pattern_mode']} ({session_name})", max_len=120)
        headers = {"Title": title, "Priority": "high", "Tags": "chart_with_upwards_trend"}
        chart_path = c.get("chart_path")
        try:
            if chart_path and Path(chart_path).exists():
                with open(chart_path, "rb") as fh:
                    requests.put(f"{server}/{topic}", data=fh, headers={**headers, "Filename": Path(chart_path).name, "Message": msg}, timeout=25).raise_for_status()
            else:
                requests.post(f"{server}/{topic}", data=msg.encode("utf-8"), headers=headers, timeout=15).raise_for_status()
        except requests.RequestException as exc:
            log(f"[NTFY_WARN] {c['symbol']}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Forex/Crypto Scanner AI v4.5")
    parser.add_argument("--fx-spread-bps", type=float, default=1.5)
    parser.add_argument("--crypto-spread-bps", type=float, default=11.0)
    parser.add_argument("--slippage-bps", type=float, default=0.5)
    parser.add_argument("--carry-drag-pct", type=float, default=1.5)
    parser.add_argument("--min-conviction", type=float, default=56.0)
    parser.add_argument("--min-net-r", type=float, default=1.80)
    parser.add_argument("--min-win-prob", type=float, default=52.0)
    parser.add_argument("--target-rr", type=float, default=2.5)
    parser.add_argument("--entry-mode", type=str, choices=["market", "retest"], default="retest")
    parser.add_argument("--sweep-window-bars", type=int, default=4)
    parser.add_argument("--alert-retests", type=str, default="true")
    parser.add_argument("--crypto-24-7", type=str, default="true")
    parser.add_argument("--max-bar-age-hours", type=float, default=6.0)
    parser.add_argument("--max-hold-bars", type=int, default=24)
    parser.add_argument("--max-currency-exposure", type=int, default=2)
    parser.add_argument("--news-window-min", type=int, default=45)
    parser.add_argument("--strict-confluence", type=str, default="true")
    parser.add_argument("--max-discount-pos", type=float, default=0.50)
    parser.add_argument("--poc-tolerance-atr", type=float, default=0.85)
    parser.add_argument("--lookback-bars", type=int, default=6)
    parser.add_argument("--active-sessions-only", type=str, default="true")
    parser.add_argument("--max-per-session", type=int, default=2)
    parser.add_argument("--enforce-caps", type=str, default="false")
    parser.add_argument("--signals-file", type=str, default="signals_log.csv")
    parser.add_argument("--ledger-file", type=str, default="alert_ledger.csv")
    parser.add_argument("--rating-file", type=str, default="performance_rating.json")
    parser.add_argument("--queue-file", type=str, default="pending_approval.json")
    parser.add_argument("--charts-dir", type=str, default="charts")
    parser.add_argument("--log-outcome-id", type=str, default="")
    parser.add_argument("--outcome", type=str, choices=["MANUAL_WIN", "MANUAL_LOSS", "SKIPPED"], default="MANUAL_WIN")
    parser.add_argument("--realized-r", type=float, default=np.nan)
    parser.add_argument("--fill-price", type=float, default=np.nan)
    args = parser.parse_args()

    ledger_df = load_ledger(args.ledger_file)
    now_utc = datetime.now(timezone.utc)

    if args.log_outcome_id:
        mask = ledger_df["signal_id"].astype(str) == args.log_outcome_id.strip()
        if not mask.any():
            log(f"[MANUAL_ERR] signal_id '{args.log_outcome_id}' not found in {args.ledger_file}")
            sys.exit(1)
        ledger_df.loc[mask, "outcome"] = args.outcome
        realized_val = _safe_float(args.realized_r)
        if np.isfinite(realized_val):
            ledger_df.loc[mask, "realized_r"] = realized_val
        elif args.outcome == "MANUAL_LOSS":
            ledger_df.loc[mask, "realized_r"] = -1.0
        elif args.outcome == "SKIPPED":
            ledger_df.loc[mask, "realized_r"] = 0.0
        fill_val = _safe_float(args.fill_price)
        if np.isfinite(fill_val):
            ledger_df.loc[mask, "fill_price"] = fill_val
        ledger_df.loc[mask, "exit_reason"] = "MT5_MANUAL_LOG"
        ledger_df.loc[mask, "resolved_at"] = now_utc.isoformat()
        save_ledger(args.ledger_file, ledger_df)
        rating_report = compute_self_rating(ledger_df)
        Path(args.rating_file).write_text(json.dumps(rating_report, indent=2), encoding="utf-8")
        log(f"[MANUAL_OK] Logged {args.log_outcome_id} as {args.outcome}. Grade={rating_report['overall']['grade']} ({rating_report['overall']['rating_score']})")
        return

    active_sessions_only = parse_bool(args.active_sessions_only, default=True)
    strict_confluence = parse_bool(args.strict_confluence, default=True)
    alert_retests = parse_bool(args.alert_retests, default=True)
    crypto_24_7 = parse_bool(args.crypto_24_7, default=True)
    enforce_caps = parse_bool(args.enforce_caps, default=False)
    max_per_sess = max(args.max_per_session, 1)
    max_ccy_exp = max(args.max_currency_exposure, 1)
    sweep_window_bars = int(np.clip(args.sweep_window_bars, 1, 4))

    current_session, _, session_active = classify_session(now_utc, group="FX", crypto_24_7=False)
    prior_alerts = load_prior_alerts(args.signals_file)
    news_events = fetch_high_impact_events()

    context_dfs = {k: fetch_1h(v, "60d") for k, v in CONTEXT_TICKERS.items()}
    context_dfs = {k: v for k, v in context_dfs.items() if not v.empty}

    symbol_dfs: dict[str, pd.DataFrame] = {}
    evaluated: list[dict[str, Any]] = []
    for group, mapping, bps in [("FX", FX_SYMBOLS, args.fx_spread_bps), ("CRYPTO", CRYPTO_SYMBOLS, args.crypto_spread_bps)]:
        for sym, ticker in mapping.items():
            df = fetch_1h(ticker, "60d")
            if df.empty:
                continue
            symbol_dfs[sym] = df
            if active_sessions_only and not (session_active or (group == "CRYPTO" and crypto_24_7)):
                continue
            cand = evaluate_lookback(
                sym, group, df, context_dfs, args.lookback_bars, bps, args.slippage_bps, args.carry_drag_pct,
                active_sessions_only, now_utc, news_events, args.news_window_min,
                strict_confluence=strict_confluence,
                max_discount_pos=float(np.clip(args.max_discount_pos, 0.1, 0.65)),
                poc_tolerance_atr=max(float(args.poc_tolerance_atr), 0.1),
                entry_mode=args.entry_mode,
                target_rr=max(float(args.target_rr), 1.5),
                sweep_window_bars=sweep_window_bars,
                alert_retests=alert_retests,
                crypto_24_7=crypto_24_7,
            )
            if cand:
                evaluated.append(cand)

    ledger_df, resolved_count = resolve_open_alerts(ledger_df, symbol_dfs, now_utc, max(args.max_hold_bars, 4))
    rating_report = compute_self_rating(ledger_df)
    Path(args.rating_file).write_text(json.dumps(rating_report, indent=2), encoding="utf-8")

    ov = rating_report["overall"]
    log(
        f"[RATING] resolved_now={resolved_count} | W={ov['wins']} L={ov['losses']} EXP={ov['expired']} PENDING={ov['pending']} "
        f"| WR={ov['win_rate_pct']:.1f}% | avg_R={ov['avg_realized_r']:+.3f}R | PF={ov['profit_factor']:.2f} "
        f"| Brier={ov['brier_score']:.4f} | grade={ov['grade']} ({ov['rating_score']}) | drift={rating_report['drift_flag']}"
    )

    calibrated = [apply_feedback_calibration(c, rating_report, args.min_conviction) for c in evaluated]
    calibrated.sort(key=lambda it: (it[0]["tier"], it[0]["est_net_r"], it[0]["conviction_score"]), reverse=True)

    selected: list[dict[str, Any]] = []
    for cand, eff_min_conv in calibrated:
        if active_sessions_only and not cand["active_session"]:
            continue
        if not should_alert_candidate(cand, prior_alerts):
            log(f"[SKIP_DIAG] {cand['symbol']:8s} | DEDUP ({cand['signal_id']})")
            continue
        if not (cand["win_prob_pct"] >= args.min_win_prob and cand["conviction_score"] >= eff_min_conv and cand["est_net_r"] >= args.min_net_r):
            log(
                f"[SKIP_DIAG] {cand['symbol']:8s} | FLOOR win%={cand['win_prob_pct']:.1f}/{args.min_win_prob:.1f} "
                f"score={cand['conviction_score']:.1f}/{eff_min_conv:.1f} netR={cand['est_net_r']:+.2f}/{args.min_net_r:.2f}"
            )
            continue

        within_exposure = check_currency_exposure(cand, ledger_df, selected, max_ccy_exp)
        within_session_cap = len(selected) < max_per_sess
        notes = []
        if not within_exposure:
            notes.append(f"OVER_EXPOSURE(>{max_ccy_exp})")
        if not within_session_cap:
            notes.append(f"OVER_SESSION_CAP(>{max_per_sess})")

        if enforce_caps and notes:
            log(f"[SKIP_DIAG] {cand['symbol']:8s} | CAP {' & '.join(notes)}")
            continue

        cand["exposure_warning"] = not within_exposure
        cand["cap_note"] = " | ".join(notes) if notes else "WITHIN_LIMITS"

        sym_df = symbol_dfs.get(cand["symbol"])
        if sym_df is not None:
            cand["chart_path"] = render_signal_chart(sym_df, cand, out_dir=args.charts_dir)
        selected.append(cand)
        log(f"[SELECTED] {cand['symbol']:8s} | {cand['direction']:5s} | {cand['pattern_mode']} | {cand['tier']} | netR={cand['est_net_r']:+.2f}R | {cand['cap_note']}")

    ledger_df = append_to_ledger(ledger_df, selected)
    save_ledger(args.ledger_file, ledger_df)
    append_signals_csv(args.signals_file, selected)
    write_approval_queue(args.queue_file, selected, current_session, session_active, max_per_sess, rating_report, enforce_caps, strict_confluence, args.target_rr, args.entry_mode, sweep_window_bars, alert_retests)
    send_ntfy_alert(selected, current_session)

    results_line = (
        f"SESSION_SIGNALS | queued_now={len(selected):2d} | max_per_session={max_per_sess} "
        f"| enforce_caps={enforce_caps} | alert_retests={alert_retests} | crypto_24_7={crypto_24_7} "
        f"| session={current_session} | scanner_grade={ov['grade']} ({ov['rating_score']})"
    )
    log("\n==== RESULTS ====")
    log(results_line)
    if not selected:
        log("[INFO] No new sweep-backed setups passed dedup/floor filters on this run.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"[FATAL] {type(exc).__name__}: {exc}")
        sys.exit(1)
