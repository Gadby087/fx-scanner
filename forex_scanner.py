#!/usr/bin/env python3
"""Forex/Crypto Scanner AI surfacing the top 2 highest-probability setups per active session."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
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


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema20"] = out["Close"].ewm(span=20, adjust=False).mean()
    out["ema50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["ema200"] = out["Close"].ewm(span=200, adjust=False).mean()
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
    out["participation_ratio"] = np.where(vol_med > 0, vol_num / vol_med.replace(0, np.nan), out["vol_ratio"])

    out["swing_high_16"] = out["High"].shift(1).rolling(16, min_periods=8).max()
    out["swing_low_16"] = out["Low"].shift(1).rolling(16, min_periods=8).min()
    return out


def fetch_1h(ticker: str, period: str = "60d") -> pd.DataFrame:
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


def classify_session(ts_utc: datetime) -> tuple[str, float, bool]:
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
            aligned = (direction == "LONG" and dxy_ret <= 0) or (direction == "SHORT" and dxy_ret >= 0)
            score += 0.20 if aligned else -0.10
        elif symbol.startswith("USD/"):
            aligned = (direction == "LONG" and dxy_ret >= 0) or (direction == "SHORT" and dxy_ret <= 0)
            score += 0.20 if aligned else -0.10

    btc_df = context_dfs.get("btc")
    if btc_df is not None and len(btc_df) >= 12 and symbol in CRYPTO_SYMBOLS:
        btc_ret = float(btc_df["Close"].iloc[-1] / btc_df["Close"].iloc[-5] - 1.0)
        aligned = (direction == "LONG" and btc_ret >= 0) or (direction == "SHORT" and btc_ret <= 0)
        score += 0.20 if aligned else -0.10

    return float(np.clip(score, 0.0, 1.0))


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
    min_vol_ratio: float = 0.90,
    hold_hours: int = 12,
    sl_atr: float = 1.4,
    tp_atr: float = 2.8,
) -> dict[str, Any] | None:
    row = df.iloc[idx_pos]

    entry = float(row["Close"])
    open_px = float(row["Open"])
    high_px = float(row["High"])
    low_px = float(row["Low"])
    ema20 = float(row["ema20"])
    ema50 = float(row["ema50"])
    ema200 = float(row["ema200"])
    mom4 = float(row["mom_4"]) if pd.notna(row["mom_4"]) else 0.0
    atr = float(row["atr"])
    vol_ratio = float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else 0.0
    part_ratio = float(row["participation_ratio"]) if pd.notna(row["participation_ratio"]) else 1.0
    swing_high = float(row["swing_high_16"]) if pd.notna(row["swing_high_16"]) else high_px
    swing_low = float(row["swing_low_16"]) if pd.notna(row["swing_low_16"]) else low_px

    if np.isnan(atr) or atr <= 0 or np.isnan(ema200) or vol_ratio < min_vol_ratio:
        return None

    idx_ts = pd.Timestamp(df.index[idx_pos])
    dt_utc = (
        idx_ts.to_pydatetime().astimezone(timezone.utc)
        if idx_ts.tzinfo
        else idx_ts.to_pydatetime().replace(tzinfo=timezone.utc)
    )
    session_name, session_score, is_active_session = classify_session(dt_utc)

    if active_sessions_only and not is_active_session:
        return None

    bull_trend = entry > ema200 and ema50 >= ema200 * 0.998 and mom4 > -0.001
    bear_trend = entry < ema200 and ema50 <= ema200 * 1.002 and mom4 < 0.001

    bull_pullback = abs(low_px - ema50) <= atr * 0.85 and entry >= open_px and entry >= ema20 * 0.999
    bull_breakout = entry > swing_high and entry >= open_px
    bear_pullback = abs(high_px - ema50) <= atr * 0.85 and entry <= open_px and entry <= ema20 * 1.001
    bear_breakdown = entry < swing_low and entry <= open_px

    direction = None
    setup_type = ""
    if bull_trend and (bull_breakout or bull_pullback):
        direction = "LONG"
        setup_type = "STRUCTURE_BREAKOUT" if bull_breakout else "TREND_PULLBACK"
    elif bear_trend and (bear_breakdown or bear_pullback):
        direction = "SHORT"
        setup_type = "STRUCTURE_BREAKDOWN" if bear_breakdown else "TREND_PULLBACK"

    if direction is None:
        return None

    sl_dist = atr * sl_atr
    tp_dist = atr * tp_atr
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
        np.clip((abs(entry - ema200) / max(atr * 2.5, 1e-12)) * 0.65 + min(abs(mom4) * 90.0, 0.35), 0.0, 1.0)
    )
    vol_part_score = float(
        np.clip(((vol_ratio - 0.75) / 1.15) * 0.65 + (np.clip(part_ratio, 0.5, 2.0) / 2.0) * 0.35, 0.0, 1.0)
    )
    structure_score = 0.90 if "BREAK" in setup_type else 0.82
    macro_score = get_macro_alignment(context_dfs, symbol, direction)

    raw_conviction = (
        trend_mom_score * 0.28
        + vol_part_score * 0.24
        + structure_score * 0.20
        + session_score * 0.16
        + macro_score * 0.12
    ) * 100.0
    conviction_score = round(float(np.clip(raw_conviction, 0.0, 99.9)), 1)

    # Estimated win probability (%) combining conviction, session edge, and cost-adjusted R
    raw_win_prob = 44.0 + (conviction_score - 50.0) * 0.42 + max(est_net_r - 1.0, 0.0) * 4.5
    win_prob_pct = round(float(np.clip(raw_win_prob, 45.0, 88.0)), 1)

    bar_ts = str(df.index[idx_pos])
    signal_id = hashlib.sha256(f"{symbol}|{bar_ts}|{direction}".encode("utf-8")).hexdigest()[:10]

    return {
        "signal_id": signal_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "utc_date": dt_utc.strftime("%Y-%m-%d"),
        "bar_timestamp": bar_ts,
        "session": session_name,
        "active_session": is_active_session,
        "setup": setup_type,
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
        )
        if cand is None:
            continue
        if best_cand is None or (cand["win_prob_pct"], cand["conviction_score"], cand["est_net_r"]) > (
            best_cand["win_prob_pct"],
            best_cand["conviction_score"],
            best_cand["est_net_r"],
        ):
            best_cand = cand

    return best_cand


def load_session_alert_history(
    signals_file: str,
    today_utc: str,
    session_name: str,
) -> tuple[set[str], int]:
    path = Path(signals_file)
    if not path.exists():
        return set(), 0
    df = pd.read_csv(path)
    if df.empty or "signal_id" not in df.columns:
        return set(), 0

    all_ids = set(df["signal_id"].astype(str).tolist())
    if "session" not in df.columns:
        return all_ids, 0

    date_col = df["utc_date"].astype(str) if "utc_date" in df.columns else df["created_at"].astype(str)
    session_rows = df[date_col.str.startswith(today_utc) & (df["session"].astype(str) == session_name)]
    return all_ids, len(session_rows)


def append_signals_csv(path_str: str, candidates: list[dict[str, Any]]) -> None:
    if not candidates:
        return
    path = Path(path_str)
    df_new = pd.DataFrame(candidates)
    if path.exists():
        df_old = pd.read_csv(path)
        merged = pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(subset=["signal_id"])
        merged.to_csv(path, index=False)
    else:
        df_new.to_csv(path, index=False)


def write_approval_queue(
    path_str: str,
    candidates: list[dict[str, Any]],
    session_total: int,
    current_session: str,
    session_active: bool,
    max_per_session: int,
) -> None:
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "policy": "MANUAL_APPROVAL_REQUIRED_TOP_PER_ACTIVE_SESSION",
        "current_utc_session": current_session,
        "active_session_window": session_active,
        "max_per_session": max_per_session,
        "session_signal_count_utc": session_total,
        "daily_limit_enabled": False,
        "candidates": candidates,
    }
    Path(path_str).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def send_ntfy_alert(candidates: list[dict[str, Any]], session_name: str) -> None:
    topic = (os.getenv("NTFY_TOPIC") or "").strip()
    server = (os.getenv("NTFY_SERVER") or "https://ntfy.sh").strip().rstrip("/")
    if not topic or not candidates:
        return

    lines = [
        f"[{c['signal_id']}] {c['symbol']} {c['direction']} @ {c['entry']} "
        f"(Win% {c['win_prob_pct']:.1f}%, SL {c['stop_loss']}, TP {c['take_profit']}, "
        f"NetR {c['est_net_r']:+.2f}R, Score {c['conviction_score']})"
        for c in candidates
    ]
    body = f"Top {len(candidates)} high-probability setup(s) for {session_name}:\n" + "\n".join(lines)
    headers = {
        "Title": f"Scanner AI ({session_name}): {len(candidates)} Top Setup(s)",
        "Priority": "high",
        "Tags": "chart_with_upwards_trend,fire",
    }
    try:
        resp = requests.post(f"{server}/{topic}", data=body.encode("utf-8"), headers=headers, timeout=15)
        resp.raise_for_status()
        print(f"Sent ntfy alert to '{server}/{topic}' for {len(candidates)} signal(s).")
    except requests.RequestException as exc:
        print(f"Warning: ntfy alert failed: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Forex/Crypto Scanner AI (top highest-probability setups per active session)"
    )
    parser.add_argument("--fx-spread-bps", type=float, default=1.5)
    parser.add_argument("--crypto-spread-bps", type=float, default=11.0)
    parser.add_argument("--slippage-bps", type=float, default=0.5)
    parser.add_argument("--carry-drag-pct", type=float, default=1.5)
    parser.add_argument("--min-conviction", type=float, default=55.0)
    parser.add_argument("--min-net-r", type=float, default=1.00)
    parser.add_argument("--min-win-prob", type=float, default=52.0)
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
    seen_signal_ids, session_logged_count = load_session_alert_history(
        signals_file=args.signals_file,
        today_utc=today_str,
        session_name=current_session,
    )
    remaining_session_slots = max(max_per_session - session_logged_count, 0)

    print(f"Forex Scanner AI started at {now_utc.isoformat()} | UTC Date: {today_str}")
    print(
        f"Session: {current_session} (active={session_active}) "
        f"| active_sessions_only={active_sessions_only} | lookback_bars={lookback_bars}"
    )
    print(
        f"Session quota: top {max_per_session} per active session (no daily cap) "
        f"| Logged in {current_session} today: {session_logged_count} | Remaining slots: {remaining_session_slots}"
    )

    context_dfs: dict[str, pd.DataFrame] = {}
    for ctx_key, ctx_ticker in CONTEXT_TICKERS.items():
        ctx_df = fetch_1h(ctx_ticker, period="60d")
        if not ctx_df.empty:
            context_dfs[ctx_key] = ctx_df

    evaluated: list[dict[str, Any]] = []
    if active_sessions_only and not session_active:
        print(f"[SESSION] Outside active session windows ({current_session}); skipping new alerts.")
    else:
        for group, mapping, bps in [
            ("FX", FX_SYMBOLS, args.fx_spread_bps),
            ("CRYPTO", CRYPTO_SYMBOLS, args.crypto_spread_bps),
        ]:
            for sym, ticker in mapping.items():
                df = fetch_1h(ticker, period="60d")
                if df.empty:
                    print(f"[SCAN] {sym:8s}: no data")
                    continue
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
                )
                if cand is None:
                    print(f"[SCAN] {sym:8s}: no valid setup")
                    continue
                evaluated.append(cand)

    evaluated.sort(
        key=lambda x: (x["win_prob_pct"], x["conviction_score"], x["est_net_r"]),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    if remaining_session_slots > 0 and (not active_sessions_only or session_active):
        for cand in evaluated:
            if cand["signal_id"] in seen_signal_ids:
                continue
            if (
                cand["win_prob_pct"] >= args.min_win_prob
                and cand["conviction_score"] >= args.min_conviction
                and cand["est_net_r"] >= args.min_net_r
            ):
                selected.append(cand)
                seen_signal_ids.add(cand["signal_id"])
                if len(selected) >= remaining_session_slots:
                    break

    for c in evaluated:
        is_sel = any(s["signal_id"] == c["signal_id"] for s in selected)
        print(
            f"[SCAN] {c['symbol']:8s} | {c['direction']:5s} | {c['session']:14s} "
            f"| {c['setup']:18s} | win%={c['win_prob_pct']:4.1f}% | score={c['conviction_score']:4.1f} "
            f"| net_R={c['est_net_r']:+.3f}R | id={c['signal_id']} | selected={is_sel}"
        )

    append_signals_csv(args.signals_file, selected)
    session_total = session_logged_count + len(selected)
    write_approval_queue(
        path_str=args.queue_file,
        candidates=selected,
        session_total=session_total,
        current_session=current_session,
        session_active=session_active,
        max_per_session=max_per_session,
    )
    send_ntfy_alert(selected, current_session)

    print("\n==== RESULTS ====")
    print(
        f"SESSION_SIGNALS | queued_now={len(selected):2d} | session_total={session_total:2d} "
        f"| max_per_session={max_per_session} | session={current_session} | daily_cap=NONE | approval=MANUAL"
    )
    for c in selected:
        print(
            f"SIGNAL | id={c['signal_id']} | {c['symbol']:8s} | {c['direction']:5s} "
            f"| win%={c['win_prob_pct']:4.1f}% | entry={c['entry']} | SL={c['stop_loss']} "
            f"| TP={c['take_profit']} | net_R={c['est_net_r']:+.3f}R | score={c['conviction_score']:4.1f} "
            f"| {c['session']} | {c['setup']}"
        )


if __name__ == "__main__":
    main()
        
