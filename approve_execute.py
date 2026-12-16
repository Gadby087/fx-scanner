#!/usr/bin/env python3
"""Approval-gated trade execution handler with automatic latest/top signal selection."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests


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


def select_candidate(
    signal_id: str,
    queue_file: str,
    signals_file: str,
) -> dict[str, Any] | None:
    requested = (signal_id or "").strip()
    auto_pick = requested == "" or requested.upper() in {"LATEST", "TOP", "AUTO", "NEXT"}

    q_path = Path(queue_file)
    if q_path.exists():
        try:
            payload = json.loads(q_path.read_text(encoding="utf-8"))
            candidates = payload.get("candidates", [])
            if isinstance(candidates, list) and candidates:
                if auto_pick:
                    for item in candidates:
                        if str(item.get("status", "PENDING_APPROVAL")).upper() == "PENDING_APPROVAL":
                            return dict(item)
                    return dict(candidates[0])
                for item in candidates:
                    if str(item.get("signal_id", "")).strip() == requested:
                        return dict(item)
        except (json.JSONDecodeError, OSError):
            pass

    s_path = Path(signals_file)
    if s_path.exists():
        df = pd.read_csv(s_path)
        if not df.empty and "signal_id" in df.columns:
            if auto_pick:
                if "status" in df.columns:
                    pending = df[df["status"].astype(str).str.upper() == "PENDING_APPROVAL"]
                    if not pending.empty:
                        row = pending.iloc[-1].to_dict()
                        return {k: (None if pd.isna(v) else v) for k, v in row.items()}
                row = df.iloc[-1].to_dict()
                return {k: (None if pd.isna(v) else v) for k, v in row.items()}

            matches = df[df["signal_id"].astype(str).str.strip() == requested]
            if not matches.empty:
                row = matches.iloc[-1].to_dict()
                return {k: (None if pd.isna(v) else v) for k, v in row.items()}

    return None


def update_queue_status(queue_file: str, signal_id: str, new_status: str) -> None:
    q_path = Path(queue_file)
    if not q_path.exists():
        return
    try:
        payload = json.loads(q_path.read_text(encoding="utf-8"))
        candidates = payload.get("candidates", [])
        if not isinstance(candidates, list):
            return
        for item in candidates:
            if str(item.get("signal_id", "")).strip() == signal_id.strip():
                item["status"] = new_status
                item["updated_at"] = datetime.now(timezone.utc).isoformat()
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        q_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except (json.JSONDecodeError, OSError):
        pass


def update_signals_log(
    signals_file: str,
    signal_id: str,
    new_status: str,
    decision: str,
    dry_run: bool,
) -> None:
    path = Path(signals_file)
    now_iso = datetime.now(timezone.utc).isoformat()
    if not path.exists():
        return

    df = pd.read_csv(path)
    if df.empty or "signal_id" not in df.columns:
        return

    for col, default_val in [
        ("status", "PENDING_APPROVAL"),
        ("approval_decision", ""),
        ("approved_at", ""),
        ("execution_mode", ""),
    ]:
        if col not in df.columns:
            df[col] = default_val

    mask = df["signal_id"].astype(str).str.strip() == signal_id.strip()
    df.loc[mask, "status"] = new_status
    df.loc[mask, "approval_decision"] = decision
    df.loc[mask, "approved_at"] = now_iso
    df.loc[mask, "execution_mode"] = "DRY_RUN" if dry_run else "LIVE_HOOK"
    df.to_csv(path, index=False)


def append_execution_log(exec_log_file: str, record: dict[str, Any]) -> None:
    path = Path(exec_log_file)
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(existing, list):
                existing = []
        except (json.JSONDecodeError, OSError):
            existing = []
    else:
        existing = []

    existing.append(record)
    path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def send_ntfy_status(message: str, title: str = "Scanner AI Approval Gate") -> None:
    topic = (os.getenv("NTFY_TOPIC") or "").strip()
    server = (os.getenv("NTFY_SERVER") or "https://ntfy.sh").strip().rstrip("/")
    if not topic:
        return

    headers = {
        "Title": title,
        "Priority": "default",
        "Tags": "white_check_mark,robot",
    }
    try:
        resp = requests.post(f"{server}/{topic}", data=message.encode("utf-8"), headers=headers, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"Warning: failed to send ntfy status update: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Approve and execute a queued Scanner AI signal")
    parser.add_argument("--signal-id", default="LATEST", type=str, help="Signal ID or LATEST/TOP for highest pending")
    parser.add_argument("--confirm", required=True, type=str, help="Type APPROVE to approve or REJECT to decline")
    parser.add_argument("--dry-run", type=str, default="true")
    parser.add_argument("--risk-pct", type=float, default=1.0)
    parser.add_argument("--queue-file", type=str, default="pending_approval.json")
    parser.add_argument("--signals-file", type=str, default="signals_log.csv")
    parser.add_argument("--exec-log-file", type=str, default="execution_log.json")
    args = parser.parse_args()

    requested_id = (args.signal_id or "LATEST").strip()
    confirm_val = args.confirm.strip().upper()
    dry_run = parse_bool(args.dry_run, default=True)
    now_iso = datetime.now(timezone.utc).isoformat()

    print(
        f"Approval gate started at {now_iso} | requested_id={requested_id} "
        f"| confirm={confirm_val} | dry_run={dry_run}"
    )

    candidate = select_candidate(
        signal_id=requested_id,
        queue_file=args.queue_file,
        signals_file=args.signals_file,
    )
    if candidate is None:
        print("\n==== RESULTS ====")
        print(f"APPROVAL_RESULT | status=NOT_FOUND | requested_id={requested_id}")
        raise SystemExit(1)

    signal_id = str(candidate.get("signal_id", requested_id)).strip()
    symbol = str(candidate.get("symbol", "UNKNOWN"))
    direction = str(candidate.get("direction", "UNKNOWN"))
    entry = candidate.get("entry")
    sl = candidate.get("stop_loss")
    tp = candidate.get("take_profit")
    net_r = candidate.get("est_net_r")

    if confirm_val == "REJECT":
        update_signals_log(args.signals_file, signal_id, "REJECTED", "REJECT", dry_run)
        update_queue_status(args.queue_file, signal_id, "REJECTED")
        rec = {
            "timestamp": now_iso,
            "signal_id": signal_id,
            "symbol": symbol,
            "direction": direction,
            "decision": "REJECT",
            "status": "REJECTED",
            "dry_run": dry_run,
        }
        append_execution_log(args.exec_log_file, rec)
        send_ntfy_status(f"Rejected signal {signal_id} ({symbol} {direction}).")
        print("\n==== RESULTS ====")
        print(f"APPROVAL_RESULT | status=REJECTED | signal_id={signal_id} | {symbol} | {direction}")
        return

    if confirm_val != "APPROVE":
        print("Execution blocked: confirm_execute must be set to APPROVE (or REJECT).")
        print("\n==== RESULTS ====")
        print(f"APPROVAL_RESULT | status=BLOCKED | signal_id={signal_id} | reason=MISSING_APPROVE")
        raise SystemExit(1)

    exec_status = "EXECUTED_DRY_RUN" if dry_run else "APPROVED_FOR_BROKER"
    update_signals_log(args.signals_file, signal_id, exec_status, "APPROVE", dry_run)
    update_queue_status(args.queue_file, signal_id, exec_status)

    order_payload = {
        "timestamp": now_iso,
        "signal_id": signal_id,
        "symbol": symbol,
        "direction": direction,
        "entry": entry,
        "stop_loss": sl,
        "take_profit": tp,
        "est_net_r": net_r,
        "risk_pct": args.risk_pct,
        "dry_run": dry_run,
        "status": exec_status,
    }
    append_execution_log(args.exec_log_file, order_payload)

    if dry_run:
        print(
            f"[DRY-RUN] Approved order simulated: {symbol} {direction} | entry={entry} "
            f"| SL={sl} | TP={tp} | risk={args.risk_pct}%"
        )
    else:
        print(
            f"[LIVE-HOOK] Approved order marked ready for broker: {symbol} {direction} "
            f"| entry={entry} | SL={sl} | TP={tp} | risk={args.risk_pct}%"
        )

    send_ntfy_status(
        f"{exec_status}: {signal_id} | {symbol} {direction} @ {entry} (SL {sl}, TP {tp}, risk {args.risk_pct}%)"
    )

    print("\n==== RESULTS ====")
    print(
        f"APPROVAL_RESULT | status={exec_status} | signal_id={signal_id} | {symbol} "
        f"| {direction} | entry={entry} | SL={sl} | TP={tp} | risk_pct={args.risk_pct}"
    )


if __name__ == "__main__":
    main()
    
