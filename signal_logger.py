#!/usr/bin/env python3
"""Append dispatched scanner trade plans to a CSV log for audit and analysis."""

import csv
import os
from datetime import datetime, timezone

LOG_FILE = os.environ.get("SIGNAL_LOG_FILE", "signals_log.csv")

FIELDNAMES = [
    "logged_at_utc",
    "symbol",
    "mode",
    "setup",
    "direction",
    "session",
    "entry",
    "sl",
    "tp",
    "rr",
    "score",
    "est_ev",
]


def append_signal_log(plan: dict, log_path: str = LOG_FILE) -> None:
    file_exists = os.path.exists(log_path)
    row = {
        "logged_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": plan.get("symbol", ""),
        "mode": plan.get("mode", ""),
        "setup": plan.get("setup", ""),
        "direction": plan.get("direction", ""),
        "session": plan.get("session", ""),
        "entry": f"{float(plan.get('entry', 0.0)):.6f}",
        "sl": f"{float(plan.get('sl', 0.0)):.6f}",
        "tp": f"{float(plan.get('tp', 0.0)):.6f}",
        "rr": plan.get("rr", 0.0),
        "score": plan.get("score", 0.0),
        "est_ev": plan.get("est_ev", 0.0),
    }
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
