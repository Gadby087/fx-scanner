#!/usr/bin/env python3
"""
Quality-data runner: re-run the testers on real broker quotes (OANDA practice account).

Put it in the same folder as miner.py, strategies.py, hybrid.py and forex_scanner.py.

What it changes compared with the Yahoo-based runs:
  - Candles come from OANDA's free practice account: real BID and ASK prices.
  - The real spread is measured from the data and used as the trading cost, instead of
    a guessed number.
  - Several years of hourly history instead of about two.
  - Forex only (OANDA has no crypto candles here, so crypto is skipped).

Setup:
  1. Open a free OANDA practice (demo) account and generate an API token in its Hub.
  2. In GitHub, add the token as a repository secret named OANDA_TOKEN.
  Never paste the token into chat, screenshots or files.

Usage:
  python miner3.py                       # machine-learning miner on OANDA data
  python miner3.py --tool strategies     # the classic-rules tester
  python miner3.py --tool hybrid         # the rules-agree tester
  python miner3.py --days 1800 --horizons 2,4
"""
import argparse
import os
import sys
import time

import pandas as pd
import requests

import forex_scanner
import miner
import strategies

API = "https://api-fxpractice.oanda.com"
_cache = {}
_spreads = {}
DAYS = 1100


def to_instrument(ticker):
    """'EURUSD=X' -> 'EUR_USD'. Anything that is not a forex pair is skipped."""
    if not ticker.endswith("=X"):
        return None
    s = ticker[:-2]
    return f"{s[:3]}_{s[3:]}"


def oanda_fetch(ticker):
    inst = to_instrument(ticker)
    if inst is None:
        return None
    if inst in _cache:
        return _cache[inst]
    token = os.environ.get("OANDA_TOKEN")
    if not token:
        sys.exit("OANDA_TOKEN is not set. Add it as a GitHub secret first.")
    headers = {"Authorization": f"Bearer {token}"}
    end = pd.Timestamp.now(tz="UTC")
    frm = (end - pd.Timedelta(days=DAYS)).floor("h")
    rows = []
    while frm < end:
        params = {"granularity": "H1", "price": "BA", "count": 5000,
                  "from": frm.strftime("%Y-%m-%dT%H:%M:%SZ")}
        try:
            resp = requests.get(f"{API}/v3/instruments/{inst}/candles", headers=headers,
                                params=params, timeout=30)
        except requests.RequestException as exc:
            print(f"  {inst}: request failed ({exc})")
            return None
        if resp.status_code != 200:
            print(f"  {inst}: OANDA returned {resp.status_code}: {resp.text[:150]}")
            return None
        candles = resp.json().get("candles", [])
        if not candles:
            break
        for c in candles:
            if c.get("complete") and "bid" in c and "ask" in c:
                b, a = c["bid"], c["ask"]
                rows.append([c["time"]] + [float(b[k]) for k in "ohlc"]
                            + [float(a[k]) for k in "ohlc"])
        nxt = pd.Timestamp(candles[-1]["time"]) + pd.Timedelta(hours=1)
        if nxt <= frm:
            break
        frm = nxt
        time.sleep(0.05)
    if len(rows) < 1000:
        print(f"  {inst}: only {len(rows)} candles returned")
        return None
    d = pd.DataFrame(rows, columns=["time", "bo", "bh", "bl", "bc", "ao", "ah", "al", "ac"])
    d["time"] = pd.to_datetime(d["time"], utc=True)
    d = d.drop_duplicates("time").set_index("time").sort_index()
    out = pd.DataFrame({"Open": (d["bo"] + d["ao"]) / 2, "High": (d["bh"] + d["ah"]) / 2,
                        "Low": (d["bl"] + d["al"]) / 2, "Close": (d["bc"] + d["ac"]) / 2})
    _spreads[inst] = float(((d["ac"] - d["bc"]) / out["Close"] * 1e4).median())
    _cache[inst] = out
    return out


def main():
    global DAYS
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", choices=["miner", "strategies", "hybrid"], default="miner")
    ap.add_argument("--days", type=int, default=DAYS, help="days of hourly history to load")
    args, rest = ap.parse_known_args()
    DAYS = args.days

    print("Loading OANDA quotes...", flush=True)
    for ticker in forex_scanner.PAIRS.values():
        print(f"  {ticker}", flush=True)
        oanda_fetch(ticker)
    if not _spreads:
        sys.exit("No OANDA data loaded. Check the token and that it belongs to a practice account.")
    med = float(pd.Series(_spreads).median())
    print("Measured median spread by pair (bps): "
          + ", ".join(f"{k} {v:.2f}" for k, v in sorted(_spreads.items())))
    print(f"Measured spread used as the forex cost: {med:.2f} bps "
          f"(from {len(_spreads)} pairs, about {DAYS} days of hourly quotes)")
    if "--fx-spread-bps" not in rest:
        rest += ["--fx-spread-bps", f"{med:.2f}"]

    if args.tool == "hybrid":
        import hybrid as module
    else:
        module = miner if args.tool == "miner" else strategies
    module.fetch = oanda_fetch
    sys.argv = [sys.argv[0]] + rest
    module.main()


if __name__ == "__main__":
    main()
