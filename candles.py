#!/usr/bin/env python3
"""
Candlestick pattern tester: does any pattern reliably point price in one direction?

Put it in the same folder as strategies.py and forex_scanner.py.

It detects 20 classic candlestick patterns on hourly candles (hammer, shooting star,
pin bars, engulfing, harami, piercing line, dark cloud, tweezers, morning/evening star,
three soldiers/crows, inside-bar breaks, marubozu) and measures what price did next,
in the direction each pattern is supposed to predict, 1, 4 and 12 hours later.

Honest statistics:
  - Many patterns x markets x horizons are tested at once, so some will look good by
    luck. A Benjamini-Hochberg false-discovery correction is applied (q-value).
  - A pattern only counts if it is also profitable AFTER costs in BOTH the first
    two-thirds and the last third of the data.
  - Events are spaced out so that they do not overlap.

Alert mode (use only for patterns that SURVIVE the test):
  python candles.py --alert "bull_engulf:4,morning_star:12"
  Sends a push (via ntfy, NTFY_TOPIC secret) when one of those patterns has just formed.

Usage:
  python candles.py
  python candles.py --source oanda --days 1800    # real OANDA quotes (needs OANDA_TOKEN)
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
import requests

from forex_scanner import CRYPTO, PAIRS
from strategies import WARMUP, features, fetch

HORIZONS = [1, 4, 12]
MIN_EVENTS = 100
MIN_HALF = 30
DIRS = {
    "hammer": 1, "shooting_star": -1, "pin_bull": 1, "pin_bear": -1,
    "bull_engulf": 1, "bear_engulf": -1, "bull_harami": 1, "bear_harami": -1,
    "piercing": 1, "dark_cloud": -1, "tweezer_bottom": 1, "tweezer_top": -1,
    "morning_star": 1, "evening_star": -1, "three_soldiers": 1, "three_crows": -1,
    "inside_break_up": 1, "inside_break_down": -1, "marubozu_up": 1, "marubozu_down": -1,
}


def detect(d):
    o, h, l, c, atr = d["Open"], d["High"], d["Low"], d["Close"], d["atr"]
    body = (c - o).abs()
    rng = h - l
    top, bot = np.maximum(o, c), np.minimum(o, c)
    uw, lw = h - top, bot - l
    up, dn = c > o, c < o
    o1, c1, h1, l1, b1 = o.shift(1), c.shift(1), h.shift(1), l.shift(1), body.shift(1)
    o2, c2, h2, l2, b2 = o.shift(2), c.shift(2), h.shift(2), l.shift(2), body.shift(2)
    up1, dn1 = up.shift(1, fill_value=False), dn.shift(1, fill_value=False)
    up2, dn2 = up.shift(2, fill_value=False), dn.shift(2, fill_value=False)
    P = {}
    P["hammer"] = (lw >= 2 * body) & (uw <= 0.5 * body) & (rng >= 0.5 * atr)
    P["shooting_star"] = (uw >= 2 * body) & (lw <= 0.5 * body) & (rng >= 0.5 * atr)
    P["pin_bull"] = (lw >= 0.6 * rng) & (body <= 0.25 * rng) & (rng >= 0.7 * atr)
    P["pin_bear"] = (uw >= 0.6 * rng) & (body <= 0.25 * rng) & (rng >= 0.7 * atr)
    P["bull_engulf"] = dn1 & up & (o <= c1) & (c >= o1) & (body >= b1) & (b1 >= 0.3 * atr)
    P["bear_engulf"] = up1 & dn & (o >= c1) & (c <= o1) & (body >= b1) & (b1 >= 0.3 * atr)
    P["bull_harami"] = dn1 & up & (o >= c1) & (c <= o1) & (b1 >= 0.8 * atr) & (body <= 0.5 * b1)
    P["bear_harami"] = up1 & dn & (o <= c1) & (c >= o1) & (b1 >= 0.8 * atr) & (body <= 0.5 * b1)
    P["piercing"] = dn1 & up & (b1 >= 0.8 * atr) & (o <= c1) & (c > (o1 + c1) / 2) & (c < o1)
    P["dark_cloud"] = up1 & dn & (b1 >= 0.8 * atr) & (o >= c1) & (c < (o1 + c1) / 2) & (c > o1)
    P["tweezer_bottom"] = dn1 & up & ((l - l1).abs() <= 0.1 * atr) & (b1 >= 0.3 * atr)
    P["tweezer_top"] = up1 & dn & ((h - h1).abs() <= 0.1 * atr) & (b1 >= 0.3 * atr)
    P["morning_star"] = dn2 & (b2 >= 0.8 * atr) & (b1 <= 0.3 * b2) & up & (c > (o2 + c2) / 2)
    P["evening_star"] = up2 & (b2 >= 0.8 * atr) & (b1 <= 0.3 * b2) & dn & (c < (o2 + c2) / 2)
    P["three_soldiers"] = (up & up1 & up2 & (c > c1) & (c1 > c2) & (o > o1) & (o <= c1)
                           & (o1 > o2) & (o1 <= c2) & (body >= 0.5 * atr) & (b1 >= 0.5 * atr)
                           & (b2 >= 0.5 * atr))
    P["three_crows"] = (dn & dn1 & dn2 & (c < c1) & (c1 < c2) & (o < o1) & (o >= c1)
                        & (o1 < o2) & (o1 >= c2) & (body >= 0.5 * atr) & (b1 >= 0.5 * atr)
                        & (b2 >= 0.5 * atr))
    inside = (h1 < h2) & (l1 > l2)
    P["inside_break_up"] = inside & (c > h2)
    P["inside_break_down"] = inside & (c < l2)
    P["marubozu_up"] = up & (body >= 0.9 * rng) & (body >= 1.2 * atr)
    P["marubozu_down"] = dn & (body >= 0.9 * rng) & (body >= 1.2 * atr)
    return {k: v.fillna(False).values.astype(bool) for k, v in P.items()}


def tstat(a):
    n = len(a)
    sd = a.std(ddof=1) if n > 2 else 0
    return a.mean() / (sd / np.sqrt(n)) if sd > 0 else float("nan")


def bh_q(p):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    q = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    out = np.empty(m)
    out[order] = q
    return out


def collect(data):
    events = {}
    for dd in data.values():
        c, o = dd["c"], dd["o"]
        n = len(c)
        for H in HORIZONS:
            fwd = np.full(n, np.nan)
            fwd[: n - H] = (c[H:] / o[1: n - H + 1] - 1) * 1e4
            valid = ~np.isnan(fwd)
            valid[:WARMUP] = False
            for name, mask in dd["pats"].items():
                idx = np.flatnonzero(mask & valid)
                keep, last = [], -10 ** 9
                for i in idx:
                    if i - last >= H:
                        keep.append(i)
                        last = i
                if not keep:
                    continue
                keep = np.array(keep)
                bucket = events.setdefault((name, dd["market"], H), ([], []))
                bucket[0].append(DIRS[name] * fwd[keep])
                bucket[1].append(dd["times"][keep])
    return events


def analyse(events, spreads, cutoff):
    rows = []
    for (name, market, H), (rs, ts) in events.items():
        r = np.concatenate(rs)
        t = pd.DatetimeIndex(np.concatenate([np.asarray(x) for x in ts]))
        if len(r) < MIN_EVENTS:
            continue
        tr, te = r[t < cutoff], r[t >= cutoff]
        if len(tr) < MIN_HALF or len(te) < MIN_HALF:
            continue
        sp = spreads[market]
        tg = tstat(r)
        rows.append(dict(pattern=name, market=market, hold_h=H, n=len(r),
                         hit=100 * (r > 0).mean(), gross_bps=r.mean(), net_bps=r.mean() - sp,
                         t_gross=tg, p=math.erfc(abs(tg) / math.sqrt(2)) if tg == tg else 1.0,
                         t_train=tstat(tr), t_test=tstat(te),
                         net_train=tr.mean() - sp, net_test=te.mean() - sp))
    if rows:
        q = bh_q([r["p"] for r in rows])
        for r, qq in zip(rows, q):
            r["q"] = qq
            r["survivor"] = bool(qq < 0.10 and r["net_bps"] > 0 and r["net_train"] > 0
                                 and r["net_test"] > 0)
    return rows


def show(rows, cols, n):
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    if not rows:
        print("  (none)")
        return
    df = pd.DataFrame(rows)[cols].head(n).copy()
    for col in df.columns:
        if df[col].dtype == float:
            df[col] = df[col].round(2)
    print(df.to_string(index=False))


def load(fetch_fn):
    data = {}
    instruments = [(k, v, "crypto") for k, v in CRYPTO.items()] + \
                  [(k, v, "forex") for k, v in PAIRS.items()]
    for name, ticker, market in instruments:
        print(f"Loading {name}...", flush=True)
        df = fetch_fn(ticker)
        if df is None:
            print(f"  no data for {name}")
            continue
        d = features(df)
        data[name] = dict(market=market, times=d.index, o=d["Open"].values, c=d["Close"].values,
                          pats=detect(d), d=d)
    return data


def push(title, body):
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        print("NTFY_TOPIC not set; would send:", title, body)
        return
    try:
        requests.post(f"https://ntfy.sh/{topic}", data=body.encode("utf-8"),
                      headers={"Title": title, "Priority": "high"}, timeout=10)
    except requests.RequestException as exc:
        print("Push failed:", exc)


def run_alerts(spec, fetch_fn):
    wanted = []
    for item in spec.split(","):
        name, _, h = item.strip().partition(":")
        if name not in DIRS:
            sys.exit(f"Unknown pattern '{name}'. Options: {', '.join(DIRS)}")
        wanted.append((name, h or "4"))
    data = load(fetch_fn)
    sent = 0
    for inst, dd in data.items():
        for name, h in wanted:
            if dd["pats"][name][-1]:
                side = "LONG" if DIRS[name] == 1 else "SHORT"
                when = dd["times"][-1]
                body = (f"{name} formed on the {when:%Y-%m-%d %H:%M} UTC hourly candle. "
                        f"Past tests suggest holding about {h}h. Check the chart first; "
                        f"this is a statistical lean, not a prediction.")
                print(f"ALERT {inst} {side} {name}")
                push(f"{inst} {side} - {name}", body)
                sent += 1
    print(f"Alerts sent: {sent}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fx-spread-bps", type=float, default=1.5)
    ap.add_argument("--crypto-spread-bps", type=float, default=11.0)
    ap.add_argument("--source", choices=["yahoo", "oanda"], default="yahoo")
    ap.add_argument("--days", type=int, default=1100)
    ap.add_argument("--alert", help='e.g. "bull_engulf:4,morning_star:12"')
    args = ap.parse_args()
    fx_bps = args.fx_spread_bps
    fetch_fn = fetch
    if args.source == "oanda":
        import miner3
        miner3.DAYS = args.days
        fetch_fn = miner3.oanda_fetch

    if args.alert:
        run_alerts(args.alert, fetch_fn)
        return

    data = load(fetch_fn)
    if not data:
        sys.exit("No data loaded.")
    if args.source == "oanda":
        import miner3
        if miner3._spreads:
            fx_bps = float(pd.Series(miner3._spreads).median())
    spreads = {"forex": fx_bps, "crypto": args.crypto_spread_bps}
    tmin = min(dd["times"][WARMUP] for dd in data.values())
    tmax = max(dd["times"][-1] for dd in data.values())
    cutoff = tmin + (tmax - tmin) * 2 / 3
    rows = analyse(collect(data), spreads, cutoff)
    if not rows:
        print("Not enough events.")
        return

    nominal = [r for r in rows if abs(r["t_gross"]) >= 2]
    fdr = [r for r in rows if r["q"] < 0.10]
    surv = [r for r in rows if r["survivor"]]
    print("\n==== RESULTS ====")
    print(f"Source: {args.source}. Hourly candles {tmin:%Y-%m-%d} to {tmax:%Y-%m-%d}. "
          f"First two-thirds ends {cutoff:%Y-%m-%d}.")
    print(f"Costs: forex {fx_bps:.2f} bps, crypto {args.crypto_spread_bps} bps per trade.")
    print(f"Pattern tests run: {len(rows)} (pattern x market x hold time)")
    print(f"Look significant before any correction (|t| 2+): {len(nominal)}  "
          f"(about {0.05 * len(rows):.0f} expected by luck alone)")
    print(f"Still significant after false-discovery correction (q<0.10): {len(fdr)}")
    print(f"SURVIVORS (also profitable after costs in BOTH halves): {len(surv)}\n")

    cols = ["pattern", "market", "hold_h", "n", "hit", "gross_bps", "net_bps", "t_gross", "q",
            "t_train", "t_test"]
    print("Strongest patterns before costs (gross_bps is the average move in the pattern's "
          "direction):")
    show(sorted(rows, key=lambda r: -abs(r["t_gross"])), cols, 10)
    print("\nSurvivors:")
    show(sorted(surv, key=lambda r: -r["net_bps"]), cols, 10)
    print("\nHow to read this: bps are hundredths of a percent. A pattern is only worth an alert "
          "if it survives: significant after correction, profitable after costs, and positive in "
          "both halves of the data. Published studies mostly find such predictive power is too "
          "small to survive trading costs.")


if __name__ == "__main__":
    main()
