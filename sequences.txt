#!/usr/bin/env python3
"""
Candle-sequence miner: does ANY group of candles lead price one way "most times"?

Put it in the same folder as strategies.py and forex_scanner.py.

Instead of textbook patterns, this looks at every possible group of 2, 3 and 4 candles.
Each candle is labelled by its body size relative to recent volatility:
BigDown, Down, Flat, Up, BigUp. That gives 25 + 125 + 625 possible groups.

How it avoids fooling itself:
  1. TRAIN: on the first two-thirds of the data it picks, for each market, group size and
     holding time, the 10 groups whose later price moves look most one-sided.
  2. TEST: it then checks only those picks on the last third, which it has never seen,
     after trading costs. A group that only looked good by luck falls apart here.
  3. A pick only counts as strong if it clears a strict bar (t-stat 3.5+), because many
     groups were searched.

The key number is hit_test: how often price actually moved in the predicted direction on
unseen data.

Usage:
  python sequences.py
  python sequences.py --source oanda --days 1800
"""
import argparse
import sys

import numpy as np
import pandas as pd

from forex_scanner import CRYPTO, PAIRS
from strategies import WARMUP, features, fetch

NAMES = ["BigDown", "Down", "Flat", "Up", "BigUp"]
KS = [2, 3, 4]
HORIZONS = [1, 4]
PICKS = 10
MIN_TRAIN = 100
MIN_TEST = 30


def classify(d):
    z = ((d["Close"] - d["Open"]) / d["atr"]).values
    return np.select([z < -0.8, z < -0.2, z <= 0.2, z <= 0.8], [0, 1, 2, 3], default=4)


def codes(cls, k):
    n = len(cls)
    code = np.zeros(n, dtype=np.int64)
    for j in range(k):
        shifted = np.roll(cls, k - 1 - j)
        code = code * 5 + shifted
    return code


def decode(code, k):
    parts = []
    for _ in range(k):
        parts.append(NAMES[code % 5])
        code //= 5
    return " > ".join(reversed(parts))


def tstat(a):
    n = len(a)
    sd = a.std(ddof=1) if n > 2 else 0
    return a.mean() / (sd / np.sqrt(n)) if sd > 0 else float("nan")


def build(fetch_fn):
    buckets = {}
    instruments = [(k, v, "crypto") for k, v in CRYPTO.items()] + \
                  [(k, v, "forex") for k, v in PAIRS.items()]
    first = last = None
    for name, ticker, market in instruments:
        print(f"Loading {name}...", flush=True)
        df = fetch_fn(ticker)
        if df is None:
            print(f"  no data for {name}")
            continue
        d = features(df)
        cls = classify(d)
        o, c = d["Open"].values, d["Close"].values
        n = len(c)
        times = d.index
        tnaive = times.tz_convert("UTC").tz_localize(None)
        t0, t1 = times[WARMUP], times[-1]
        first = t0 if first is None else min(first, t0)
        last = t1 if last is None else max(last, t1)
        for H in HORIZONS:
            fwd = np.full(n, np.nan)
            fwd[: n - H] = (c[H:] / o[1: n - H + 1] - 1) * 1e4
            ok = ~np.isnan(fwd)
            ok[:WARMUP] = False
            ok &= (np.arange(n) % H == 0)  # spaced out, so trades do not overlap
            for k in KS:
                code = codes(cls, k)
                b = buckets.setdefault((market, H, k), dict(code=[], f=[], t=[]))
                b["code"].append(code[ok])
                b["f"].append(fwd[ok])
                b["t"].append(tnaive[ok].values)
    return buckets, first, last


def analyse(buckets, spreads, cutoff):
    rows = []
    cutoff = np.datetime64(cutoff.tz_convert("UTC").tz_localize(None))
    for (market, H, k), b in buckets.items():
        code = np.concatenate(b["code"])
        f = np.concatenate(b["f"])
        t = np.concatenate(b["t"])
        train = t < cutoff
        tr = pd.DataFrame({"code": code[train], "f": f[train]})
        g = tr.groupby("code")["f"].agg(["count", "mean", "std"])
        g = g[(g["count"] >= MIN_TRAIN) & (g["std"] > 0)]
        if g.empty:
            continue
        g["t"] = g["mean"] / (g["std"] / np.sqrt(g["count"]))
        g["hit_up"] = tr.groupby("code")["f"].apply(lambda s: (s > 0).mean()).reindex(g.index)
        top = g.reindex(g["t"].abs().sort_values(ascending=False).index).head(PICKS)
        for cd, row in top.iterrows():
            side = 1 if row["mean"] > 0 else -1
            m = (~train) & (code == cd)
            r = side * f[m]
            if len(r) < MIN_TEST:
                continue
            net = r - spreads[market]
            rows.append(dict(market=market, hold_h=H, group=decode(int(cd), k),
                             side="LONG" if side == 1 else "SHORT",
                             n_train=int(row["count"]),
                             hit_train=100 * (row["hit_up"] if side == 1 else 1 - row["hit_up"]),
                             n_test=len(r), hit_test=100 * (r > 0).mean(),
                             gross_test=r.mean(), net_test=net.mean(), t_net=tstat(net)))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fx-spread-bps", type=float, default=1.5)
    ap.add_argument("--crypto-spread-bps", type=float, default=11.0)
    ap.add_argument("--source", choices=["yahoo", "oanda"], default="yahoo")
    ap.add_argument("--days", type=int, default=1100)
    args = ap.parse_args()
    fx_bps = args.fx_spread_bps
    fetch_fn = fetch
    if args.source == "oanda":
        import miner3
        miner3.DAYS = args.days
        fetch_fn = miner3.oanda_fetch

    buckets, first, last = build(fetch_fn)
    if not buckets:
        sys.exit("No data loaded.")
    if args.source == "oanda":
        import miner3
        if miner3._spreads:
            fx_bps = float(pd.Series(miner3._spreads).median())
    spreads = {"forex": fx_bps, "crypto": args.crypto_spread_bps}
    cutoff = first + (last - first) * 2 / 3
    rows = analyse(buckets, spreads, cutoff)
    if not rows:
        print("Not enough events.")
        return

    nominal = [r for r in rows if r["t_net"] >= 2 and r["net_test"] > 0]
    strong = [r for r in rows if r["t_net"] >= 3.5 and r["net_test"] > 0]
    print("\n==== RESULTS ====")
    print(f"Source: {args.source}. Hourly candles {first:%Y-%m-%d} to {last:%Y-%m-%d}. "
          f"Picked on data up to {cutoff:%Y-%m-%d}, tested after.")
    print(f"Costs: forex {fx_bps:.2f} bps, crypto {args.crypto_spread_bps} bps per trade.")
    print(f"Candle groups picked on the training data: {len(rows)}")
    print(f"Average hit rate on training data: {np.mean([r['hit_train'] for r in rows]):.1f}%  |  "
          f"on unseen test data: {np.mean([r['hit_test'] for r in rows]):.1f}%")
    print(f"Best hit rate on unseen data (30+ cases): {max(r['hit_test'] for r in rows):.1f}%")
    print(f"Profitable after costs on unseen data (t-stat 2+): {len(nominal)} "
          f"(about {0.025 * len(rows):.0f} expected by luck)")
    print(f"STRONG (t-stat 3.5+ after costs): {len(strong)}\n")

    cols = ["market", "hold_h", "group", "side", "n_train", "hit_train", "n_test", "hit_test",
            "gross_test", "net_test", "t_net"]
    print("Picks with the best results on unseen data:")
    show(sorted(rows, key=lambda r: -r["t_net"]), cols, 8)
    print("\nHighest hit rates on unseen data:")
    show(sorted(rows, key=lambda r: -r["hit_test"]), cols, 6)
    print("\nHow to read this: hit is how often price moved the predicted way. If hit_train is "
          "much higher than hit_test, the pattern was luck. Even a high hit rate loses money "
          "if the average win is smaller than the average loss plus costs (see net_test).")


if __name__ == "__main__":
    main()
