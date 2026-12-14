#!/usr/bin/env python3
"""
Hybrid tester: does trading only when several rules AGREE give a real edge?

Put it in the same folder as strategies.py and forex_scanner.py (it reuses both).

Four rules each "vote" long (+1), short (-1) or neutral (0) on every hourly candle:
  1. Trend      EMA20 vs EMA50, in the direction of the 200 EMA
  2. Breakout   Donchian 20-in / 10-out position
  3. Momentum   sign of the last 5 days' return
  4. Strength   RSI above 55 (long) or below 45 (short)

A trade starts when the total vote reaches K in one direction:
  K=1 any one rule (the baseline)   K=2 two rules agree
  K=3 three rules agree             K=4 all four agree

If agreement really adds an edge, results should IMPROVE as K goes up. If they don't,
the hybrid idea fails, and the report will show it plainly.

Each setting is tried with several stop/target sizes, tuned on the first two-thirds of
about 2 years of hourly data and re-checked on the last third.

Usage:
  python hybrid.py
  python hybrid.py --crypto-spread-bps 15
"""
import argparse
import itertools

import numpy as np
import pandas as pd

from forex_scanner import CRYPTO, PAIRS
from strategies import (MIN_TEST, MIN_TRAIN, STOP_GRID, TARGET_GRID, WARMUP, evaluate,
                        features, fetch, show, stats)

KS = [1, 2, 3, 4]


def donchian_state(d, n_in=20, n_out=10):
    hi_in = d["High"].shift(1).rolling(n_in).max().values
    lo_in = d["Low"].shift(1).rolling(n_in).min().values
    hi_out = d["High"].shift(1).rolling(n_out).max().values
    lo_out = d["Low"].shift(1).rolling(n_out).min().values
    cv = d["Close"].values
    out = np.zeros(len(cv))
    state = 0
    for t in range(len(cv)):
        x = cv[t]
        if x > hi_in[t]:
            state = 1
        elif x < lo_in[t]:
            state = -1
        elif state == 1 and x < lo_out[t]:
            state = 0
        elif state == -1 and x > hi_out[t]:
            state = 0
        out[t] = state
    return out


def vote_score(d):
    c = d["Close"]
    trend = np.where((d["ema20"] > d["ema50"]) & (c > d["ema200"]), 1,
                     np.where((d["ema20"] < d["ema50"]) & (c < d["ema200"]), -1, 0))
    breakout = donchian_state(d)
    momentum = np.sign(c / c.shift(120) - 1).fillna(0).values
    strength = np.where(d["rsi"] > 55, 1, np.where(d["rsi"] < 45, -1, 0))
    return trend + breakout + momentum + strength


def events(score, k):
    prev = np.roll(score, 1)
    prev[0] = 0
    lg = (score >= k) & (prev < k)
    sh = (score <= -k) & (prev > -k)
    out = [(i, 1) for i in np.flatnonzero(lg) if i >= WARMUP]
    out += [(i, -1) for i in np.flatnonzero(sh) if i >= WARMUP]
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fx-spread-bps", type=float, default=1.5)
    ap.add_argument("--crypto-spread-bps", type=float, default=11.0)
    args = ap.parse_args()
    spreads = {"forex": args.fx_spread_bps / 10000, "crypto": args.crypto_spread_bps / 10000}

    data = {}
    instruments = [(k, v, "crypto") for k, v in CRYPTO.items()] + \
                  [(k, v, "forex") for k, v in PAIRS.items()]
    for name, ticker, market in instruments:
        print(f"Loading {name}...", flush=True)
        df = fetch(ticker)
        if df is None:
            print(f"  no data for {name}")
            continue
        d = features(df)
        score = vote_score(d)
        data[name] = dict(market=market, times=d.index, o=d["Open"].values, h=d["High"].values,
                          l=d["Low"].values, c=d["Close"].values, atr=d["atr"].values,
                          sigs={f"K={k}": events(score, k) for k in KS})
    if not data:
        print("No data loaded.")
        return

    tmin = min(dd["times"][WARMUP] for dd in data.values())
    tmax = max(dd["times"][-1] for dd in data.values())
    cutoff = tmin + (tmax - tmin) * 2 / 3

    rows = []
    for k in KS:
        for market in ("forex", "crypto"):
            for tm, sm in itertools.product(TARGET_GRID, STOP_GRID):
                trades = evaluate(data, f"K={k}", market, tm, sm, spreads)
                train = [r for t, r in trades if t < cutoff]
                test = [r for t, r in trades if t >= cutoff]
                n1, w1, a1, _ = stats(train)
                n2, w2, a2, t2 = stats(test)
                rows.append(dict(K=k, market=market, target=tm, stop=sm, n_train=n1,
                                 win_train=w1, avgR_train=a1, n_test=n2, win_test=w2,
                                 avgR_test=a2, t_test=t2))

    eligible = [r for r in rows if r["n_train"] >= MIN_TRAIN and r["n_test"] >= MIN_TEST]
    pos_train = [r for r in eligible if r["avgR_train"] > 0]
    held = [r for r in pos_train if r["avgR_test"] > 0]
    strong = [r for r in held if r["t_test"] >= 2]

    print("\n==== RESULTS ====")
    print(f"Data: hourly, {tmin:%Y-%m-%d} to {tmax:%Y-%m-%d}; tuned until {cutoff:%Y-%m-%d}, "
          f"tested after.")
    print(f"Costs assumed: forex {args.fx_spread_bps} bps, crypto {args.crypto_spread_bps} bps.")
    print(f"Settings tested: {len(rows)} | with enough trades: {len(eligible)}")
    print(f"Profitable in tuning: {len(pos_train)} | still profitable in test: {len(held)} | "
          f"convincing (t-stat 2+): {len(strong)}")
    print(f"By luck alone, expect about {0.025 * len(eligible):.0f} to look convincing.\n")

    print("Does agreement help? Average test-period result per trade (R) by K "
          "(it should rise with K if it does):")
    summary = []
    for k in KS:
        for market in ("forex", "crypto"):
            g = [r for r in eligible if r["K"] == k and r["market"] == market]
            if g:
                summary.append(dict(K=k, market=market, settings=len(g),
                                    pct_positive_test=100 * np.mean([r["avgR_test"] > 0 for r in g]),
                                    mean_avgR_test=np.mean([r["avgR_test"] for r in g]),
                                    mean_trades_test=np.mean([r["n_test"] for r in g])))
    show(summary, ["K", "market", "settings", "pct_positive_test", "mean_avgR_test",
                   "mean_trades_test"], 8)

    cols = ["K", "market", "target", "stop", "n_train", "avgR_train", "n_test", "win_test",
            "avgR_test", "t_test"]
    print("\nSettings that held up in the test period (best t-stat first):")
    show(sorted(held, key=lambda r: -r["t_test"]), cols, 10)

    print("\nFair check: for each K and market, the setting that looked best in tuning, "
          "and how it did on the test period:")
    picks = []
    for k in KS:
        for market in ("forex", "crypto"):
            cand = [r for r in eligible if r["K"] == k and r["market"] == market]
            if cand:
                picks.append(max(cand, key=lambda r: r["avgR_train"]))
    show(picks, cols, 8)
    print("\nHow to read this: avgR is the average result per trade in R (1R = amount risked). "
          "Fewer trades at higher K means less evidence, so a high K needs a clearly positive "
          "avgR_test AND a t_test of 2 or more. Anything else is not a strategy.")


if __name__ == "__main__":
    main()
