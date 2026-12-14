#!/usr/bin/env python3
"""
Pattern miner: lets machine learning search for an edge, and checks it honestly.

Put it in the same folder as strategies.py and forex_scanner.py (it reuses both).
Needs scikit-learn (pip install scikit-learn).

Instead of fixed rules, two models look at ~20 features of each hourly candle (recent
returns, distance from moving averages, volatility, RSI, candle shape, hour of day...)
and predict whether price will be higher a few hours later.

The honesty part: WALK-FORWARD testing. Each month is predicted by a model trained only
on earlier data, then the model is retrained and the next month is predicted. Every
result below comes from months the model had never seen. Trading costs are deducted.

How to read it: "gross" is the average result per trade before costs, "net" is after.
If gross is positive but net is negative, there is a faint pattern that costs eat.

Usage:
  python miner.py
  python miner.py --horizons 4 --crypto-spread-bps 15
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forex_scanner import CRYPTO, PAIRS
from strategies import WARMUP, features, fetch

MARGINS = [0.0, 0.02, 0.04, 0.06]  # how far from 50/50 the model must be before it trades
MIN_TRAIN_MONTHS = 8
FEATS = ["ret1", "ret2", "ret4", "ret8", "ret24", "ret72", "rsi", "dist20", "dist50",
         "dist200", "vol", "volchg", "bbz", "pos20", "body", "wick_up", "wick_dn",
         "hsin", "hcos", "dow"]


def build(df, name, horizon):
    d = features(df)
    c, o, atr = d["Close"], d["Open"], d["atr"]
    x = pd.DataFrame(index=d.index)
    for n in (1, 2, 4, 8, 24, 72):
        x[f"ret{n}"] = (c - c.shift(n)) / atr
    x["rsi"] = d["rsi"]
    for n in (20, 50, 200):
        x[f"dist{n}"] = (c - d[f"ema{n}"]) / atr
    x["vol"] = atr / c
    x["volchg"] = atr / atr.shift(24)
    x["bbz"] = (c - c.rolling(20).mean()) / c.rolling(20).std()
    lo, hi = d["Low"].rolling(20).min(), d["High"].rolling(20).max()
    x["pos20"] = (c - lo) / (hi - lo)
    x["body"] = (c - o) / atr
    x["wick_up"] = (d["High"] - np.maximum(o, c)) / atr
    x["wick_dn"] = (np.minimum(o, c) - d["Low"]) / atr
    x["hsin"] = np.sin(2 * np.pi * d["hour"] / 24)
    x["hcos"] = np.cos(2 * np.pi * d["hour"] / 24)
    x["dow"] = d.index.dayofweek
    # trade: enter at the next candle's open, exit at the close `horizon` candles later
    x["fwd"] = (c.shift(-horizon) / o.shift(-1) - 1) * 10000  # in basis points
    x["k"] = np.arange(len(x))
    x["inst"] = name
    x = x.iloc[WARMUP:].replace([np.inf, -np.inf], np.nan).dropna()
    x.index.name = "time"
    return x.reset_index()


def make_model(kind):
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300))
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100,
                                          min_samples_leaf=200, random_state=0)


def walk_forward(df, kind, horizon):
    month = df["time"].dt.strftime("%Y-%m").values
    months = sorted(set(month))
    X = df[FEATS].values
    fwd = df["fwd"].values
    y = (fwd > 0).astype(int)
    non_overlap = (df["k"].values % horizon) == 0
    t = df["time"]
    out = {m: [] for m in MARGINS}
    for m in months[MIN_TRAIN_MONTHS:]:
        start = pd.Timestamp(m + "-01", tz="UTC")
        train = (t < start - pd.Timedelta(hours=horizon)).values  # purge overlapping rows
        test = (month == m) & non_overlap
        if test.sum() < 20 or train.sum() < 5000:
            continue
        model = make_model(kind)
        model.fit(X[train], y[train])
        p = model.predict_proba(X[test])[:, 1]
        f = fwd[test]
        for mg in MARGINS:
            pos = np.where(p > 0.5 + mg, 1, np.where(p < 0.5 - mg, -1, 0))
            sel = pos != 0
            if sel.any():
                out[mg].append((m, pos[sel] * f[sel]))
    return out


def summarize(out, spread_bps):
    rows = []
    for mg, parts in out.items():
        if not parts:
            continue
        gross = np.concatenate([g for _, g in parts])
        n = len(gross)
        if n < 100:
            continue
        net = gross - spread_bps

        def tstat(a):
            return a.mean() / (a.std(ddof=1) / np.sqrt(len(a))) if a.std(ddof=1) > 0 else float("nan")

        month_net = [np.mean(g - spread_bps) for _, g in parts]
        rows.append(dict(margin=mg, n=n, hit=100 * (gross > 0).mean(), gross_bps=gross.mean(),
                         net_bps=net.mean(), t_gross=tstat(gross), t_net=tstat(net),
                         months_pos=f"{sum(x > 0 for x in month_net)}/{len(month_net)}"))
    return rows


def show(rows, cols, n):
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    if not rows:
        print("  (none)")
        return
    df = pd.DataFrame(rows)[cols].head(n).copy()
    for c in df.columns:
        if df[c].dtype == float:
            df[c] = df[c].round(2)
    print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fx-spread-bps", type=float, default=1.5)
    ap.add_argument("--crypto-spread-bps", type=float, default=11.0)
    ap.add_argument("--horizons", default="2,4,12", help="hours to hold each trade, comma list")
    args = ap.parse_args()
    spreads = {"forex": args.fx_spread_bps, "crypto": args.crypto_spread_bps}
    horizons = [int(h) for h in args.horizons.split(",")]

    raw = {"forex": {}, "crypto": {}}
    for market, group in (("forex", PAIRS), ("crypto", CRYPTO)):
        for name, ticker in group.items():
            print(f"Loading {name}...", flush=True)
            df = fetch(ticker)
            if df is None:
                print(f"  no data for {name}")
                continue
            raw[market][name] = df

    rows = []
    span = None
    for horizon in horizons:
        for market in ("forex", "crypto"):
            if not raw[market]:
                continue
            data = pd.concat([build(df, n, horizon) for n, df in raw[market].items()])
            data = data.sort_values("time").reset_index(drop=True)
            span = (data["time"].min(), data["time"].max())
            for kind in ("logistic", "boosted trees"):
                print(f"Testing {kind} / {market} / hold {horizon}h...", flush=True)
                out = walk_forward(data, "logistic" if kind == "logistic" else "gbm", horizon)
                for r in summarize(out, spreads[market]):
                    rows.append(dict(model=kind, market=market, hold_h=horizon, **r))

    if not rows:
        print("No results.")
        return
    sig_gross = [r for r in rows if r["gross_bps"] > 0 and r["t_gross"] >= 2]
    sig_net = [r for r in rows if r["net_bps"] > 0 and r["t_net"] >= 2]
    print("\n==== RESULTS ====")
    print(f"Hourly data {span[0]:%Y-%m-%d} to {span[1]:%Y-%m-%d}. Walk-forward: every month is "
          f"predicted by a model trained only on earlier months.")
    print(f"Costs: forex {args.fx_spread_bps} bps, crypto {args.crypto_spread_bps} bps per trade.")
    print(f"Settings tested: {len(rows)} (models x markets x hold times x confidence levels)")
    print(f"Show a pattern BEFORE costs (gross positive, t-stat 2+): {len(sig_gross)}")
    print(f"Still profitable AFTER costs (net positive, t-stat 2+): {len(sig_net)}")
    print(f"By luck alone, expect about {0.025 * len(rows):.0f} of each to look convincing.\n")

    cols = ["model", "market", "hold_h", "margin", "n", "hit", "gross_bps", "net_bps",
            "t_gross", "t_net", "months_pos"]
    print("Best settings after costs (by t-stat):")
    show(sorted(rows, key=lambda r: -r["t_net"]), cols, 8)
    print("\nBest settings before costs (is there any pattern at all?):")
    show(sorted(rows, key=lambda r: -r["t_gross"]), cols, 6)
    print("\nHow to read this: bps = hundredths of a percent per trade. A real edge needs net_bps "
          "clearly above 0, t_net of 2 or more, and most months positive (months_pos). The "
          "t-stats are optimistic because markets move together, so be skeptical of anything "
          "borderline. Passing is a CANDIDATE for paper trading, never a promise.")


if __name__ == "__main__":
    main()
