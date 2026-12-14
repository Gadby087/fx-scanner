#!/usr/bin/env python3
"""
Extended pattern miner: miner.py plus extra, less common, research-backed features.

Put it in the same folder as miner.py, strategies.py and forex_scanner.py.
Needs scikit-learn (pip install scikit-learn).

It runs the same honest walk-forward test as miner.py (every month predicted only by a
model trained on earlier months, costs deducted), but the models also see:

  er24, er72     Kaufman efficiency ratio: net move / total path length ("trend purity")
  vr4, vr12      Rolling variance ratios (Lo & MacKinlay 1988): above 1 means returns tend
                 to continue, below 1 means they tend to reverse
  park_ratio     Parkinson high-low volatility relative to close-to-close volatility
  gk_regime      Garman-Klass volatility, last 24 hours vs last 168 (volatility regime)
  range_rel      This candle's range vs the usual range at the same hour of the week
                 (FX volatility has strong time-of-day patterns)
  ac1, ac2       Rolling return autocorrelation at lag 1 and 2
  skew72         Rolling skewness of returns (jumpiness)
  pd_hi, pd_lo   Distance from the previous day's high and low, in ATR
  streak         Signed count of consecutive up or down candles

Compare its output with miner.py's on the same settings. If these features hold real
information, results should clearly improve. If not, they add nothing.

Usage:
  python miner2.py
  python miner2.py --horizons 2,4 --fx-spread-bps 0.8
"""
import numpy as np
import pandas as pd

import miner

EXTRA = ["er24", "er72", "vr4", "vr12", "park_ratio", "gk_regime", "range_rel", "ac1",
         "ac2", "skew72", "pd_hi", "pd_lo", "streak"]


def extra_features(df):
    c, o, h, l = df["Close"], df["Open"], df["High"], df["Low"]
    r = np.log(c / c.shift(1))
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    x = pd.DataFrame(index=df.index)

    path = c.diff().abs()
    for n in (24, 72):
        x[f"er{n}"] = (c - c.shift(n)).abs() / path.rolling(n).sum()

    lc = np.log(c)
    var1 = r.rolling(240).var()
    for q in (4, 12):
        x[f"vr{q}"] = (lc - lc.shift(q)).rolling(240).var() / (q * var1)

    park = (np.log(h / l) ** 2) / (4 * np.log(2))
    gk = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    x["park_ratio"] = np.sqrt(park.rolling(24).mean()) / r.rolling(24).std()
    x["gk_regime"] = (np.sqrt(gk.rolling(24).mean().clip(lower=0))
                      / np.sqrt(gk.rolling(168).mean().clip(lower=0)))

    rng = (h - l) / c
    how = df.index.dayofweek * 24 + df.index.hour  # hour of the week
    g = rng.groupby(how)
    prior_mean = (g.cumsum() - rng) / g.cumcount().replace(0, np.nan)
    x["range_rel"] = rng / prior_mean

    x["ac1"] = r.rolling(120).corr(r.shift(1))
    x["ac2"] = r.rolling(120).corr(r.shift(2))
    x["skew72"] = r.rolling(72).skew()

    day = df.index.normalize()
    prev_hi = pd.Series(day.map(h.groupby(day).max().shift(1)), index=df.index)
    prev_lo = pd.Series(day.map(l.groupby(day).min().shift(1)), index=df.index)
    x["pd_hi"] = (c - prev_hi) / atr
    x["pd_lo"] = (c - prev_lo) / atr

    s = np.sign(r).fillna(0)
    grp = (s != s.shift()).cumsum()
    x["streak"] = s * (s.groupby(grp).cumcount() + 1)
    x.index.name = "time"
    return x


_base_build = miner.build


def build_extended(df, name, horizon):
    base = _base_build(df, name, horizon)
    ex = extra_features(df).reset_index()
    out = base.merge(ex, on="time", how="left")
    return out.replace([np.inf, -np.inf], np.nan).dropna()


miner.build = build_extended
miner.FEATS = miner.FEATS + EXTRA

if __name__ == "__main__":
    miner.main()
