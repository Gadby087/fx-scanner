#!/usr/bin/env python3
"""
Strategy library tester: well-known public trading rules, tested honestly.

Put it in the same folder as forex_scanner.py (it reuses the pair lists).

It tests four classic rules on about 2 years of hourly candles, with realistic costs:
  1. Donchian 20 breakout     (breakout rule made famous by the "Turtle" traders)
  2. EMA 20/50 cross          (trend following, only in the direction of the 200 EMA)
  3. Bollinger reversion      (fade stretched prices, with an RSI filter)
  4. London open-range break  (trade the break of the 07:00 UTC hourly candle)

Each is re-traded with many stop and target sizes. Settings are tuned on the first
two-thirds of the data and re-checked on the last third, which the tuning never saw.

Usage:
  python strategies.py
  python strategies.py --fx-spread-bps 2 --crypto-spread-bps 15
"""
import argparse
import itertools
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf

from forex_scanner import CRYPTO, PAIRS

WARMUP = 220
MAX_BARS = 48  # a trade not resolved within 48 hours exits at the close
TARGET_GRID = [1.0, 1.5, 2.0, 3.0]  # profit target, as a multiple of the stop distance
STOP_GRID = [1.0, 1.5, 2.0, 3.0]    # stop distance, in multiples of ATR(14)
MIN_TRAIN = 100
MIN_TEST = 30
STRATS = [
    "Donchian 20 breakout",
    "EMA 20/50 cross",
    "Bollinger reversion",
    "London open-range break",
]


def fetch(ticker):
    end = datetime.now(timezone.utc) + timedelta(days=1)
    start = end - timedelta(days=722)  # Yahoo allows about 730 days of hourly data
    df = yf.download(ticker, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"),
                     interval="1h", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    df = df.iloc[:-1]  # drop the still-forming candle
    return df if len(df) > WARMUP + 500 else None


def features(df):
    d = df.copy()
    c = d["Close"]
    prev = c.shift(1)
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - prev).abs(), (d["Low"] - prev).abs()],
                   axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    for n in (20, 50, 200):
        d[f"ema{n}"] = c.ewm(span=n, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, 1e-12))
    d["hh20"] = d["High"].shift(1).rolling(20).max()
    d["ll20"] = d["Low"].shift(1).rolling(20).min()
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    d["bb_up"], d["bb_lo"] = mid + 2 * sd, mid - 2 * sd
    d["hour"] = d.index.hour
    day = d.index.normalize()
    d["orb_hi"] = d["High"].where(d["hour"] == 7).groupby(day).transform("max")
    d["orb_lo"] = d["Low"].where(d["hour"] == 7).groupby(day).transform("min")
    return d


def signals(d, strat):
    c = d["Close"]
    p = c.shift(1)
    if strat == "Donchian 20 breakout":
        lg = (c > d["hh20"]) & (p <= d["hh20"].shift(1))
        sh = (c < d["ll20"]) & (p >= d["ll20"].shift(1))
    elif strat == "EMA 20/50 cross":
        lg = (d["ema20"] > d["ema50"]) & (d["ema20"].shift(1) <= d["ema50"].shift(1)) & (c > d["ema200"])
        sh = (d["ema20"] < d["ema50"]) & (d["ema20"].shift(1) >= d["ema50"].shift(1)) & (c < d["ema200"])
    elif strat == "Bollinger reversion":
        lg = (c < d["bb_lo"]) & (d["rsi"] < 30) & (p >= d["bb_lo"].shift(1))
        sh = (c > d["bb_up"]) & (d["rsi"] > 70) & (p <= d["bb_up"].shift(1))
    else:  # London open-range break
        win = d["hour"].between(8, 11)
        lg = win & (c > d["orb_hi"]) & (p <= d["orb_hi"])
        sh = win & (c < d["orb_lo"]) & (p >= d["orb_lo"])
    out = [(i, 1) for i in np.flatnonzero(lg.fillna(False).values) if i >= WARMUP]
    out += [(i, -1) for i in np.flatnonzero(sh.fillna(False).values) if i >= WARMUP]
    return sorted(out)


def sim(o, h, l, c, atr, i, side, tmult, smult, spread):
    j0 = i + 1
    if j0 >= len(o):
        return None
    risk = atr[i] * smult
    if not risk > 0:
        return None
    e = o[j0]
    long = side == 1
    stop = e - risk if long else e + risk
    target = e + risk * tmult if long else e - risk * tmult
    cost = e * spread / risk
    end = min(j0 + MAX_BARS, len(o))
    for j in range(j0, end):
        hit_stop = l[j] <= stop if long else h[j] >= stop
        hit_tgt = h[j] >= target if long else l[j] <= target
        if hit_stop:  # conservative: stop wins ties
            return -1.0 - cost, j
        if hit_tgt:
            return tmult - cost, j
    last = end - 1
    r = (c[last] - e) / risk if long else (e - c[last]) / risk
    return r - cost, last


def evaluate(data, strat, market, tmult, smult, spreads):
    out = []
    for dd in data.values():
        if dd["market"] != market:
            continue
        busy = -1
        for i, side in dd["sigs"][strat]:
            if i <= busy:
                continue
            res = sim(dd["o"], dd["h"], dd["l"], dd["c"], dd["atr"], i, side,
                      tmult, smult, spreads[market])
            if res is None:
                continue
            r, ex = res
            busy = ex
            out.append((dd["times"][i], r))
    return out


def stats(rs):
    if not rs:
        return 0, float("nan"), float("nan"), float("nan")
    a = np.array(rs)
    n = len(a)
    t = a.mean() / (a.std(ddof=1) / np.sqrt(n)) if n > 2 and a.std(ddof=1) > 0 else float("nan")
    return n, 100 * (a > 0).mean(), a.mean(), t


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


def search(data, spreads, cutoff):
    rows = []
    for strat in STRATS:
        for market in ("forex", "crypto"):
            for tm, sm in itertools.product(TARGET_GRID, STOP_GRID):
                trades = evaluate(data, strat, market, tm, sm, spreads)
                train = [r for t, r in trades if t < cutoff]
                test = [r for t, r in trades if t >= cutoff]
                n1, w1, a1, _ = stats(train)
                n2, w2, a2, t2 = stats(test)
                rows.append(dict(strategy=strat, market=market, target=tm, stop=sm,
                                 n_train=n1, win_train=w1, avgR_train=a1,
                                 n_test=n2, win_test=w2, avgR_test=a2, t_test=t2))
    return rows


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
        data[name] = dict(market=market, times=d.index, o=d["Open"].values, h=d["High"].values,
                          l=d["Low"].values, c=d["Close"].values, atr=d["atr"].values,
                          sigs={s: signals(d, s) for s in STRATS})
    if not data:
        print("No data loaded.")
        return

    tmin = min(dd["times"][WARMUP] for dd in data.values())
    tmax = max(dd["times"][-1] for dd in data.values())
    cutoff = tmin + (tmax - tmin) * 2 / 3
    rows = search(data, spreads, cutoff)
    eligible = [r for r in rows if r["n_train"] >= MIN_TRAIN and r["n_test"] >= MIN_TEST]
    pos_train = [r for r in eligible if r["avgR_train"] > 0]
    held = [r for r in pos_train if r["avgR_test"] > 0]
    strong = [r for r in held if r["t_test"] >= 2]

    print("\n==== RESULTS ====")
    print(f"Data: hourly candles, {tmin:%Y-%m-%d} to {tmax:%Y-%m-%d}; tuned until {cutoff:%Y-%m-%d}, "
          f"tested after.")
    print(f"Costs assumed: forex {args.fx_spread_bps} bps, crypto {args.crypto_spread_bps} bps.")
    print(f"Settings tested: {len(rows)} | with enough trades: {len(eligible)}")
    print(f"Profitable in the tuning period: {len(pos_train)}")
    print(f"...and still profitable in the untouched test period: {len(held)}")
    print(f"...and statistically convincing there (t-stat 2 or more): {len(strong)}")
    print(f"By luck alone, expect about {0.025 * len(eligible):.0f} of the {len(eligible)} "
          f"to look convincing.\n")

    cols = ["strategy", "market", "target", "stop", "n_train", "avgR_train",
            "n_test", "win_test", "avgR_test", "t_test"]
    print("Settings that held up in the test period (best t-stat first):")
    show(sorted(held, key=lambda r: -r["t_test"]), cols, 10)

    print("\nFair check: for each strategy and market, the setting that looked best in the "
          "tuning period, and how it did on the test period:")
    picks = []
    for strat in STRATS:
        for market in ("forex", "crypto"):
            cand = [r for r in eligible if r["strategy"] == strat and r["market"] == market]
            if cand:
                picks.append(max(cand, key=lambda r: r["avgR_train"]))
    show(picks, cols, 8)
    print("\nHow to read this: avgR is the average result per trade in R (1R = amount risked). "
          "Anything that is not clearly positive in the TEST columns is not a strategy. "
          "A setting that holds up is a CANDIDATE to paper trade, not a proven winner.")


if __name__ == "__main__":
    main()
