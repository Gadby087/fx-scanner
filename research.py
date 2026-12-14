#!/usr/bin/env python3
"""
Research tool: searches for setup settings with a win rate of 50%+ that ALSO make money
after costs, and checks them on data they were not tuned on.

Put it in the same folder as forex_scanner.py and backtest.py.

What it does:
  1. Collects every signal from the scanner's three setups over ~60 days of 15m candles.
  2. Re-trades those signals with many target sizes, stop sizes, sessions and markets.
  3. Tunes on the first two-thirds of the period ("train"), then re-checks the last
     third ("test"), which the tuning never saw.

Why the split matters: try enough settings and some will look great by pure luck.
Only results that survive the test period are worth a second look.

Usage:
  python research.py
  python research.py --fx-spread-bps 2 --crypto-spread-bps 8
"""
import argparse
import itertools

import numpy as np

from backtest import GROUP, WARMUP, fetch_history, simulate
from forex_scanner import CRYPTO, PAIRS, session_breakout, sr_rejection, trend_pullback

TARGET_GRID = [0.5, 0.75, 1.0, 1.5, 2.0]  # profit target, as a multiple of the stop distance
STOP_GRID = [0.75, 1.0, 1.5, 2.0]         # stop distance, as a multiple of the scanner's stop
SESSIONS = {
    "all hours": (0, 24),
    "Asian 00-07": (0, 7),
    "London 07-13": (7, 13),
    "New York 13-21": (13, 21),
}
SETUPS = ["Trend pullback", "Asian range breakout", "S/R rejection"]
MIN_TRAIN = 100
MIN_TEST = 30


def collect_signals(df, name, market):
    sigs = []
    for i in range(WARMUP, len(df) - 1):
        window = df.iloc[: i + 1]
        found = trend_pullback(window) + session_breakout(window) + sr_rejection(window)
        for s in found:
            sigs.append(dict(inst=name, market=market, i=i, time=df.index[i],
                             hour=df.index[i].hour, setup=GROUP[s["setup"]],
                             side=s["side"], entry=s["entry"], stop=s["stop"]))
    return sigs


def run_config(sigs, arrays, spreads, target_mult, stop_mult):
    busy = {}
    out = []
    for s in sigs:  # sorted by instrument, then candle
        if s["i"] <= busy.get(s["inst"], -1):
            continue
        o, h, l, c = arrays[s["inst"]]
        risk = abs(s["entry"] - s["stop"]) * stop_mult
        if risk <= 0:
            continue
        long = s["side"] == "LONG"
        e = s["entry"]
        sig = dict(side=s["side"], entry=e,
                   stop=e - risk if long else e + risk,
                   target=e + risk * target_mult if long else e - risk * target_mult)
        res = simulate(o, h, l, c, s["i"], sig, spreads[s["market"]])
        if res is None:
            continue
        r, exit_i = res
        busy[s["inst"]] = exit_i
        out.append((s["time"], r))
    return out


def stats(rs):
    if not rs:
        return 0, float("nan"), float("nan")
    a = np.array(rs)
    return len(a), 100 * (a > 0).mean(), a.mean()


def search(all_sigs, arrays, spreads):
    times = [s["time"] for s in all_sigs]
    tmin, tmax = min(times), max(times)
    cutoff = tmin + (tmax - tmin) * 2 / 3
    rows = []
    tested = 0
    for market in ("forex", "crypto"):
        for setup in SETUPS:
            for sess, (h0, h1) in SESSIONS.items():
                sub = [s for s in all_sigs
                       if s["market"] == market and s["setup"] == setup and h0 <= s["hour"] < h1]
                if len(sub) < 50:
                    continue
                for tm, sm in itertools.product(TARGET_GRID, STOP_GRID):
                    tested += 1
                    trades = run_config(sub, arrays, spreads, tm, sm)
                    train = [r for t, r in trades if t < cutoff]
                    test = [r for t, r in trades if t >= cutoff]
                    n1, w1, a1 = stats(train)
                    n2, w2, a2 = stats(test)
                    rows.append(dict(market=market, setup=setup, session=sess, target=tm,
                                     stop=sm, n_train=n1, win_train=w1, avgR_train=a1,
                                     n_test=n2, win_test=w2, avgR_test=a2))
    return rows, tested, cutoff


def show(rows, cols, n):
    import pandas as pd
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
    ap.add_argument("--crypto-spread-bps", type=float, default=5.0)
    args = ap.parse_args()
    spreads = {"forex": args.fx_spread_bps / 10000, "crypto": args.crypto_spread_bps / 10000}

    instruments = [(k, v, "crypto") for k, v in CRYPTO.items()] + \
                  [(k, v, "forex") for k, v in PAIRS.items()]
    arrays, all_sigs = {}, []
    for name, ticker, market in instruments:
        print(f"Collecting signals: {name}...", flush=True)
        df = fetch_history(ticker)
        if df is None:
            print(f"  no data for {name}")
            continue
        arrays[name] = tuple(df[c].values for c in ("Open", "High", "Low", "Close"))
        all_sigs += collect_signals(df, name, market)
    if not all_sigs:
        print("No signals collected.")
        return
    all_sigs.sort(key=lambda s: (s["inst"], s["i"]))

    rows, tested, cutoff = search(all_sigs, arrays, spreads)
    eligible = [r for r in rows if r["n_train"] >= MIN_TRAIN and r["n_test"] >= MIN_TEST]
    good_train = [r for r in eligible if r["avgR_train"] > 0]
    held = [r for r in good_train if r["avgR_test"] > 0]
    held50 = [r for r in held if r["win_test"] >= 50]

    print("\n==== RESULTS ====")
    print(f"Settings tested: {tested} | with enough trades: {len(eligible)}")
    print(f"Profitable in the tuning period: {len(good_train)}")
    print(f"...and still profitable in the untouched test period: {len(held)}")
    print(f"...and also winning 50%+ of trades in the test period: {len(held50)}")
    print(f"(Train period ends {cutoff:%Y-%m-%d}; the rest is the test period.)")
    print("A target of T times the stop needs a win rate of about 1/(1+T) just to break even,"
          " before costs.\n")

    cols = ["market", "setup", "session", "target", "stop", "n_train", "win_train",
            "avgR_train", "n_test", "win_test", "avgR_test"]
    print("Best settings that held up in the test period (win rate 50%+ first):")
    show(sorted(held50, key=lambda r: -r["avgR_test"]), cols, 10)
    print("\nOther settings that held up in the test period:")
    others = [r for r in held if r not in held50]
    show(sorted(others, key=lambda r: -r["avgR_test"]), cols, 10)
    print("\nHighest test win rates, and what they earned (shows the win-rate trap):")
    by_win = sorted([r for r in eligible if r["win_test"] == r["win_test"]],
                    key=lambda r: -r["win_test"])
    show(by_win, cols, 8)

    print("\nHow to read this: a setting that held up is a CANDIDATE, not a winner. "
          "60 days is short, and we tried many settings. Paper trade candidates before "
          "risking money. If the lists above are empty, nothing tested here works.")


if __name__ == "__main__":
    main()
