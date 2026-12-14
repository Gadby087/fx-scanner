#!/usr/bin/env python3
"""
Daily trend-following tester: the slow strategy family with the longest track record.

Put it in the same folder as forex_scanner.py (it reuses the pair lists).

It tests three standard rules on DAILY candles over all the history Yahoo has
(about 20 years for forex, about 10 for crypto), using fixed textbook settings, so there
is nothing tuned to the past:
  1. Time-series momentum   long if the 12-month return is positive, short if negative
  2. Donchian 55/20         enter on a 55-day breakout, exit on a 20-day reverse break
  3. EMA 50/200 trend       long above the 200-day average trend, short below

Each position is sized to a fixed risk (10% annual volatility per market) and the
markets are averaged into one portfolio. Costs: half a spread on every change in position,
plus a yearly "carry" drag on open positions (overnight swap or funding), which real
holding costs make unavoidable.

Usage:
  python trend_daily.py
  python trend_daily.py --crypto-spread-bps 15 --carry-drag-pct 3
"""
import argparse

import numpy as np
import pandas as pd
import yfinance as yf

from forex_scanner import CRYPTO, PAIRS

TARGET_VOL = 0.10  # per-market annual volatility target
MAX_LEVERAGE = 3.0
WARMUP_DAYS = 260
STRATS = ["Time-series momentum", "Donchian 55/20", "EMA 50/200"]


def fetch_daily(ticker):
    df = yf.download(ticker, period="max", interval="1d", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["High", "Low", "Close"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    df = df[df.index < today]  # drop today's unfinished candle
    return df if len(df) > WARMUP_DAYS + 500 else None


def position(d, strat):
    c = d["Close"]
    if strat == "Time-series momentum":
        pos = np.sign(c / c.shift(252) - 1).fillna(0)
    elif strat == "EMA 50/200":
        pos = np.sign(c.ewm(span=50, adjust=False).mean() - c.ewm(span=200, adjust=False).mean())
        pos.iloc[:200] = 0
    else:  # Donchian 55/20
        hi_in = d["High"].shift(1).rolling(55).max().values
        lo_in = d["Low"].shift(1).rolling(55).min().values
        hi_out = d["High"].shift(1).rolling(20).max().values
        lo_out = d["Low"].shift(1).rolling(20).min().values
        cv = c.values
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
        pos = pd.Series(out, index=d.index)
    return pos.fillna(0)


def strat_returns(d, pos, ppy, spread, drag):
    r = d["Close"].pct_change()
    vol = r.rolling(20).std() * np.sqrt(ppy)
    w = (TARGET_VOL / vol).clip(upper=MAX_LEVERAGE).shift(1).fillna(0)
    expo = pos.shift(1).fillna(0) * w  # decided at yesterday's close, held through today
    cost = expo.diff().abs().fillna(0) * spread / 2 + expo.abs() * drag / ppy
    ret = expo * r - cost
    ret.iloc[:WARMUP_DAYS] = np.nan
    return ret


def metrics(s, ppy):
    s = s.dropna()
    n = len(s)
    if n < 100:
        return None
    eq = (1 + s).cumprod()
    vol = s.std() * np.sqrt(ppy)
    return dict(years=n / ppy, ann_ret=100 * (eq.iloc[-1] ** (ppy / n) - 1), vol=100 * vol,
                sharpe=s.mean() * ppy / vol if vol > 0 else float("nan"),
                max_dd=100 * (eq / eq.cummax() - 1).min(),
                t=s.mean() / (s.std() / np.sqrt(n)) if s.std() > 0 else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fx-spread-bps", type=float, default=1.5)
    ap.add_argument("--crypto-spread-bps", type=float, default=11.0)
    ap.add_argument("--carry-drag-pct", type=float, default=1.5,
                    help="yearly cost of holding a position (swap/funding), percent of exposure")
    args = ap.parse_args()
    drag = args.carry_drag_pct / 100
    spreads = {"forex": args.fx_spread_bps / 10000, "crypto": args.crypto_spread_bps / 10000}
    ppy = {"forex": 260, "crypto": 365}

    data = {"forex": {}, "crypto": {}}
    for market, group in (("forex", PAIRS), ("crypto", CRYPTO)):
        for name, ticker in group.items():
            print(f"Loading {name}...", flush=True)
            d = fetch_daily(ticker)
            if d is None:
                print(f"  no data for {name}")
                continue
            data[market][name] = d

    rows = []
    for market in ("forex", "crypto"):
        if not data[market]:
            continue
        series = {}
        for strat in STRATS:
            parts = [strat_returns(d, position(d, strat), ppy[market], spreads[market], drag)
                     for d in data[market].values()]
            series[strat] = pd.concat(parts, axis=1).mean(axis=1, skipna=True)
        if market == "crypto":
            hold = pd.concat([d["Close"].pct_change().iloc[WARMUP_DAYS:]
                              for d in data[market].values()], axis=1).mean(axis=1, skipna=True)
            series["(buy and hold, for reference)"] = hold
        for strat, s in series.items():
            s = s.dropna()
            if len(s) < 300:
                continue
            cutoff = s.index[0] + (s.index[-1] - s.index[0]) * 2 / 3
            for label, part in (("all", s), ("first 2/3", s[s.index < cutoff]),
                                ("last 1/3", s[s.index >= cutoff])):
                m = metrics(part, ppy[market])
                if m:
                    rows.append(dict(market=market, strategy=strat, period=label, **m))

    if not rows:
        print("No results.")
        return
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    shown = df.rename(columns={"ann_ret": "ret%/yr", "vol": "vol%", "max_dd": "maxDD%"})
    for c in ("years", "ret%/yr", "vol%", "sharpe", "maxDD%", "t"):
        shown[c] = shown[c].round(2)

    print("\n==== RESULTS ====")
    print(f"Costs assumed: forex {args.fx_spread_bps} bps, crypto {args.crypto_spread_bps} bps, "
          f"holding drag {args.carry_drag_pct}%/yr. Positions sized to {TARGET_VOL:.0%} yearly "
          f"volatility per market.")
    print(shown.to_string(index=False))

    rules = df[~df["strategy"].str.startswith("(")]
    good = []
    for (market, strat), g in rules.groupby(["market", "strategy"]):
        p = g.set_index("period")
        if {"all", "first 2/3", "last 1/3"} <= set(p.index):
            if p.loc["first 2/3", "sharpe"] > 0 and p.loc["last 1/3", "sharpe"] > 0 \
                    and p.loc["all", "t"] >= 2:
                good.append(f"{market} / {strat}")
    print("\nRules with positive results in BOTH periods and a t-stat of 2 or more overall:")
    print("  " + (", ".join(good) if good else "none"))
    print("\nHow to read this: sharpe is return per unit of risk (0.5 is decent, above 1 is rare). "
          "t of 2 or more suggests the result is not just luck. maxDD% is the worst peak-to-trough "
          "loss, and it is usually much deeper than people expect. These are historical, "
          "pre-tax results with simplified costs. Slippage, taxes and changing markets will "
          "make real results worse.")


if __name__ == "__main__":
    main()
