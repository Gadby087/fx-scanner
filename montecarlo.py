#!/usr/bin/env python3
"""
Monte Carlo risk check for the results saved by backtest.py (backtest_trades.csv).

It reshuffles your backtested trades thousands of times to answer: if the next batch of
trades looks like the past ones but in a different order, how bad could it get?

Usage:
  python montecarlo.py
  python montecarlo.py --setup "Trend pullback" --risk-pct 0.5 --balance 1000

Limits: it assumes future trades resemble the backtest and are independent of each other.
It cannot tell you whether a setup has a real edge, only how rough the ride could be.
"""
import argparse
import sys

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="backtest_trades.csv")
    ap.add_argument("--setup", help="only this setup (e.g. 'Asian range breakout'); default all")
    ap.add_argument("--balance", type=float, default=1000.0, help="starting balance")
    ap.add_argument("--risk-pct", type=float, default=1.0, help="percent of balance risked per trade")
    ap.add_argument("--trades", type=int, default=100, help="trades per simulated run")
    ap.add_argument("--sims", type=int, default=10000, help="number of simulated runs")
    ap.add_argument("--ruin-dd", type=float, default=30.0, help="drawdown %% counted as 'blown up'")
    args = ap.parse_args()

    try:
        t = pd.read_csv(args.file)
    except FileNotFoundError:
        sys.exit(f"{args.file} not found. Run backtest.py first.")
    if args.setup:
        t = t[t["setup"] == args.setup]
    r = t["r"].values
    if len(r) == 0:
        sys.exit("No trades to simulate.")

    rng = np.random.default_rng(42)
    draws = rng.choice(r, size=(args.sims, args.trades), replace=True)
    growth = 1 + (args.risk_pct / 100) * draws
    growth = np.clip(growth, 0.0, None)
    equity = args.balance * np.cumprod(growth, axis=1)
    peak = np.maximum.accumulate(np.concatenate(
        [np.full((args.sims, 1), args.balance), equity], axis=1), axis=1)[:, 1:]
    max_dd = ((peak - equity) / peak).max(axis=1) * 100
    final = equity[:, -1]
    pct = lambda a, q: np.percentile(a, q)

    print(f"Trades in backtest: {len(r)}  |  avg R: {r.mean():.3f}  |  win rate: {(r > 0).mean() * 100:.1f}%")
    if len(r) < 30:
        print("WARNING: fewer than 30 trades. These results are mostly noise.")
    print(f"Simulating {args.sims} runs of {args.trades} trades, risking {args.risk_pct}% per trade, "
          f"start ${args.balance:,.0f}\n")
    print(f"Final balance  5th pct: ${pct(final, 5):,.0f} | median: ${pct(final, 50):,.0f} | "
          f"95th pct: ${pct(final, 95):,.0f}")
    print(f"Chance of ending below start:        {(final < args.balance).mean() * 100:.1f}%")
    print(f"Median worst drawdown:               {pct(max_dd, 50):.1f}%")
    print(f"Worst-case (95th pct) drawdown:      {pct(max_dd, 95):.1f}%")
    print(f"Chance of a {args.ruin_dd:.0f}%+ drawdown:           {(max_dd >= args.ruin_dd).mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
