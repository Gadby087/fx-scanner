#!/usr/bin/env python3
"""Bootstrap Monte Carlo simulator for setup R-multiples."""

import argparse
import numpy as np


def run_mc(r_samples: np.ndarray, sims: int = 5000, trades_per_run: int = 100, risk_pct: float = 0.01, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    draws = rng.choice(r_samples, size=(sims, trades_per_run), replace=True) * risk_pct

    # Compounding equity curve starting at 1.0
    equity = np.cumprod(1.0 + draws, axis=1)
    final_equity = equity[:, -1]
    peaks = np.maximum.accumulate(equity, axis=1)
    max_dd = np.max((peaks - equity) / np.maximum(peaks, 1e-12), axis=1)
    ruin_prob = float(np.mean(np.min(equity, axis=1) <= 0.50))

    return {
        "exp_r": float(np.mean(r_samples)),
        "median_return_pct": float((np.median(final_equity) - 1.0) * 100.0),
        "p05_return_pct": float((np.percentile(final_equity, 5) - 1.0) * 100.0),
        "median_max_dd_pct": float(np.median(max_dd) * 100.0),
        "p95_max_dd_pct": float(np.percentile(max_dd, 95) * 100.0),
        "prob_50pct_dd": ruin_prob * 100.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Monte Carlo trade sequence risk check")
    parser.add_argument("--setup", required=True, help="Setup identifier")
    parser.add_argument("--sims", type=int, default=5000, help="Number of simulated runs")
    args = parser.parse_args()

    # Replace this sample distribution with saved trade R-outcomes from backtest when available
    sample_r = np.array([-1.0] * 42 + [2.0] * 38 + [0.4] * 20, dtype=float)
    stats = run_mc(sample_r, sims=args.sims)

    print(f"Sample Expectancy : {stats['exp_r']:+.3f}R")
    print(f"Median 100-Trade  : {stats['median_return_pct']:+.2f}%")
    print(f"5th Pct (Bad Run) : {stats['p05_return_pct']:+.2f}%")
    print(f"Median Max DD     : {stats['median_max_dd_pct']:.2f}%")
    print(f"95th Pct Max DD   : {stats['p95_max_dd_pct']:.2f}%")
    print(f"Chance of >=50% DD: {stats['prob_50pct_dd']:.2f}%")


if __name__ == "__main__":
    main()
