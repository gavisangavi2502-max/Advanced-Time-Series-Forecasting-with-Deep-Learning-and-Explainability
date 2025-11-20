"""Generate synthetic multivariate time-series data for forecasting experiments.

Produces a CSV with columns: series_id, time_idx, target, feat_1, feat_2, ...
Usage:
    python data_generator.py --out data/synth.csv --n-series 200 --seq-len 300
"""
import argparse
import numpy as np
import pandas as pd
import os

def generate_series(n_series=200, seq_len=300, noise=0.1, seed=42):
    rng = np.random.RandomState(seed)
    rows = []
    for sid in range(n_series):
        base = rng.uniform(0, 2*np.pi)
        trend = rng.uniform(-0.01, 0.01) * np.arange(seq_len)
        seasonal = 0.5 * np.sin(np.linspace(0, 6*np.pi, seq_len) + base)
        exog1 = rng.normal(0, 0.2, seq_len)  # exogenous noise-like
        exog2 = np.cos(np.linspace(0, 3*np.pi, seq_len) + base*0.5) * 0.3
        target = 2.0 + trend + seasonal + 0.3*exog1 + 0.2*exog2 + rng.normal(0, noise, seq_len)
        for t in range(seq_len):
            rows.append({
                "series_id": sid,
                "time_idx": t,
                "target": float(target[t]),
                "feat_exog1": float(exog1[t]),
                "feat_exog2": float(exog2[t])
            })
    df = pd.DataFrame(rows)
    return df

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/synth.csv")
    parser.add_argument("--n-series", type=int, default=200)
    parser.add_argument("--seq-len", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=0.1)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df = generate_series(n_series=args.n_series, seq_len=args.seq_len, noise=args.noise, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"Saved synthetic data to {args.out} with {args.n_series} series of length {args.seq_len}")