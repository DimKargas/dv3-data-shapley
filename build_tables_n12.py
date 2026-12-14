"""Exact Shapley ground truth on n = 12 for every (dataset, noise rate, draw).

Each job trains logistic regression on all 4,096 subsets and saves the full utility table,
the exact values, the flipped-label mask and the measured cost. Cached: existing files
are skipped.

Note: with n = 12, 5% and 10% noise both mean 1 flipped label (20% -> 2), so we run
rates 0.1 and 0.2 only.

Usage: python build_tables_n12.py --draws 10 --jobs 8
"""
import argparse
import os
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from dv_common import DATASETS, Utility, inject_noise, make_splits, sample_train
from exact_shapley import exact_shapley

OUT = Path(__file__).parent / "results" / "n12" / "tables"
N = 12
RATES = [0.1, 0.2]


def table_path(ds, rate, draw):
    return OUT / f"{ds}_r{rate}_d{draw}.npz"


def job(ds, rate, draw):
    path = table_path(ds, rate, draw)
    if path.exists():
        return f"skip {path.name}"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    s = make_splits(ds)
    idx = sample_train(s, N, draw, balanced=True)
    y, flipped = inject_noise(s.y_pool[idx], rate, seed=draw)
    r = exact_shapley(Utility(s.X_pool[idx], y, s.X_valid, s.y_valid), N)
    np.savez(path, table=r["table"], values=r["values"], flipped=flipped, y=y,
             pool_idx=idx, time_s=r["time_s"], peak_mem_mb=r["peak_mem_mb"])
    return f"{path.name}: {r['time_s']:.1f}s U(N)={r['table'][-1]:.3f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(ds, r, d) for ds in DATASETS for r in RATES for d in range(a.draws)]
    for msg in Parallel(n_jobs=a.jobs, verbose=0)(delayed(job)(*t) for t in tasks):
        print(msg, flush=True)
