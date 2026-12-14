"""How much does truncation save? Counts TMC permutations and the mean prefix size at which a
permutation is truncated, for the same data as the main grid (noise 10%, seed 0).

Output: results/large_summary/tmc_truncation.csv
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from dv_common import DATASETS, Utility, inject_noise, make_splits, sample_train
from run_large import TMC_TOL, noise_seed

BUDGET_MULT = 20  # 10% of the main budget is enough for stable averages


def stats(ds, n, rate=0.1):
    s = make_splits(ds)
    idx = sample_train(s, n, draw=0)
    y, _ = inject_noise(s.y_pool[idx], rate, seed=noise_seed(rate))
    U = Utility(s.X_pool[idx], y, s.X_valid, s.y_valid)
    rng = np.random.default_rng(0)
    u_full = U(np.arange(n))
    u_empty = U(np.array([], dtype=int))
    cut = []
    while U.n_evals < BUDGET_MULT * n:
        perm, prev, j = rng.permutation(n), u_empty, 0
        while j < n and abs(u_full - prev) >= TMC_TOL * abs(u_full):
            prev = u_full if j == n - 1 else U(perm[: j + 1])
            j += 1
        cut.append(j)
    cut = np.array(cut)
    return dict(dataset=ds, n=n, u_full=u_full, perms=len(cut), evals=U.n_evals,
                mean_cut_frac=cut.mean() / n, perms_per_200n=200 * n / cut.mean())


if __name__ == "__main__":
    rows = Parallel(n_jobs=6)(delayed(stats)(ds, n) for ds in DATASETS for n in [500, 2000])
    df = pd.DataFrame(rows)
    out = Path(__file__).parent / "results" / "large_summary" / "tmc_truncation.csv"
    df.to_csv(out, index=False)
    print(df.round(3).to_string(index=False))
