"""One valuation run on n = 500 or 2000 points with real retraining.

Every method gets the same budget of utility evaluations (budget_mult * n; default 200 n,
i.e. what plain permutation Monte Carlo spends on 200 permutations). Along the way we save
~40 checkpoints (evaluations, elapsed seconds, current values), so convergence can be
plotted against evaluations or against wall-clock time.

Cost measures saved per run: wall-clock time of the valuation, number of utility
evaluations, and peak memory (peak RSS of this process; the baseline RSS after loading the
data is saved too, so the valuation's own share is peak - baseline).

Usage: python run_large.py --dataset electricity --n 500 --rate 0.1 --method tmc --seed 0
"""
import argparse
import os
import platform
import resource
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")       # one core per run -> fair timing
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from dv_common import Utility, inject_noise, make_splits, sample_train
from estimators import chunk_owen_budget, stratified_budget, tmc_budget

OUT = Path(__file__).parent / "results" / "large"
METHODS = ["perm_mc", "tmc", "stratified", "chunk_owen"]
TMC_TOL = 0.01
STRAT_BINS = 10
CHUNK_SIZE = 4
N_RECORDS = 40


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 20 if platform.system() == "Darwin" else r / 2 ** 10  # bytes vs KB


def out_path(ds, n, rate, method, seed):
    return OUT / f"{ds}_n{n}_r{rate}_{method}_s{seed}.npz"


def noise_seed(rate: float) -> int:
    # the corrupted points depend on (rate) only: identical across methods and seeds
    return 7 + int(round(rate * 1000))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-mult", type=int, default=200)
    a = ap.parse_args()

    path = out_path(a.dataset, a.n, a.rate, a.method, a.seed)
    if path.exists():
        print(f"exists: {path.name}")
        return
    s = make_splits(a.dataset)
    idx = sample_train(s, a.n, draw=0)
    y, flipped = inject_noise(s.y_pool[idx], a.rate, seed=noise_seed(a.rate))
    U = Utility(s.X_pool[idx], y, s.X_valid, s.y_valid)
    rss_base = peak_rss_mb()

    rng = np.random.default_rng(a.seed)
    budget = a.budget_mult * a.n
    t0 = time.perf_counter()
    if a.method in ("perm_mc", "tmc"):
        tol = 0.0 if a.method == "perm_mc" else TMC_TOL
        trace = tmc_budget(U, a.n, budget, tol, rng, N_RECORDS)
    elif a.method == "stratified":
        trace = stratified_budget(U, a.n, budget, rng, STRAT_BINS, N_RECORDS)
    else:
        trace = chunk_owen_budget(U, a.n, budget, CHUNK_SIZE, rng, N_RECORDS)
    elapsed = time.perf_counter() - t0

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, values=trace[-1][1], flipped=flipped, y=y, pool_idx=idx,
             trace_evals=np.array([e for e, _, _ in trace]),
             trace_values=np.array([v for _, v, _ in trace]),
             trace_time=np.array([t - t0 for _, _, t in trace]),
             time_s=elapsed, n_evals=U.n_evals, peak_rss_mb=peak_rss_mb(),
             base_rss_mb=rss_base, budget=budget)
    print(f"{path.name}: {elapsed:.0f}s, {U.n_evals} evals, "
          f"peak RSS {peak_rss_mb():.0f} MB (base {rss_base:.0f})")


if __name__ == "__main__":
    main()
