"""Sanity check on n = 12: own exact Shapley vs pyDVL exact vs pyDVL TMC-Shapley.

Usage: python check_exact_vs_pydvl.py --dataset electricity --rate 0.1 --draw 0
"""
import argparse
import time
import warnings

import numpy as np
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

from pydvl.valuation import (DeterministicUniformSampler, Dataset, ModelUtility,
                             RelativeTruncation, ShapleyValuation, SupervisedScorer,
                             TMCShapleyValuation, MaxUpdates)
from pydvl.valuation.stopping import NoStopping

from dv_common import SafeLogReg, Utility, inject_noise, make_splits, sample_train
from exact_shapley import exact_shapley


def pydvl_values(valuation, train: Dataset) -> np.ndarray:
    valuation.fit(train)
    r = valuation.result
    out = np.empty(len(train))
    out[r.indices] = r.values
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="electricity")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--rate", type=float, default=0.1)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--tmc-perms", type=int, default=200)
    a = ap.parse_args()

    s = make_splits(a.dataset)
    idx = sample_train(s, a.n, a.draw, balanced=True)
    X, y_clean = s.X_pool[idx], s.y_pool[idx]
    y, flipped = inject_noise(y_clean, a.rate, seed=a.draw)

    U = Utility(X, y, s.X_valid, s.y_valid)
    ex = exact_shapley(U, a.n)
    print(f"[own exact]   {ex['n_evals']} evals, {ex['time_s']:.2f}s, "
          f"peak {ex['peak_mem_mb']:.1f} MB, U(N)={ex['table'][-1]:.3f}")

    train = Dataset(X, y)
    scorer = SupervisedScorer("accuracy", Dataset(s.X_valid, s.y_valid),
                              default=float(U(np.array([], dtype=int))), range=(0, 1))
    util = ModelUtility(SafeLogReg(fallback=U.model.fallback), scorer, catch_errors=False)

    t0 = time.perf_counter()
    sampler = DeterministicUniformSampler()
    v_pd = pydvl_values(ShapleyValuation(util, sampler, NoStopping(sampler)), train)
    print(f"[pyDVL exact] {time.perf_counter() - t0:.2f}s, "
          f"max |diff| vs own = {np.abs(v_pd - ex['values']).max():.2e}")

    t0 = time.perf_counter()
    tmc = TMCShapleyValuation(util, truncation=RelativeTruncation(rtol=0.01),
                              is_done=MaxUpdates(a.tmc_perms * a.n), seed=a.draw)
    v_tmc = pydvl_values(tmc, train)
    err = np.linalg.norm(v_tmc - ex["values"]) / np.linalg.norm(ex["values"])
    print(f"[pyDVL TMC]   {time.perf_counter() - t0:.2f}s, rel L2 err {err:.3f}, "
          f"Spearman vs exact {spearmanr(v_tmc, ex['values'])[0]:.3f}")

    order = np.argsort(ex["values"])
    print("\npoint  label  flipped  exact      TMC")
    for i in order:
        print(f"{i:5d}  {y[i]:5d}  {str(bool(flipped[i])):7s}  {ex['values'][i]:+.4f}  {v_tmc[i]:+.4f}")


if __name__ == "__main__":
    main()
