"""Convergence of Shapley estimators to the exact values on n = 12.

For every exact table (build_tables_n12.py) and every replicate seed, run each estimator
against a TableUtility (lookups, no retraining) and record, at fixed budgets of utility
evaluations, three quality measures:
  rel_l2   ||phi_hat - phi|| / ||phi||           (distance to the exact values)
  spearman rank correlation with the exact values
  f1       noisy-label F1: mark the k lowest-valued points, k = #flipped labels
           (k marked and k true -> precision = recall = F1)
Exact Shapley itself is listed as one more "method" at 4,096 evaluations.

Output: results/n12/convergence.csv (+ value trajectories for one case in traj.npz)
Usage:  python convergence_n12.py --reps 10 --jobs 8
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from estimators import (TableUtility, chunk_local, chunk_owen, random_chunks,
                        stratified_shapley, tmc_shapley)

ROOT = Path(__file__).parent / "results" / "n12"
N = 12
BUDGETS = [24, 48, 96, 192, 384, 768, 1536, 3072, 4096, 6144, 8192]
TMC_TOLS = [0.0, 0.01, 0.05]
TMC_PERMS = 800          # ~ 8,800 evaluations without truncation
STRAT_ROUNDS = 28        # 288 evaluations per round -> ~ 8,064
CHUNK_SIZES = [2, 3, 4, 6]


def quality(est, phi, flipped):
    k = int(flipped.sum())
    marked = np.zeros(N, bool)
    marked[np.argsort(est, kind="stable")[:k]] = True
    f1 = (marked & flipped).sum() / k if k else np.nan
    rho = spearmanr(est, phi)[0] if np.std(est) > 0 else 0.0
    return np.linalg.norm(est - phi) / np.linalg.norm(phi), rho, f1


def at_budgets(trace):
    """For each budget, the latest estimate that used <= budget evaluations."""
    out = []
    for b in BUDGETS:
        ok = [(e, v) for e, v in trace if e <= b]
        if ok:
            out.append((b, ok[-1][0], ok[-1][1]))
    return out


def run_table(path: Path, reps: int):
    d = np.load(path)
    table, phi, flipped = d["table"], d["values"], d["flipped"]
    ds, rate, draw = path.stem.rsplit("_", 2)
    base = dict(dataset=ds, rate=float(rate[1:]), draw=int(draw[1:]),
                t_eval_s=float(d["time_s"]) / 2 ** N)
    rows = []

    def add(method, rep, budget, evals, est):
        l2, rho, f1 = quality(est, phi, flipped)
        rows.append({**base, "method": method, "rep": rep, "budget": budget,
                     "n_evals": evals, "rel_l2": l2, "spearman": rho, "f1": f1})

    add("exact", 0, 2 ** N, 2 ** N, phi)
    for rep in range(reps):
        for tol in TMC_TOLS:
            rng = np.random.default_rng(10_000 * rep + 1)
            tr = tmc_shapley(TableUtility(table), N, TMC_PERMS, tol, rng)
            name = "perm_mc" if tol == 0 else f"tmc_tol{tol}"
            for b, e, v in at_budgets(tr):
                add(name, rep, b, e, v)
        rng = np.random.default_rng(10_000 * rep + 2)
        tr = stratified_shapley(TableUtility(table), N, STRAT_ROUNDS, rng)
        for b, e, v in at_budgets(tr):
            add("stratified", rep, b, e, v)
        for c in CHUNK_SIZES:
            rng = np.random.default_rng(10_000 * rep + 3 + c)
            ch = random_chunks(N, c, rng)
            for name, fn in [("chunk_local", chunk_local), ("chunk_owen", chunk_owen)]:
                U = TableUtility(table)
                est = fn(U, N, ch)
                add(f"{name}_c{c}", rep, U.n_evals, U.n_evals, est)
    return rows


def save_trajectory(path: Path):
    """Values vs #permutations for one case (for the 'values converge' plot)."""
    d = np.load(path)
    out = {"exact": d["values"], "flipped": d["flipped"]}
    for tol in [0.0, 0.01]:
        tr = tmc_shapley(TableUtility(d["table"]), N, TMC_PERMS, tol,
                         np.random.default_rng(1))
        out[f"tmc{tol}_evals"] = np.array([e for e, _ in tr])
        out[f"tmc{tol}_values"] = np.array([v for _, v in tr])
    tr = stratified_shapley(TableUtility(d["table"]), N, STRAT_ROUNDS, np.random.default_rng(2))
    out["strat_evals"] = np.array([e for e, _ in tr])
    out["strat_values"] = np.array([v for _, v in tr])
    np.savez(ROOT / f"traj_{path.stem}.npz", **out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    paths = sorted((ROOT / "tables").glob("*.npz"))
    print(f"{len(paths)} exact tables, {a.reps} replicates each")
    res = Parallel(n_jobs=a.jobs)(delayed(run_table)(p, a.reps) for p in paths)
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(ROOT / "convergence.csv", index=False)
    save_trajectory(ROOT / "tables" / "electricity_r0.1_d0.npz")
    print(f"wrote {len(df)} rows -> {ROOT / 'convergence.csv'}")
