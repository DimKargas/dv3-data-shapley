"""Quality, stability and cost tables for the n = 500 / 2000 runs (results/large/*.npz).

Writes to results/large_summary/:
  runs.csv        one row per run: precision/recall/F1 of noisy-label detection, cost
                  (time, evaluations, peak memory)
  convergence.csv per checkpoint: evaluations, seconds, F1, Spearman with the run's final values
  stability.csv   per setting and checkpoint: mean pairwise Spearman between the 3 seeds
  removal.csv     point removal: test accuracy after removing a fraction of points
                  in decreasing ("high_first") / increasing ("low_first") value order,
                  plus a random-order baseline
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from dv_common import SafeLogReg, make_splits

ROOT = Path(__file__).parent / "results"
IN, OUT = ROOT / "large", ROOT / "large_summary"
FRACS = np.round(np.arange(0, 0.51, 0.05), 2)


def parse(path: Path) -> dict:
    ds, n, r, rest = path.stem.split("_", 3)
    method, seed = rest.rsplit("_s", 1)
    return dict(dataset=ds, n=int(n[1:]), rate=float(r[1:]), method=method, seed=int(seed))


def detection(values, flipped):
    k = int(flipped.sum())
    marked = np.zeros(len(values), bool)
    marked[np.argsort(values, kind="stable")[:k]] = True
    tp = (marked & flipped).sum()
    p, r = tp / marked.sum(), tp / k
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def removal_curve(s, X, y, order):
    accs = []
    for f in FRACS:
        keep = order[int(round(f * len(order))):]
        m = SafeLogReg(fallback=int(np.bincount(s.y_valid).argmax())).fit(X[keep], y[keep])
        accs.append(m.score(s.X_test, s.y_test))
    return accs


def one_run(path: Path):
    meta = parse(path)
    d = np.load(path)
    v, fl = d["values"], d["flipped"]
    p, r, f1 = detection(v, fl)
    run = {**meta, "precision": p, "recall": r, "f1": f1,
           "random_f1": fl.sum() / len(fl), "time_s": float(d["time_s"]),
           "n_evals": int(d["n_evals"]),
           "mem_mb": float(d["peak_rss_mb"] - d["base_rss_mb"]),
           "peak_rss_mb": float(d["peak_rss_mb"])}
    conv = []
    for e, t, vals in zip(d["trace_evals"], d["trace_time"], d["trace_values"]):
        conv.append({**meta, "evals": int(e), "seconds": float(t),
                     "f1": detection(vals, fl)[2],
                     "spearman_final": spearmanr(vals, v)[0]})
    s = make_splits(meta["dataset"])
    X, y = s.X_pool[d["pool_idx"]], d["y"]
    rem = []
    for name, order in [("high_first", np.argsort(-v, kind="stable")),
                        ("low_first", np.argsort(v, kind="stable"))]:
        for f, acc in zip(FRACS, removal_curve(s, X, y, order)):
            rem.append({**meta, "order": name, "frac": f, "test_acc": acc})
    return run, conv, rem


def random_removal(ds, n, rate, path):
    d = np.load(path)
    s = make_splits(ds)
    X, y = s.X_pool[d["pool_idx"]], d["y"]
    rows = []
    for rs in range(3):
        order = np.random.default_rng(rs).permutation(n)
        for f, acc in zip(FRACS, removal_curve(s, X, y, order)):
            rows.append(dict(dataset=ds, n=n, rate=rate, method="random", seed=rs,
                             order="random", frac=f, test_acc=acc))
    return rows


def stability(paths):
    rows = []
    groups = {}
    for p in paths:
        m = parse(p)
        groups.setdefault((m["dataset"], m["n"], m["rate"], m["method"]), []).append(p)
    for key, ps in groups.items():
        if len(ps) < 2:
            continue
        traces = [np.load(p) for p in ps]
        n_ck = min(len(t["trace_evals"]) for t in traces)
        for c in range(n_ck):
            vals = [t["trace_values"][c] for t in traces]
            rho = np.mean([spearmanr(a, b)[0] for a, b in combinations(vals, 2)])
            rows.append(dict(zip(["dataset", "n", "rate", "method"], key),
                             checkpoint=c, evals=int(np.mean([t["trace_evals"][c] for t in traces])),
                             seconds=float(np.mean([t["trace_time"][c] for t in traces])),
                             seed_spearman=rho, n_seeds=len(ps)))
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(IN.glob("*.npz"))
    print(f"{len(paths)} runs")
    res = Parallel(n_jobs=6)(delayed(one_run)(p) for p in paths)
    runs = pd.DataFrame([r for r, _, _ in res])
    conv = pd.DataFrame([c for _, cs, _ in res for c in cs])
    rem = pd.DataFrame([x for _, _, xs in res for x in xs])
    settings = {(m["dataset"], m["n"], m["rate"]): p for p in paths for m in [parse(p)]}
    rnd = Parallel(n_jobs=6)(delayed(random_removal)(*k, p) for k, p in settings.items())
    rem = pd.concat([rem, pd.DataFrame([x for rows in rnd for x in rows])])
    runs.to_csv(OUT / "runs.csv", index=False)
    conv.to_csv(OUT / "convergence.csv", index=False)
    rem.to_csv(OUT / "removal.csv", index=False)
    pd.DataFrame(stability(paths)).to_csv(OUT / "stability.csv", index=False)
    pd.set_option("display.width", 180)
    agg = runs.groupby(["dataset", "n", "method"])[["f1", "random_f1", "time_s", "n_evals", "mem_mb"]].mean()
    print(agg.round(3).to_string())
