"""Exact Data Shapley by full enumeration of all 2^n subsets (own implementation).

phi_i = sum_{S subset of N without i}  |S|! (n-|S|-1)! / n!  * [U(S + i) - U(S)]

Every subset is represented by a bitmask 0..2^n-1. We train the utility model once per
subset (2^n retrainings), store U in a table, then compute all n values with vectorised
numpy. The table is saved too: it is the ground truth that lets us later replay any
sampling estimator (TMC, stratified, chunked) on n = 12 without retraining.
"""
from __future__ import annotations

import math
import time
import tracemalloc

import numpy as np


def subsets_table(utility, n: int) -> np.ndarray:
    """U for every bitmask. utility(idx) -> float. 2^n calls."""
    table = np.empty(2 ** n)
    bits = np.arange(n)
    for mask in range(2 ** n):
        table[mask] = utility(bits[(mask >> bits) & 1 == 1])
    return table


def shapley_from_table(table: np.ndarray, n: int) -> np.ndarray:
    masks = np.arange(2 ** n)
    sizes = np.array([bin(m).count("1") for m in masks])
    w = np.array([math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n)
                  for s in range(n)])
    phi = np.zeros(n)
    for i in range(n):
        without = masks[((masks >> i) & 1) == 0]          # S not containing i
        phi[i] = np.sum(w[sizes[without]] * (table[without | (1 << i)] - table[without]))
    return phi


def exact_shapley(utility, n: int) -> dict:
    tracemalloc.start()
    t0 = time.perf_counter()
    table = subsets_table(utility, n)
    phi = shapley_from_table(table, n)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"values": phi, "table": table, "time_s": elapsed,
            "n_evals": 2 ** n, "peak_mem_mb": peak / 2 ** 20}


if __name__ == "__main__":
    # Smoke test on a game with a known answer: U(S) = sum of weights in S
    # (additive game) -> phi_i = weight_i exactly.
    wts = np.array([0.5, -0.2, 0.1, 0.0, 0.3])
    res = exact_shapley(lambda idx: float(wts[idx].sum()), len(wts))
    assert np.allclose(res["values"], wts), res["values"]
    # Efficiency axiom on a non-additive game: sum phi = U(N) - U(empty)
    rng = np.random.default_rng(0)
    t = rng.random(2 ** 6)
    phi = shapley_from_table(t, 6)
    assert np.isclose(phi.sum(), t[-1] - t[0])
    print("selftest OK")
