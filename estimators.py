"""Shapley estimators used in DV3 (own implementations, sampling-level identical to the
published algorithms). Every estimator calls a utility U(idx) -> float and we count calls,
so the same code runs

* on n = 12 with a TableUtility (lookup in the exact 2^12 table, zero retraining), which
  lets us replay thousands of estimator runs and measure convergence against the exact
  values at almost no cost, and
* on n = 500 / 2000 with the real Utility from dv_common (one retraining per call).

Estimators
----------
tmc_shapley      Ghorbani & Zou 2019: random permutations; a permutation is truncated
                 once |U(N) - U(prefix)| < tol * |U(N)| (remaining marginals set to 0).
                 tol = 0 gives plain permutation Monte Carlo.
stratified_shapley  Maleki et al. 2014 / pyDVL StratifiedSampler with constant samples
                 per size: phi_i = (1/n) sum_k E_{|S|=k, i not in S}[U(S+i) - U(S)],
                 each stratum mean estimated by sampling subsets of size k.
chunk_local      Partition into chunks of size c; exact Shapley of each point inside its
                 own chunk, the chunk treated as a stand-alone training set.
                 Cost (n/c) 2^c: linear in n, but ignores the other chunks.
chunk_owen       Two-level (Owen) value: chunks play an exact Shapley game among
                 themselves, and inside a chunk points play an exact Shapley game in
                 the presence of every coalition of other chunks. Efficient (values sum to
                 U(N) - U(empty)) but biased w.r.t. the Shapley value.
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np


class TableUtility:
    """U(idx) from a precomputed table indexed by bitmask. Counts calls."""

    def __init__(self, table: np.ndarray):
        self.table = table
        self.n_evals = 0

    def __call__(self, idx) -> float:
        self.n_evals += 1
        mask = 0
        for i in idx:
            mask |= 1 << int(i)
        return float(self.table[mask])


def tmc_shapley(U, n: int, n_perms: int, tol: float, rng: np.random.Generator,
                record_every: int = 1):
    """Returns list of (n_evals, values) after every `record_every` permutations."""
    u_empty = U(np.array([], dtype=int))
    u_full = U(np.arange(n))
    sums = np.zeros(n)
    trace = []
    for p in range(1, n_perms + 1):
        perm = rng.permutation(n)
        prev = u_empty
        for j in range(n):
            if abs(u_full - prev) < tol * abs(u_full):
                break  # truncation: the rest of the marginals are taken as 0
            cur = u_full if j == n - 1 else U(perm[: j + 1])
            sums[perm[j]] += cur - prev
            prev = cur
        if p % record_every == 0 or p == n_perms:
            trace.append((U.n_evals, sums / p))
    return trace


def stratified_shapley(U, n: int, n_rounds: int, rng: np.random.Generator,
                       record_every: int = 1):
    """One round = one sampled subset for every (point i, size k): n*n samples, 2 evals each.

    Returns list of (n_evals, values) after every `record_every` rounds.
    """
    sums = np.zeros((n, n))   # [i, k]
    trace = []
    others = [np.delete(np.arange(n), i) for i in range(n)]
    for r in range(1, n_rounds + 1):
        for i in range(n):
            for k in range(n):
                S = rng.choice(others[i], size=k, replace=False)
                sums[i, k] += U(np.append(S, i)) - U(S)
        if r % record_every == 0 or r == n_rounds:
            trace.append((U.n_evals, (sums / r).mean(axis=1)))
    return trace


def _shapley_weights(m: int) -> np.ndarray:
    return np.array([math.factorial(s) * math.factorial(m - s - 1) / math.factorial(m)
                     for s in range(m)])


def _exact_small_game(v, players: list) -> np.ndarray:
    """Exact Shapley of a small game: v(list_of_players) -> float."""
    m = len(players)
    w = _shapley_weights(m)
    cache = {}

    def val(sub):
        key = frozenset(sub)
        if key not in cache:
            cache[key] = v(sorted(key))
        return cache[key]

    phi = np.zeros(m)
    for a, p in enumerate(players):
        rest = players[:a] + players[a + 1:]
        for s in range(m):
            for S in combinations(rest, s):
                phi[a] += w[s] * (val(S + (p,)) - val(S))
    return phi


def random_chunks(n: int, c: int, rng: np.random.Generator) -> list[np.ndarray]:
    perm = rng.permutation(n)
    return [perm[i:i + c] for i in range(0, n, c)]


def chunk_local(U, n: int, chunks: list[np.ndarray]) -> np.ndarray:
    phi = np.zeros(n)
    for C in chunks:
        players = [int(i) for i in C]
        phi[C] = _exact_small_game(lambda S: U(np.array(S, dtype=int)), players)
    return phi


def chunk_owen(U, n: int, chunks: list[np.ndarray]) -> np.ndarray:
    """Owen value with coalition structure `chunks`, computed exactly.

    phi_i = sum_{T subset of other chunks} w_K(|T|) *
            sum_{S subset of C_j - i}     w_c(|S|) * [U(Q_T + S + i) - U(Q_T + S)]
    """
    K = len(chunks)
    wK = _shapley_weights(K)
    cache = {}

    def val(points):
        key = frozenset(points)
        if key not in cache:
            cache[key] = U(np.array(sorted(key), dtype=int))
        return cache[key]

    phi = np.zeros(n)
    for j, C in enumerate(chunks):
        other = [k for k in range(K) if k != j]
        wc = _shapley_weights(len(C))
        for t in range(K):
            for T in combinations(other, t):
                Q = [int(i) for k in T for i in chunks[k]]
                for a, i in enumerate(C):
                    rest = [int(x) for x in np.delete(C, a)]
                    for s in range(len(C)):
                        for S in combinations(rest, s):
                            base = Q + list(S)
                            phi[i] += wK[t] * wc[s] * (val(base + [int(i)]) - val(base))
    return phi


# ---------------------------------------------------------------------------
# Budgeted versions for large n (500 / 2000 points, real retraining).
# All three stop once U.n_evals reaches max_evals and return a trace of
# (n_evals, values, perf_counter time) with about n_records checkpoints.
# ---------------------------------------------------------------------------
import time as _time

from exact_shapley import shapley_from_table as _shapley_from_table


class _Recorder:
    def __init__(self, U, max_evals, n_records):
        self.U, self.trace = U, []
        self.marks = list(np.linspace(max_evals / n_records, max_evals, n_records))

    def maybe(self, values_fn, force=False):
        if force or (self.marks and self.U.n_evals >= self.marks[0]):
            self.trace.append((self.U.n_evals, values_fn(), _time.perf_counter()))
            while self.marks and self.U.n_evals >= self.marks[0]:
                self.marks.pop(0)


def tmc_budget(U, n, max_evals, tol, rng, n_records=40):
    """TMC-Shapley (tol > 0) or permutation Monte Carlo (tol = 0) until the budget is spent.
    A permutation is always finished once started (overshoot < n evaluations)."""
    rec = _Recorder(U, max_evals, n_records)
    u_empty = U(np.array([], dtype=int))
    u_full = U(np.arange(n))
    sums, perms = np.zeros(n), 0
    while U.n_evals < max_evals:
        perm = rng.permutation(n)
        prev = u_empty
        for j in range(n):
            if abs(u_full - prev) < tol * abs(u_full):
                break
            cur = u_full if j == n - 1 else U(perm[: j + 1])
            sums[perm[j]] += cur - prev
            prev = cur
        perms += 1
        rec.maybe(lambda: sums / perms)
    rec.maybe(lambda: sums / perms, force=not rec.trace or rec.trace[-1][0] != U.n_evals)
    return rec.trace


def size_bins(n, n_bins):
    """Split coalition sizes 0..n-1 into n_bins contiguous bins (n_bins = n: one size each)."""
    return [b for b in np.array_split(np.arange(n), min(n_bins, n)) if len(b)]


def stratified_budget(U, n, max_evals, rng, n_bins=10, n_records=40):
    """Stratified Shapley with size bins. phi_i = sum_b (|bin b| / n) * mean marginal of i
    over subsets whose size is drawn uniformly from bin b. One pass = one sample for every
    (point, bin); recording starts once every cell has a sample."""
    bins = size_bins(n, n_bins)
    w = np.array([len(b) / n for b in bins])
    sums, counts = np.zeros((n, len(bins))), np.zeros((n, len(bins)))
    rec = _Recorder(U, max_evals, n_records)
    est = lambda: (sums / np.maximum(counts, 1)) @ w
    while U.n_evals < max_evals:
        for b, sizes in enumerate(bins):
            for i in rng.permutation(n):
                others = np.delete(np.arange(n), i)
                S = rng.choice(others, size=int(rng.choice(sizes)), replace=False)
                sums[i, b] += U(np.append(S, i)) - U(S)
                counts[i, b] += 1
            if counts.min() > 0:
                rec.maybe(est)
            if U.n_evals >= max_evals:
                break
    rec.maybe(est, force=not rec.trace or rec.trace[-1][0] != U.n_evals)
    return rec.trace


def chunk_owen_budget(U, n, max_evals, c, rng, n_records=40):
    """Monte Carlo Owen value with random chunks of size c (own 'chunked' estimator).

    For chunk j: draw a coalition T of other chunks from the Shapley distribution over
    coalitions (size uniform in 0..K-1, then a uniform subset of that size), then compute
    the exact within-chunk Shapley value of every member given background Q_T
    (2^c evaluations). Averaging over draws gives an unbiased estimate of the Owen value.
    """
    chunks = random_chunks(n, c, rng)
    K = len(chunks)
    sums, draws = np.zeros(n), np.zeros(K)
    rec = _Recorder(U, max_evals, n_records)
    point_chunk = np.empty(n, dtype=int)
    for j, C in enumerate(chunks):
        point_chunk[C] = j
    est = lambda: sums / np.maximum(draws[point_chunk], 1)
    while U.n_evals < max_evals:
        for j in rng.permutation(K):
            C = chunks[j]
            others = np.delete(np.arange(K), j)
            T = rng.choice(others, size=int(rng.integers(0, K)), replace=False)
            Q = np.concatenate([chunks[k] for k in T]) if len(T) else np.array([], dtype=int)
            m = len(C)
            table = np.empty(2 ** m)
            for mask in range(2 ** m):
                table[mask] = U(np.concatenate([Q, C[[(mask >> b) & 1 == 1 for b in range(m)]]]))
            sums[C] += _shapley_from_table(table, m)
            draws[j] += 1
            if draws.min() > 0:
                rec.maybe(est)
            if U.n_evals >= max_evals:
                break
    rec.maybe(est, force=not rec.trace or rec.trace[-1][0] != U.n_evals)
    return rec.trace
