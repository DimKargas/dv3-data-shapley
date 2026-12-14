"""Shared pieces for all DV3 experiments: data loading, fixed splits, label noise,
utility model (logistic regression) and the utility function U(S).

Conventions
-----------
* Every task is binary. CIFAR10 embeddings are turned into vehicle (1) vs animal (0).
* Fixed split per dataset (seed SPLIT_SEED): test 2000, valid 500, rest = training pool.
  Features are standardised with the pool's mean/std.
* CIFAR10 embeddings (2048 dims) are reduced with PCA to 64 dims (fitted on the pool only):
  one retraining on 2000 points drops from ~20 ms to ~2.5 ms with the same accuracy
  (0.946 vs 0.944). Splits are cached in data/splits_<name>.npz.
* Utility U(S) = accuracy on the 500-point validation set of a logistic regression trained
  on subset S. If S is empty or has one class, the "model" predicts the majority class of S
  (or of the whole validation set if S is empty), so U is always defined and in [0, 1].
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

DATA = Path(__file__).parent / "data"
SPLIT_SEED = 0
N_TEST = 2000
N_VALID = 500
DATASETS = ["electricity", "2dplanes", "cifar10-embeddings"]
CIFAR_VEHICLES = [0, 1, 8, 9]  # airplane, automobile, ship, truck


def load_dataset(name: str) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(DATA / f"{name}.npz")
    X, y = d["X"].astype(np.float64), d["y"].astype(np.int64)
    if name.startswith("cifar10"):
        y = np.isin(y, CIFAR_VEHICLES).astype(np.int64)
    return X, y


@dataclass
class Splits:
    name: str
    X_pool: np.ndarray
    y_pool: np.ndarray
    X_valid: np.ndarray
    y_valid: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


PCA_DIMS = 64
_FIELDS = ["X_pool", "y_pool", "X_valid", "y_valid", "X_test", "y_test"]


@lru_cache(maxsize=1)
def make_splits(name: str) -> Splits:
    cache = DATA / f"splits_{name}.npz"
    if cache.exists():
        d = np.load(cache)
        return Splits(name, *[d[f] for f in _FIELDS])
    X, y = load_dataset(name)
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(y))
    te, va, po = perm[:N_TEST], perm[N_TEST:N_TEST + N_VALID], perm[N_TEST + N_VALID:]
    mu, sd = X[po].mean(0), X[po].std(0) + 1e-8
    Z = (X - mu) / sd
    if name.startswith("cifar10"):
        from sklearn.decomposition import PCA
        Z = PCA(PCA_DIMS, random_state=0).fit(Z[po]).transform(Z)
    s = Splits(name, Z[po], y[po], Z[va], y[va], Z[te], y[te])
    np.savez(cache, **{f: getattr(s, f) for f in _FIELDS})
    return s


def sample_train(s: Splits, n: int, draw: int, balanced: bool = False) -> np.ndarray:
    """Indices into the pool for a training set of size n.

    draw selects which subset (different draws = different training sets).
    balanced=True forces both classes to appear equally (used for tiny n such as 12).
    """
    rng = np.random.default_rng(1000 + draw)
    if not balanced:
        return rng.choice(len(s.y_pool), size=n, replace=False)
    idx = []
    for c, k in zip([0, 1], [n // 2, n - n // 2]):
        idx.append(rng.choice(np.flatnonzero(s.y_pool == c), size=k, replace=False))
    idx = np.concatenate(idx)
    return rng.permutation(idx)


def n_noisy(n: int, rate: float) -> int:
    """Number of flipped labels; at least one if rate > 0 (matters for n = 12)."""
    return 0 if rate == 0 else max(1, int(round(rate * n)))


def inject_noise(y: np.ndarray, rate: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Flip the labels of a random set of points. Returns (noisy labels, flipped mask)."""
    rng = np.random.default_rng(seed)
    k = n_noisy(len(y), rate)
    flip = np.zeros(len(y), dtype=bool)
    flip[rng.choice(len(y), size=k, replace=False)] = True
    y_noisy = y.copy()
    y_noisy[flip] = 1 - y_noisy[flip]
    return y_noisy, flip


class SafeLogReg(ClassifierMixin, BaseEstimator):
    """Logistic regression that also works on empty / one-class training sets.

    sklearn-compatible (fit / predict / score / get_params), so pyDVL can clone it.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 200, fallback: int = 0):
        self.C = C
        self.max_iter = max_iter
        self.fallback = fallback  # class predicted when trained on nothing

    def fit(self, X, y):
        y = np.asarray(y)
        self.const_ = None
        self.classes_ = np.array([0, 1])
        if len(y) == 0:
            self.const_ = self.fallback
        elif len(np.unique(y)) == 1:
            self.const_ = int(y[0])
        else:
            self.lr_ = LogisticRegression(C=self.C, max_iter=self.max_iter).fit(X, y)
        return self

    def predict(self, X):
        if self.const_ is not None:
            return np.full(len(X), self.const_, dtype=np.int64)
        return self.lr_.predict(X)

    def score(self, X, y):
        return float((self.predict(X) == np.asarray(y)).mean())


class Utility:
    """U(S) for a fixed training set (X, y) and validation set; counts evaluations."""

    def __init__(self, X, y, X_valid, y_valid, C: float = 1.0):
        self.X, self.y = X, y
        self.X_valid, self.y_valid = X_valid, y_valid
        fallback = int(np.bincount(y_valid, minlength=2).argmax())
        self.model = SafeLogReg(C=C, fallback=fallback)
        self.n_evals = 0

    def __call__(self, idx) -> float:
        idx = np.asarray(idx, dtype=np.int64)
        self.n_evals += 1
        return self.model.fit(self.X[idx], self.y[idx]).score(self.X_valid, self.y_valid)
