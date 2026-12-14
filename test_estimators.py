"""Correctness tests for estimators.py on games with known answers. Run: python test_estimators.py"""
import numpy as np

from estimators import (TableUtility, chunk_local, chunk_owen, random_chunks,
                        stratified_shapley, tmc_shapley)
from exact_shapley import shapley_from_table

rng = np.random.default_rng(0)
n = 8
masks = np.arange(2 ** n)

# 1) additive game: every estimator must return the weights exactly
w = rng.normal(size=n)
add_table = np.array([w[[(m >> i) & 1 == 1 for i in range(n)]].sum() for m in masks])
U = TableUtility(add_table)
assert np.allclose(tmc_shapley(U, n, 5, 0.0, rng)[-1][1], w)
assert np.allclose(stratified_shapley(TableUtility(add_table), n, 1, rng)[-1][1], w)
ch = random_chunks(n, 3, rng)
assert np.allclose(chunk_local(TableUtility(add_table), n, ch), w)
assert np.allclose(chunk_owen(TableUtility(add_table), n, ch), w)

# 2) random (non-additive) game
table = rng.random(2 ** n)
phi = shapley_from_table(table, n)
# Owen with one chunk, or with singleton chunks, equals the Shapley value
assert np.allclose(chunk_owen(TableUtility(table), n, [np.arange(n)]), phi)
assert np.allclose(chunk_owen(TableUtility(table), n, [np.array([i]) for i in range(n)]), phi)
# Owen is efficient for any partition
assert np.isclose(chunk_owen(TableUtility(table), n, ch).sum(), table[-1] - table[0])
# Monte Carlo estimators converge to the exact value
e_tmc = tmc_shapley(TableUtility(table), n, 20000, 0.0, rng)[-1][1]
e_str = stratified_shapley(TableUtility(table), n, 3000, rng)[-1][1]
print("TMC(tol=0) max err", np.abs(e_tmc - phi).max(), " stratified max err", np.abs(e_str - phi).max())
assert np.abs(e_tmc - phi).max() < 0.02 and np.abs(e_str - phi).max() < 0.02
# evaluation counting: plain permutation MC costs n-1 new evals per permutation + 2
U = TableUtility(table)
tmc_shapley(U, n, 10, 0.0, rng)
assert U.n_evals == 2 + 10 * (n - 1), U.n_evals
print("all estimator tests OK")

# 3) budgeted versions (used for n = 500 / 2000)
from estimators import chunk_owen_budget, stratified_budget, tmc_budget, _Recorder

U = TableUtility(table)
tr = tmc_budget(U, n, 30000, 0.0, np.random.default_rng(1), n_records=20)
assert abs(tr[-1][0] - 30000) < n and len(tr) >= 15
assert np.abs(tr[-1][1] - phi).max() < 0.03
# stratified with one bin per size (n_bins = n) is the same estimator as before
tr = stratified_budget(TableUtility(table), n, 60000, np.random.default_rng(2), n_bins=n)
assert np.abs(tr[-1][1] - phi).max() < 0.03, np.abs(tr[-1][1] - phi).max()
# stratified with coarse bins is still unbiased
tr = stratified_budget(TableUtility(table), n, 60000, np.random.default_rng(2), n_bins=3)
assert np.abs(tr[-1][1] - phi).max() < 0.03, np.abs(tr[-1][1] - phi).max()
# Monte Carlo Owen converges to the exact Owen value with the same chunks
rng_c = np.random.default_rng(5)
tr = chunk_owen_budget(TableUtility(table), n, 200000, 2, rng_c)
owen_exact = chunk_owen(TableUtility(table), n, random_chunks(n, 2, np.random.default_rng(5)))
assert np.abs(tr[-1][1] - owen_exact).max() < 0.02, np.abs(tr[-1][1] - owen_exact).max()
# additive game: Owen MC is exact after one round
tr = chunk_owen_budget(TableUtility(add_table), n, 100, 3, np.random.default_rng(0))
assert np.allclose(tr[-1][1], w)
print("budgeted estimator tests OK")
