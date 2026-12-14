# DV3 — Exact vs. approximate Data Shapley: convergence and cost

Exact Data Shapley on 12 training points (all 4,096 subsets) compared with TMC-Shapley,
a stratified estimator and a chunk-based (Owen) estimator, with logistic regression as the
utility model. Then the same estimators on 500 and 2,000 points with real retraining.

Team 14: Δημήτριος Καργάς (03122637), Νεκτάριος Ηλιόπουλος (03122640).
Report: [`report/main.pdf`](report/main.pdf) (IEEE conference template).

## Setup

Two Python 3.11 environments (OpenDataVal pins older library versions than pyDVL):

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate && uv pip install -r requirements.txt
uv venv --python 3.11 .venv-odv && VIRTUAL_ENV=.venv-odv uv pip install -r requirements-odv.txt
```

## Data

```bash
.venv-odv/bin/python export_datasets.py electricity 2dplanes cifar10-embeddings
```

Writes `data/<name>.npz`. CIFAR10 embeddings are ResNet50 features (computed once by OpenDataVal; it uses Apple MPS if available);
the task is made binary (vehicle vs. animal) and reduced to 64 dimensions with PCA.
Fixed splits (test 2,000 / validation 500 / rest = training pool) are cached in
`data/splits_<name>.npz` on first use.

## Experiments

| Step | Command | Output |
|---|---|---|
| tests | `python test_estimators.py` | known-answer checks for all estimators |
| exact ground truth, n = 12 | `python build_tables_n12.py --draws 10` | `results/n12/tables/` |
| convergence vs. exact, n = 12 | `python convergence_n12.py --reps 10` | `results/n12/convergence.csv` |
| figures, n = 12 | `python plot_n12.py` | `figures/fig_n12_*` |
| check vs. pyDVL | `python check_exact_vs_pydvl.py` | own exact = pyDVL exact |
| n = 500 / 2000 grid | `caffeinate -i python run_grid.py --workers 6` | `results/large/*.npz` |
| analysis | `python analyze_large.py` | `results/large_summary/*.csv` |
| figures, large n | `python plot_large.py` | `figures/fig_large_*` |
| truncation statistics | `python tmc_truncation_stats.py` | `results/large_summary/tmc_truncation.csv` |
| report tables | `python make_tables.py` | `report/tables/*.tex` |
| report PDF | `cd report && tectonic -X compile main.tex` | `report/main.pdf` (IEEE template, XeLaTeX) |

## Code map

- `dv_common.py` – data, splits, label noise, utility U(S) (validation accuracy of logistic regression)
- `exact_shapley.py` – exact Shapley by enumeration of all 2^n subsets
- `estimators.py` – TMC / permutation Monte Carlo, stratified, chunk-local, chunk-Owen
  (exact and Monte Carlo, budgeted versions for large n)
- `run_large.py` – one run (dataset, n, noise rate, method, seed) with cost measurement
