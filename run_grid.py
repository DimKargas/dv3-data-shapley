"""Run the full n = 500 / 2000 grid: 3 datasets x 3 noise rates x 4 methods x 3 seeds.

Each run is its own process (clean peak-memory measurement, one core each); finished runs
are skipped, so the grid can be stopped and resumed. All n = 500 runs go first.

Usage: caffeinate -i python run_grid.py --workers 6
"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dv_common import DATASETS
from run_large import METHODS, out_path

HERE = Path(__file__).parent
LOGS = HERE / "logs" / "large"


def run(ds, n, rate, method, seed):
    if out_path(ds, n, rate, method, seed).exists():
        return None
    log = LOGS / f"{ds}_n{n}_r{rate}_{method}_s{seed}.log"
    cmd = [sys.executable, "-W", "ignore", str(HERE / "run_large.py"), "--dataset", ds,
           "--n", str(n), "--rate", str(rate), "--method", method, "--seed", str(seed)]
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
    return f"{time.strftime('%H:%M')} rc={rc} {log.stem}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sizes", type=int, nargs="+", default=[500, 2000])
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    jobs = [(ds, n, r, m, s) for n in a.sizes for ds in DATASETS for r in [0.05, 0.1, 0.2]
            for s in range(3) for m in METHODS]
    print(f"{len(jobs)} runs in grid", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(lambda j: run(*j), jobs):
            if msg:
                print(msg, flush=True)
    print("grid done", flush=True)
