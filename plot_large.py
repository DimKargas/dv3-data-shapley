"""Figures for the n = 500 / 2000 runs (reads results/large_summary/*.csv).

fig_large_quality_cost  noisy-label F1 vs wall-clock seconds (mean over noise rates and seeds)
fig_large_stability     mean pairwise Spearman between the 3 seeds vs seconds
fig_large_removal       test accuracy vs fraction removed (n = 2000), high-first / low-first
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_n12 import COL, INK, INK2, NAMES  # same palette and style as the n = 12 figures

ROOT = Path(__file__).parent / "results" / "large_summary"
FIG = Path(__file__).parent / "figures"
METHODS = [("perm_mc", "Permutation MC", COL[0], "o"),
           ("tmc", "TMC, tol = 1%", COL[1], "s"),
           ("stratified", "Stratified (10 size bins)", COL[3], "D"),
           ("chunk_owen", "Chunk-Owen MC (c = 4)", COL[5], "P")]
SIZES = [500, 2000]


def grid(nrows, ncols, h=4.4):
    return plt.subplots(nrows, ncols, figsize=(7.16, h), squeeze=False)


def finish(fig, axes, name):
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def curves(df, ycol, name, ylabel, random_line=None):
    dss = list(NAMES)
    fig, axes = grid(len(SIZES), len(dss))
    for r, n in enumerate(SIZES):
        for c, ds in enumerate(dss):
            ax = axes[r, c]
            sub = df[(df.dataset == ds) & (df.n == n)]
            for key, label, col, mk in METHODS:
                g = sub[sub.method == key].groupby("ck")[["seconds", ycol]].mean()
                ax.plot(g.seconds, g[ycol], color=col, marker=mk, ms=2.5, markevery=4,
                        label=label)
            if random_line is not None:
                ax.axhline(random_line, color=INK2, ls="--", lw=0.8, label="Random ranking")
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            if r == 0:
                ax.set_title(NAMES[ds], fontsize=8.5, color=INK)
            if c == 0:
                ax.set_ylabel(f"n = {n}\n{ylabel}")
            if r == len(SIZES) - 1:
                ax.set_xlabel("Wall-clock seconds (1 core)")
    finish(fig, axes, name)


def removal(rm):
    dss = list(NAMES)
    rm = rm[rm.n == 2000]
    fig, axes = grid(2, len(dss), h=4.6)
    for r, order in enumerate(["high_first", "low_first"]):
        for c, ds in enumerate(dss):
            ax = axes[r, c]
            sub = rm[rm.dataset == ds]
            for key, label, col, mk in METHODS:
                g = sub[(sub.method == key) & (sub.order == order)].groupby("frac").test_acc.mean()
                ax.plot(g.index, g.values, color=col, marker=mk, ms=3, label=label)
            g = sub[sub.order == "random"].groupby("frac").test_acc.mean()
            ax.plot(g.index, g.values, color=INK2, ls="--", lw=1, label="Random order")
            if r == 0:
                ax.set_title(NAMES[ds], fontsize=8.5, color=INK)
            if c == 0:
                ax.set_ylabel(("Highest value removed first" if order == "high_first"
                               else "Lowest value removed first") + "\nTest accuracy")
            if r == 1:
                ax.set_xlabel("Fraction of training points removed")
    finish(fig, axes, "fig_large_removal")


if __name__ == "__main__":
    conv = pd.read_csv(ROOT / "convergence.csv")
    conv["ck"] = conv.groupby(["dataset", "n", "rate", "method", "seed"]).cumcount()
    runs = pd.read_csv(ROOT / "runs.csv")
    curves(conv, "f1", "fig_large_quality_cost", "Noisy-label F1",
           random_line=runs.random_f1.mean())
    st = pd.read_csv(ROOT / "stability.csv").rename(columns={"checkpoint": "ck"})
    curves(st, "seed_spearman", "fig_large_stability", "Spearman between seeds")
    removal(pd.read_csv(ROOT / "removal.csv"))
    print("figures written")
