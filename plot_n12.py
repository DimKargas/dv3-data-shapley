"""Figures for the n = 12 convergence study (reads results/n12/convergence.csv).

fig_n12_convergence.(pdf|png)  rows: rel. L2 error, Spearman, noisy-label F1;
                               cols: datasets; x: utility evaluations (log).
                               Lines = sampling estimators (mean, 95% CI band over
                               draws x replicates); points = chunk estimators; star = exact.
fig_n12_values.(pdf|png)       value trajectories of the 12 points for one case.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent / "results" / "n12"
FIG = Path(__file__).parent / "figures"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
# categorical slots 1-6 of the reference palette (validated: CVD + normal-vision pass);
# contrast vs white is below 3:1 for some slots -> every series also gets its own marker.
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
LINES = [("perm_mc", "Permutation MC (no truncation)", COL[0], "o"),
         ("tmc_tol0.01", "TMC, tol = 1%", COL[1], "s"),
         ("tmc_tol0.05", "TMC, tol = 5%", COL[2], "^"),
         ("stratified", "Stratified", COL[3], "D")]
CHUNKS = [("chunk_local", "Chunk-local (c = 2,3,4,6)", COL[4], "v"),
          ("chunk_owen", "Chunk-Owen (c = 2,3,4,6)", COL[5], "P")]
METRICS = [("rel_l2", "Relative L2 error"), ("spearman", "Spearman vs exact"),
           ("f1", "Noisy-label F1")]
NAMES = {"electricity": "Electricity", "2dplanes": "2dplanes",
         "cifar10-embeddings": "CIFAR10 emb. (vehicle/animal)"}

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "lines.linewidth": 1.5, "pdf.fonttype": 42,
})


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def convergence_figure(df):
    dss = [d for d in NAMES if d in df.dataset.unique()]
    fig, axes = plt.subplots(3, len(dss), figsize=(7.16, 6.2), sharex=True, squeeze=False)
    for c, ds in enumerate(dss):
        sub = df[df.dataset == ds]
        for r, (m, mlabel) in enumerate(METRICS):
            ax = axes[r, c]
            for key, label, col, mk in LINES:
                g = sub[sub.method == key].groupby("budget")[m].apply(lambda s: ci95(s))
                x = g.index.values
                mu = np.array([v[0] for v in g]); h = np.array([v[1] for v in g])
                ax.plot(x, mu, color=col, marker=mk, ms=3.5, label=label, zorder=3)
                ax.fill_between(x, mu - h, mu + h, color=col, alpha=0.15, lw=0)
            for key, label, col, mk in CHUNKS:
                g = sub[sub.method.str.startswith(key)].groupby("method")
                pts = [(gg.n_evals.mean(), *ci95(gg[m])) for _, gg in g]
                pts.sort()
                ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                            color=col, marker=mk, ms=5, ls=":", lw=1, capsize=2,
                            label=label, zorder=4)
            ex = sub[sub.method == "exact"][m]
            ax.plot([4096], [ex.mean()], marker="*", ms=10, color=INK, ls="none",
                    label="Exact (4,096 subsets)", zorder=5)
            ax.axvline(4096, color=INK2, ls="--", lw=0.8, zorder=1)
            ax.set_xscale("log")
            if m == "rel_l2":
                ax.set_yscale("log")
            if r == 0:
                ax.set_title(NAMES[ds], fontsize=8.5, color=INK)
            if c == 0:
                ax.set_ylabel(mlabel)
            if r == 2:
                ax.set_xlabel("Utility evaluations (retrainings)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"fig_n12_convergence.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def values_figure(traj_path):
    d = np.load(traj_path)
    exact, flipped = d["exact"], d["flipped"]
    panels = [("tmc0.01", "TMC, tol = 1%"), ("strat", "Stratified")]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8), sharey=True, sharex=True)
    for ax, (key, title) in zip(axes, panels):
        ev, vals = d[f"{key}_evals"], d[f"{key}_values"]
        for i in range(len(exact)):
            col = COL[1] if flipped[i] else COL[0]
            ax.plot(ev, vals[:, i], color=col, lw=1.1 if flipped[i] else 0.8,
                    alpha=1 if flipped[i] else 0.6, zorder=3 if flipped[i] else 2)
            ax.axhline(exact[i], color=col, ls=":", lw=0.7, alpha=0.8)
        ax.axvline(4096, color=INK2, ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xlabel("Utility evaluations (retrainings)")
    axes[0].set_ylabel("Estimated value")
    axes[0].plot([], [], color=COL[0], label="clean point")
    axes[0].plot([], [], color=COL[1], label="flipped label")
    axes[0].plot([], [], color=INK2, ls=":", label="exact value")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7,
               bbox_to_anchor=(0.5, -0.02))
    axes[0].xaxis.set_minor_formatter(plt.NullFormatter())
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"fig_n12_values.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def summary_table(df):
    """Evaluations each sampling method needs to reach Spearman >= 0.9 / rel L2 <= 0.1."""
    g = df[df.method.isin([k for k, *_ in LINES])].groupby(["dataset", "method", "budget"])
    m = g[["rel_l2", "spearman", "f1"]].mean().reset_index()
    rows = []
    for (ds, meth), s in m.groupby(["dataset", "method"]):
        s = s.sort_values("budget")
        reach = lambda cond: s.budget[cond].min() if cond.any() else np.nan
        rows.append({"dataset": ds, "method": meth,
                     "evals_spearman>=0.9": reach(s.spearman >= 0.9),
                     "evals_relL2<=0.1": reach(s.rel_l2 <= 0.1),
                     "f1@384": s.f1[s.budget == 384].mean(),
                     "f1@4096": s.f1[s.budget == 4096].mean()})
    ch = df[df.method.str.startswith("chunk") | (df.method == "exact")]
    ch = ch.groupby(["dataset", "method"])[["n_evals", "rel_l2", "spearman", "f1"]].mean()
    return pd.DataFrame(rows), ch.reset_index()


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "convergence.csv")
    convergence_figure(df)
    for p in ROOT.glob("traj_*.npz"):
        values_figure(p)
    t1, t2 = summary_table(df)
    t1.to_csv(ROOT / "summary_sampling.csv", index=False)
    t2.to_csv(ROOT / "summary_chunk_exact.csv", index=False)
    pd.set_option("display.width", 160)
    print(t1.round(3).to_string(index=False)); print(); print(t2.round(3).to_string(index=False))
