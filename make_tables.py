"""Write the LaTeX tables of the report from the result CSVs (report/tables/*.tex).

Every number in the report's tables comes from here, so re-running the experiments and
this script updates the report.
"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).parent / "results"
OUT = Path(__file__).parent / "report" / "tables"
DS = [("electricity", "Electricity"), ("2dplanes", "2dplanes"), ("cifar10-embeddings", "CIFAR10")]
M_LARGE = [("perm_mc", "Perm.\\ MC"), ("tmc", "TMC 1\\%"), ("stratified", "Stratified"),
           ("chunk_owen", "Chunk-Owen")]


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def n12_table():
    c = pd.read_csv(R / "n12" / "convergence.csv")
    rows = [("Exact (enumeration)", "exact", 4096), ("Perm.\\ MC", "perm_mc", 384),
            ("Perm.\\ MC", "perm_mc", 4096), ("TMC, tol 1\\%", "tmc_tol0.01", 384),
            ("TMC, tol 1\\%", "tmc_tol0.01", 4096), ("TMC, tol 5\\%", "tmc_tol0.05", 4096),
            ("Stratified", "stratified", 384), ("Stratified", "stratified", 4096),
            ("Chunk-local, $c{=}6$", "chunk_local_c6", None), ("Chunk-Owen, $c{=}3$", "chunk_owen_c3", None),
            ("Chunk-Owen, $c{=}4$", "chunk_owen_c4", None)]
    lines = []
    for label, m, b in rows:
        sub = c[c.method == m] if b is None else c[(c.method == m) & (c.budget == b)]
        ev = int(round(sub.n_evals.mean()))
        cells = [label, f"{ev:,}".replace(",", "\\,")]
        for ds, _ in DS:
            s = sub[sub.dataset == ds]
            cells += [f"{s.rel_l2.mean():.2f}", f"{s.spearman.mean():.2f}", f"{s.f1.mean():.2f}"]
        lines.append(" & ".join(cells) + " \\\\")
    (OUT / "n12.tex").write_text("\n".join(lines) + "\n")


def large_quality():
    r = pd.read_csv(R / "large_summary" / "runs.csv")
    lines = []
    for n in [500, 2000]:
        for m, label in M_LARGE:
            cells = [str(n) if m == "perm_mc" else "", label]
            for ds, _ in DS:
                s = r[(r.dataset == ds) & (r.n == n) & (r.method == m)]
                cells.append(" / ".join(f"{s[s.rate == q].f1.mean():.2f}" for q in [0.05, 0.1, 0.2]))
                mu, h = ci(s.f1)
                best = max(r[(r.dataset == ds) & (r.n == n) & (r.method == mm)].f1.mean()
                           for mm, _ in M_LARGE)
                txt = f"{mu:.2f}$\\pm${h:.2f}"
                cells.append(f"\\textbf{{{txt}}}" if np.isclose(mu, best) else txt)
            lines.append(" & ".join(cells) + " \\\\")
        if n == 500:
            lines.append("\\midrule")
    rnd = r.groupby("rate").random_f1.mean()
    lines.append("\\midrule")
    lines.append(" & Random & " + " & ".join(
        [" / ".join(f"{rnd[q]:.2f}" for q in [0.05, 0.1, 0.2]), f"{rnd.mean():.2f}"] * 3) + " \\\\")
    (OUT / "large_f1.tex").write_text("\n".join(lines) + "\n")


def large_cost():
    r = pd.read_csv(R / "large_summary" / "runs.csv")
    st = pd.read_csv(R / "large_summary" / "stability.csv")
    last = st.loc[st.groupby(["dataset", "n", "rate", "method"]).checkpoint.idxmax()]
    lines = []
    for n in [500, 2000]:
        for m, label in M_LARGE:
            cells = [str(n) if m == "perm_mc" else "", label]
            s_all = r[(r.n == n) & (r.method == m)]
            cells.append(f"{s_all.n_evals.mean() / 1000:.0f}k")
            for ds, _ in DS:
                s = s_all[s_all.dataset == ds]
                rho = last[(last.dataset == ds) & (last.n == n) & (last.method == m)].seed_spearman.mean()
                cells += [f"{s.time_s.mean() / 60:.1f}", f"{1000 * (s.time_s / s.n_evals).mean():.2f}",
                          f"{rho:.2f}"]
            cells.append(f"{s_all.mem_mb.mean():.1f}")
            lines.append(" & ".join(cells) + " \\\\")
        if n == 500:
            lines.append("\\midrule")
    (OUT / "large_cost.tex").write_text("\n".join(lines) + "\n")


def truncation():
    t = pd.read_csv(R / "large_summary" / "tmc_truncation.csv")
    names = dict(DS)
    lines = []
    for _, row in t.iterrows():
        lines.append(f"{names[row.dataset]} & {row.n} & {row.u_full:.3f} & "
                     f"{100 * row.mean_cut_frac:.0f}\\% & {row.perms_per_200n:,.0f}".replace(",", "\\,")
                     + " \\\\")
    (OUT / "truncation.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    n12_table(); large_quality(); large_cost(); truncation()
    for p in sorted(OUT.glob("*.tex")):
        print(f"--- {p.name}\n{p.read_text()}")
