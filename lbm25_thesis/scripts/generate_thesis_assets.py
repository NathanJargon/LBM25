"""Generate publication-ready figures (PNG + PDF) and booktabs LaTeX tables
directly from CSV results in `results/`. Zero hardcoded numbers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TAB_DIR = RESULTS_DIR / "tables"

# Clean, colorblind-safe academic palette
METHOD_COLORS = {
    "BM25": "#334155",
    "BM25L": "#64748b",
    "BM25+": "#94a3b8",
    "BM25F": "#0284c7",
    "BM25+RM3": "#d97706",
    "Dense-HNSW": "#7c3aed",
    "LBM25": "#0d9488",
}

DATASET_SPECS = [
    ("scifact", "SciFact Test (300 q)", "stage3_scifact_summary.csv"),
    ("trec-covid", "TREC-COVID Test (50 q)", "stage4_trec-covid_summary.csv"),
    ("msmarco_test", "MS MARCO DL19 Test (43 q)", "stage4_msmarco_test_summary.csv"),
    ("msmarco_dev", "MS MARCO Dev (6,980 q)", "stage4_msmarco_dev_summary.csv"),
]

METRICS = [
    ("ndcg@10", "NDCG@10"),
    ("recall@10", "Recall@10"),
    ("recall@100", "Recall@100"),
    ("mrr", "MRR"),
]


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


def tex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def fmt_pval(p: float) -> str:
    if p < 0.0001:
        return "$<0.0001$"
    return f"{p:.4f}"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_grid_search_heatmap() -> None:
    path = RESULTS_DIR / "stage2_scifact_train_grid_search.csv"
    frozen_path = RESULTS_DIR / "frozen_lbm25_params.json"
    if not path.exists():
        return
    df = pd.read_csv(path)
    frozen = json.loads(frozen_path.read_text(encoding="utf-8")) if frozen_path.exists() else {}

    pivot = df.pivot(index="tau", columns="k", values="ndcg@10").sort_index()
    taus = list(pivot.index)
    ks = list(pivot.columns)
    mat = pivot.to_numpy()

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto")
    cbar = fig.colorbar(im, ax=ax, shrink=0.92)
    cbar.set_label("Mean NDCG@10 (SciFact Train)")

    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f"k = {k}" for k in ks])
    ax.set_yticks(range(len(taus)))
    ax.set_yticklabels([f"$\\tau$ = {t:.1f}" for t in taus])
    ax.set_xlabel("Max Expansion Terms ($k$)")
    ax.set_ylabel("Cosine Similarity Threshold ($\\tau$)")
    ax.set_title("LBM25 Hyperparameter Grid Search (SciFact Train)")

    vmin, vmax = float(np.nanmin(mat)), float(np.nanmax(mat))
    mid = (vmin + vmax) / 2.0
    for i, t in enumerate(taus):
        for j, k in enumerate(ks):
            val = mat[i, j]
            is_frozen = (
                frozen
                and abs(float(t) - float(frozen.get("tau", -1))) < 1e-9
                and int(k) == int(frozen.get("k", -1))
            )
            label = f"{val:.4f}" + ("\n(frozen)" if is_frozen else "")
            color = "white" if val > mid else "#0f172a"
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold" if is_frozen else "normal",
                color=color,
            )
            if is_frozen:
                rect = plt.Rectangle(
                    (j - 0.49, i - 0.49),
                    0.98,
                    0.98,
                    fill=False,
                    edgecolor="#ef4444",
                    linewidth=2.0,
                )
                ax.add_patch(rect)

    ax.grid(False)
    save_fig(fig, "scifact_grid_heatmap")


def plot_lambda_sensitivity() -> None:
    path = RESULTS_DIR / "stage2_scifact_lambda_sensitivity.csv"
    if not path.exists():
        return
    df = pd.read_csv(path).sort_values("lambda")
    lambdas = df["lambda"].to_numpy()

    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    styles = [
        ("ndcg@10", "NDCG@10", "#0d9488", "o"),
        ("recall@10", "Recall@10", "#0284c7", "s"),
        ("recall@100", "Recall@100", "#7c3aed", "^"),
        ("mrr", "MRR", "#d97706", "D"),
    ]
    for col, label, color, marker in styles:
        ax.plot(
            lambdas,
            df[col].to_numpy(),
            label=label,
            color=color,
            marker=marker,
            linewidth=2.0,
            markersize=6,
        )
    ax.axvline(0.3, color="#ef4444", linestyle="--", linewidth=1.2, alpha=0.8, label="Default $\\lambda = 0.3$")
    ax.set_xticks(lambdas)
    ax.set_xlabel("Expansion Weight ($\\lambda$)")
    ax.set_ylabel("Score")
    ax.set_title("LBM25 Sensitivity to $\\lambda$ (SciFact Test)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.32), frameon=False)
    save_fig(fig, "scifact_lambda_sensitivity")


def plot_benchmark_comparison() -> None:
    loaded: List[Tuple[str, pd.DataFrame]] = []
    for _, title, fname in DATASET_SPECS:
        p = RESULTS_DIR / fname
        if p.exists():
            loaded.append((title, pd.read_csv(p)))
    if not loaded:
        return

    fig, axes = plt.subplots(len(loaded), 4, figsize=(13.2, 2.75 * len(loaded)))
    if len(loaded) == 1:
        axes = np.asarray([axes])

    for row_idx, (title, df) in enumerate(loaded):
        methods = list(df["method"])
        colors = [METHOD_COLORS.get(m, "#475569") for m in methods]
        x = np.arange(len(methods))
        for col_idx, (metric_key, metric_label) in enumerate(METRICS):
            ax = axes[row_idx, col_idx]
            vals = df[metric_key].to_numpy()
            bars = ax.bar(x, vals, color=colors, width=0.68, edgecolor="white", linewidth=0.5)
            # Highlight LBM25 bar border
            for b, m in zip(bars, methods):
                if m == "LBM25":
                    b.set_edgecolor("#0f172a")
                    b.set_linewidth(1.0)
            vmax = float(np.max(vals)) if len(vals) else 1.0
            vmin = float(np.min(vals)) if len(vals) else 0.0
            span = max(vmax - vmin, 0.01)
            ax.set_ylim(max(0.0, vmin - span * 0.45), vmax + span * 0.35)
            ax.set_xticks(x)
            ax.set_xticklabels(methods, rotation=32, ha="right", fontsize=7.5)
            if row_idx == 0:
                ax.set_title(metric_label, fontsize=10.5)
            if col_idx == 0:
                ax.set_ylabel(title, fontsize=8.8, fontweight="bold")
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + span * 0.04,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                )

    fig.suptitle("Retrieval Accuracy Across BEIR Benchmarks", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "benchmark_comparison")


def plot_efficiency_tradeoff() -> None:
    loaded: List[Tuple[str, pd.DataFrame]] = []
    for _, title, fname in DATASET_SPECS:
        p = RESULTS_DIR / fname
        if p.exists():
            loaded.append((title, pd.read_csv(p)))
    if not loaded:
        return

    fig, axes = plt.subplots(1, len(loaded), figsize=(3.95 * len(loaded), 3.9))
    if len(loaded) == 1:
        axes = [axes]

    # Method-specific offsets to avoid overlapping clusters (e.g., BM25 / BM25L / BM25+)
    base_offsets = {
        "BM25": (6, 9),
        "BM25L": (0, -14),
        "BM25+": (8, -14),
        "BM25F": (0, 9),
        "BM25+RM3": (0, 9),
        "Dense-HNSW": (0, 9),
        "LBM25": (-2, 10),
    }

    for ax, (title, df) in zip(axes, loaded):
        for _, row in df.iterrows():
            m = str(row["method"])
            lat = max(float(row["mean_latency_ms"]), 0.01)
            ndcg = float(row["ndcg@10"])
            mem = max(float(row["memory_mb"]), 50.0)
            size = 45.0 + (mem / 12.0)
            ax.scatter(
                lat,
                ndcg,
                s=size,
                color=METHOD_COLORS.get(m, "#475569"),
                alpha=0.88,
                edgecolors="#0f172a" if m == "LBM25" else "white",
                linewidths=1.3 if m == "LBM25" else 0.7,
                zorder=4 if m == "LBM25" else 3,
            )
            dx, dy = base_offsets.get(m, (0, 9))
            # Fine-tune crowded clusters per dataset
            if "SciFact" in title and m == "BM25":
                dx, dy = 22, 4
            elif "SciFact" in title and m == "BM25L":
                dx, dy = -4, 13
            elif "SciFact" in title and m == "BM25+":
                dx, dy = 14, -14
            elif "TREC-COVID" in title and m == "BM25":
                dx, dy = 18, 6
            elif "TREC-COVID" in title and m == "BM25L":
                dx, dy = -2, 12
            elif "TREC-COVID" in title and m == "BM25+":
                dx, dy = 14, -13
            elif "Dev" in title and m == "BM25+":
                dx, dy = 0, 11
            elif "Dev" in title and m == "BM25L":
                dx, dy = 0, -14
            ax.annotate(
                m,
                (lat, ndcg),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="center",
                fontsize=7.1,
                fontweight="bold" if m == "LBM25" else "normal",
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.72},
            )
        ax.set_xscale("log")
        ax.margins(x=0.22, y=0.20)
        ax.set_xlabel("Mean CPU Latency (ms/query, log)")
        ax.set_ylabel("NDCG@10")
        ax.set_title(title, fontsize=9.8, pad=10)

    fig.suptitle(
        "Accuracy vs. CPU Latency (marker area $\\propto$ RSS memory MB)",
        fontsize=11.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_fig(fig, "efficiency_tradeoff")


def plot_query_drift() -> None:
    drift_specs = [
        ("SciFact Test\n(300 q)", "stage3_scifact_lbm25_query_drift.csv"),
        ("TREC-COVID Test\n(50 q)", "stage4_trec-covid_lbm25_query_drift.csv"),
        ("MS MARCO Test\n(43 q)", "stage4_msmarco_test_lbm25_query_drift.csv"),
        ("MS MARCO Dev\n(6,980 q)", "stage4_msmarco_dev_lbm25_query_drift.csv"),
    ]
    rows = []
    for label, fname in drift_specs:
        p = RESULTS_DIR / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        col = "diff_ndcg@10" if "diff_ndcg@10" in df.columns else "delta_ndcg@10"
        if col not in df.columns:
            continue
        diffs = df[col].to_numpy()
        wins = int(np.sum(diffs > 1e-12))
        losses = int(np.sum(diffs < -1e-12))
        ties = int(len(diffs) - wins - losses)
        rows.append((label, wins, losses, ties, diffs))

    if not rows:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: stacked % of non-tie wins vs losses (and annotation of exact W/L/T)
    labels = [r[0] for r in rows]
    y = np.arange(len(rows))
    changed_totals = np.array([max(r[1] + r[2], 1) for r in rows], dtype=float)
    win_pct = np.array([100.0 * r[1] / t for r, t in zip(rows, changed_totals)])
    loss_pct = np.array([100.0 * r[2] / t for r, t in zip(rows, changed_totals)])

    ax1.barh(y, win_pct, color="#0d9488", label="Wins (LBM25 > BM25)")
    ax1.barh(y, loss_pct, left=win_pct, color="#e11d48", alpha=0.85, label="Losses (LBM25 < BM25)")
    ax1.axvline(50, color="#0f172a", linestyle="--", linewidth=0.9, alpha=0.6)
    for i, (_, w, l, t, _) in enumerate(rows):
        ax1.text(
            102,
            i,
            f"{w}W / {l}L / {t}T",
            va="center",
            ha="left",
            fontsize=7.8,
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85},
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlim(0, 140)
    ax1.set_xlabel("Share of Changed Queries (%)")
    ax1.set_title("Query Drift: Wins vs. Losses (NDCG@10)")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.45, -0.3), ncol=2, frameon=False)
    ax1.invert_yaxis()

    # Right: distribution of non-zero ΔNDCG@10
    nz_lists = [r[4][np.abs(r[4]) > 1e-12] for r in rows]
    ax2.axhline(0, color="#0f172a", linestyle="--", linewidth=0.9, alpha=0.7)
    bp = ax2.boxplot(
        [arr if len(arr) > 0 else np.array([0.0]) for arr in nz_lists],
        tick_labels=[lbl.split("\n")[0] for lbl in labels],
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.4},
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("#ccfbf1")
        patch.set_edgecolor("#0d9488")
    for med in bp["medians"]:
        med.set_color("#0f172a")
        med.set_linewidth(1.5)
    ax2.tick_params(axis="x", rotation=18)
    ax2.set_ylabel("$\\Delta$ NDCG@10 (LBM25 $-$ BM25)")
    ax2.set_title("Magnitude of Non-Zero Query Shifts")

    fig.tight_layout()
    save_fig(fig, "query_drift")


# ---------------------------------------------------------------------------
# LaTeX Tables
# ---------------------------------------------------------------------------


def write_table_grid() -> None:
    path = RESULTS_DIR / "stage2_scifact_train_grid_search.csv"
    if not path.exists():
        return
    df = pd.read_csv(path).sort_values(["tau", "k"])
    best_ndcg = float(df["ndcg@10"].max())

    lines = [
        "% Auto-generated by scripts/generate_thesis_assets.py — do not edit manually",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{LBM25 hyperparameter grid search on SciFact TRAIN (809 queries, $\\lambda=0.3$). Best NDCG@10 is bolded.}",
        "\\label{tab:scifact_grid}",
        "\\begin{tabular}{rrccccr}",
        "\\toprule",
        "$\\tau$ & $k$ & NDCG@10 & Recall@10 & Recall@100 & MRR & Avg. $|E|$ \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        ndcg = f"{r['ndcg@10']:.4f}"
        if abs(float(r["ndcg@10"]) - best_ndcg) < 1e-12:
            ndcg = f"\\textbf{{{ndcg}}}"
        lines.append(
            f"{r['tau']:.1f} & {int(r['k'])} & {ndcg} & {r['recall@10']:.4f} & "
            f"{r['recall@100']:.4f} & {r['mrr']:.4f} & {r['avg_expansion_terms']:.2f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    (TAB_DIR / "table_scifact_grid.tex").write_text("\n".join(lines), encoding="utf-8")


def write_table_lambda() -> None:
    path = RESULTS_DIR / "stage2_scifact_lambda_sensitivity.csv"
    if not path.exists():
        return
    df = pd.read_csv(path).sort_values("lambda")
    lines = [
        "% Auto-generated by scripts/generate_thesis_assets.py — do not edit manually",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{LBM25 sensitivity to interpolation weight $\\lambda$ on SciFact TEST (frozen $\\tau=0.2$, $k=3$).}",
        "\\label{tab:lambda_sensitivity}",
        "\\begin{tabular}{rcccc}",
        "\\toprule",
        "$\\lambda$ & NDCG@10 & Recall@10 & Recall@100 & MRR \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r['lambda']:.1f} & {r['ndcg@10']:.4f} & {r['recall@10']:.4f} & "
            f"{r['recall@100']:.4f} & {r['mrr']:.4f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    (TAB_DIR / "table_lambda_sensitivity.tex").write_text("\n".join(lines), encoding="utf-8")


def write_table_main_results() -> None:
    lines = [
        "% Auto-generated by scripts/generate_thesis_assets.py — do not edit manually",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\caption{Retrieval accuracy, mean CPU query latency (ms/query, including query encoding), and RSS memory (MB) across BEIR benchmarks. Best value per dataset and metric is bolded. Note: BM25F is N/A on MS MARCO because BEIR strips all passage \\texttt{title} fields.}",
        "\\label{tab:main_results}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccrr}",
        "\\toprule",
        "Dataset & Method & NDCG@10 & Recall@10 & Recall@100 & MRR & Latency (ms) & Memory (MB) \\\\",
        "\\midrule",
    ]

    wrote_any = False
    for idx, (_, label, fname) in enumerate(DATASET_SPECS):
        p = RESULTS_DIR / fname
        if not p.exists():
            continue
        if wrote_any:
            lines.append("\\midrule")
        wrote_any = True
        df = pd.read_csv(p)
        bests = {m: float(df[m].max()) for m, _ in METRICS}

        for r_i, (_, r) in enumerate(df.iterrows()):
            ds_cell = tex_escape(label) if r_i == 0 else ""
            method = tex_escape(r["method"])
            if r["method"] == "LBM25":
                method = f"\\textbf{{{method}}}"
            vals = []
            for m, _ in METRICS:
                v = float(r[m])
                s = f"{v:.4f}"
                if abs(v - bests[m]) < 1e-12:
                    s = f"\\textbf{{{s}}}"
                vals.append(s)
            lines.append(
                f"{ds_cell} & {method} & {' & '.join(vals)} & "
                f"{float(r['mean_latency_ms']):.2f} & {float(r['memory_mb']):.1f} \\\\"
            )

    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "",
    ]
    (TAB_DIR / "table_main_results.tex").write_text("\n".join(lines), encoding="utf-8")


def write_table_significance() -> None:
    sig_specs = [
        ("SciFact Test", "stage3_scifact_lbm25_vs_all_significance.csv"),
        ("TREC-COVID Test", "stage4_trec-covid_lbm25_vs_all_significance.csv"),
        ("MS MARCO Test", "stage4_msmarco_test_lbm25_vs_all_significance.csv"),
        ("MS MARCO Test", "stage4_msmarco_test_significance.csv"),
        ("MS MARCO Dev", "stage4_msmarco_dev_lbm25_vs_all_significance.csv"),
        ("MS MARCO Dev", "stage4_msmarco_dev_significance.csv"),
    ]
    seen_ds = set()
    frames = []
    for ds_label, fname in sig_specs:
        if ds_label in seen_ds:
            continue
        p = RESULTS_DIR / fname
        if p.exists():
            df = pd.read_csv(p)
            df = df.copy()
            df["_ds_label"] = ds_label
            frames.append(df)
            seen_ds.add(ds_label)
    if not frames:
        return

    all_df = pd.concat(frames, ignore_index=True)
    lines = [
        "% Auto-generated by scripts/generate_thesis_assets.py — do not edit manually",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\caption{Paired statistical significance of LBM25 vs. baselines ($\\alpha = 0.05$). Positive $\\Delta$ favors LBM25. $d_z$: Cohen's effect size; $r$: matched-pairs rank-biserial correlation. Significant $p < 0.05$ values are marked with $^*$.}",
        "\\label{tab:significance}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lllrrrrrr}",
        "\\toprule",
        "Dataset & Comparison & Metric & $\\Delta$ Mean & $t$ $p$-val & $d_z$ & Wilcox. $p$ & $r$ & W / L / T \\\\",
        "\\midrule",
    ]
    prev_ds = None
    for _, r in all_df.iterrows():
        ds = str(r["_ds_label"])
        if prev_ds is not None and ds != prev_ds:
            lines.append("\\midrule")
        ds_cell = tex_escape(ds) if ds != prev_ds else ""
        prev_ds = ds
        comp = f"LBM25 vs {tex_escape(r['method_b'])}"
        tp = fmt_pval(float(r["t_pvalue"])) + ("$^*$" if bool(r["t_significant"]) else "")
        wp = fmt_pval(float(r["wilcoxon_pvalue"])) + ("$^*$" if bool(r["wilcoxon_significant"]) else "")
        wlt = f"{int(r['wins'])}/{int(r['losses'])}/{int(r['ties'])}"
        lines.append(
            f"{ds_cell} & {comp} & {tex_escape(r['metric'])} & "
            f"{float(r['mean_diff']):+.4f} & {tp} & {float(r['cohens_dz']):+.3f} & "
            f"{wp} & {float(r['rank_biserial_r']):+.3f} & {wlt} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "",
    ]
    (TAB_DIR / "table_significance.tex").write_text("\n".join(lines), encoding="utf-8")


def write_table_drift() -> None:
    drift_specs = [
        ("SciFact Test", "stage3_scifact_lbm25_query_drift.csv"),
        ("TREC-COVID Test", "stage4_trec-covid_lbm25_query_drift.csv"),
        ("MS MARCO Test", "stage4_msmarco_test_lbm25_query_drift.csv"),
        ("MS MARCO Dev", "stage4_msmarco_dev_lbm25_query_drift.csv"),
    ]
    lines = [
        "% Auto-generated by scripts/generate_thesis_assets.py — do not edit manually",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Per-query drift summary (LBM25 vs. BM25 on NDCG@10).}",
        "\\label{tab:drift_summary}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Dataset & Queries & Wins & Losses & Ties & Avg. Gain & Avg. Loss \\\\",
        "\\midrule",
    ]
    for label, fname in drift_specs:
        p = RESULTS_DIR / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        col = "diff_ndcg@10" if "diff_ndcg@10" in df.columns else "delta_ndcg@10"
        if col not in df.columns:
            continue
        diffs = df[col].to_numpy()
        wins = diffs[diffs > 1e-12]
        losses = diffs[diffs < -1e-12]
        ties = len(diffs) - len(wins) - len(losses)
        avg_g = f"{float(np.mean(wins)):+.4f}" if len(wins) else "0.0000"
        avg_l = f"{float(np.mean(losses)):+.4f}" if len(losses) else "0.0000"
        lines.append(
            f"{tex_escape(label)} & {len(diffs)} & {len(wins)} & {len(losses)} & "
            f"{ties} & {avg_g} & {avg_l} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    (TAB_DIR / "table_drift_summary.tex").write_text("\n".join(lines), encoding="utf-8")


def write_master_tex() -> None:
    content = "\n".join(
        [
            "% Include all auto-generated LBM25 thesis tables (requires booktabs + graphicx)",
            "\\input{table_scifact_grid.tex}",
            "\\input{table_lambda_sensitivity.tex}",
            "\\input{table_main_results.tex}",
            "\\input{table_significance.tex}",
            "\\input{table_drift_summary.tex}",
            "",
        ]
    )
    (TAB_DIR / "all_tables.tex").write_text(content, encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    plot_grid_search_heatmap()
    plot_lambda_sensitivity()
    plot_benchmark_comparison()
    plot_efficiency_tradeoff()
    plot_query_drift()

    write_table_grid()
    write_table_lambda()
    write_table_main_results()
    write_table_significance()
    write_table_drift()
    write_master_tex()

    figs = sorted(p.name for p in FIG_DIR.iterdir())
    tabs = sorted(p.name for p in TAB_DIR.iterdir())
    print(f"Generated {len(figs)} figure files in {FIG_DIR}:")
    for f in figs:
        print(f"  - {f}")
    print(f"Generated {len(tabs)} LaTeX table files in {TAB_DIR}:")
    for t in tabs:
        print(f"  - {t}")


if __name__ == "__main__":
    main()
