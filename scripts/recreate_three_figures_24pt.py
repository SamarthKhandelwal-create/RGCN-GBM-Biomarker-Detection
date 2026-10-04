import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from src.training.biomarker_labels import load_node_labels
from src.training.train_baselines import HierarchicalNNClassifier, build_node_matrix, load_graph

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTDIR = RESULTS / "publication_figures" / "figures_24pt"
OUTDIR.mkdir(parents=True, exist_ok=True)

FONT = 24


def _build_folds(y, folds=10, seed=42):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(skf.split(np.arange(len(y)), y))


def _oof_rf(X, y, folds_idx, seed=42):
    oof = np.zeros(len(y), dtype=np.float64)
    for i, (tr, te) in enumerate(folds_idx, start=1):
        rf = RandomForestClassifier(n_estimators=300, max_depth=12, n_jobs=-1, random_state=seed + i)
        rf.fit(X[tr], y[tr])
        oof[te] = rf.predict_proba(X[te])[:, 1]
    return oof

def _load_graph_oof(d: Path, labels: np.ndarray, p_rf_node: np.ndarray):
    """Pooled OOF scores from train_cross_validation.py, with the CNV-RF score for the same nodes."""
    for f in ("all_fold_scores.npy", "all_fold_labels.npy", "all_fold_node_indices.npy"):
        if not (d / f).exists():
            raise FileNotFoundError(f"Missing {d / f}; run src/training/train_cross_validation.py first")
    scores = np.load(d / "all_fold_scores.npy").astype(np.float64)
    y = np.load(d / "all_fold_labels.npy").astype(int)
    node_idx = np.load(d / "all_fold_node_indices.npy").astype(np.int64)
    if not np.array_equal(y, labels[node_idx]):
        raise ValueError(f"Labels in {d} do not match the current node labels")
    return scores, y, p_rf_node[node_idx]


def _oof_model(name, X, y, folds_idx, seed=42):
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in folds_idx:
        if name == "Random Forest":
            m = RandomForestClassifier(n_estimators=300, max_depth=12, n_jobs=-1, random_state=seed)
        elif name == "Logistic Regression":
            m = LogisticRegression(max_iter=3000, random_state=seed, class_weight="balanced")
        elif name == "KNN":
            m = KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1)
        elif name == "Hierarchical NN":
            m = HierarchicalNNClassifier(input_dim=X.shape[1], epochs=80, seed=seed)
        else:
            raise ValueError(name)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def make_auc_curve():
    seed = 42
    alpha = 0.5

    data = load_graph(RESULTS / "hetero_graph_GBM.pt")
    labels, _ = load_node_labels()
    labels = labels.astype(int)
    folds_idx = _build_folds(labels, folds=10, seed=seed)

    x_base = build_node_matrix(data, include_structural=False, node2vec_emb=None)

    cnv_vec_path = RESULTS / "node_cnv_vector.csv"
    if not cnv_vec_path.exists():
        raise FileNotFoundError("Missing results/node_cnv_vector.csv")
    cnv_vec = pd.read_csv(cnv_vec_path)["cnv_mean"].astype(float).to_numpy().reshape(-1, 1)

    x_tab = np.concatenate([x_base, cnv_vec], axis=1)
    p_cnv_rf_node = _oof_rf(x_tab, labels, folds_idx, seed=seed)

    # Written by train_cross_validation.py --model {rgcn,gat,gcn} --outdir results/cv_results_<model>.
    # Its folds use the same StratifiedKFold seed as _build_folds, so each node's CNV-RF score is out-of-fold too.
    graph_dirs = {
        "RGCN": RESULTS / "cv_results_rgcn",
        "GAT": RESULTS / "cv_results_gat",
        "GCN": RESULTS / "cv_results_gcn",
    }

    base_scores = {}
    y_refs = {}
    rf_branch = {}
    for name, d in graph_dirs.items():
        base_scores[name], y_refs[name], rf_branch[name] = _load_graph_oof(d, labels, p_cnv_rf_node)

    for name in ["Random Forest", "Logistic Regression", "KNN", "Hierarchical NN"]:
        base_scores[name] = _oof_model(name, x_base, labels, folds_idx, seed=seed)
        y_refs[name] = labels
        rf_branch[name] = p_cnv_rf_node

    curves = []
    for name, p_base in base_scores.items():
        y_ref = y_refs[name]
        p_rf = rf_branch[name]
        p_fused = alpha * p_base + (1.0 - alpha) * p_rf
        fpr, tpr, _ = roc_curve(y_ref, p_fused)
        curves.append((name, fpr, tpr, float(auc(fpr, tpr))))

    curves.sort(key=lambda x: x[3], reverse=True)

    fig, ax = plt.subplots(figsize=(7.45, 5.35), facecolor="white")
    for name, fpr, tpr, a in curves:
        lw = 3.6 if name == "RGCN" else 2.4
        ax.plot(fpr, tpr, lw=lw, label=f"{name} + CNV-RF (AUC={a:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Classifier")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False Positive Rate", fontsize=FONT)
    ax.set_ylabel("True Positive Rate", fontsize=FONT)
    ax.set_title(f"AUC-ROC: each model + CNV-RF (α={alpha})", fontsize=FONT)
    ax.tick_params(axis="both", labelsize=FONT)
    ax.grid(alpha=0.22)
    ax.legend(loc="lower right", fontsize=FONT * 0.4, frameon=True)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.9, bottom=0.13)

    png = OUTDIR / "auc_curve_24pt.png"
    pdf = OUTDIR / "auc_curve_24pt.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)

    return png, pdf


def make_cox_forest():
    cox_path = RESULTS / "survival" / "top5_rgcn_survival" / "top5_rgcn_cox_detailed.csv"
    if not cox_path.exists():
        raise FileNotFoundError(f"Missing {cox_path}")

    df = pd.read_csv(cox_path).copy()
    df = df.sort_values("hr", ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.31, 7.13), facecolor="white")

    y = np.arange(len(df))
    for i, row in df.iterrows():
        ax.plot([row["hr_low"], row["hr_high"]], [i, i], color="#2E86C1", lw=3)
        ax.scatter(row["hr"], i, color="#D62728", s=120, zorder=3)

    ax.axvline(1.0, color="gray", linestyle="--", lw=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels(df["biomarker"].tolist(), fontsize=FONT)
    ax.invert_yaxis()
    ax.set_xlabel("Hazard Ratio (95% CI)", fontsize=FONT)
    ax.tick_params(axis="x", labelsize=FONT)
    ax.grid(axis="x", alpha=0.2)

    fig.subplots_adjust(left=0.2, right=0.98, top=0.96, bottom=0.12)
    png = OUTDIR / "cox_regression_24pt.png"
    pdf = OUTDIR / "cox_regression_24pt.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)

    return png, pdf


def _load_km_inputs():
    surv_dir = RESULTS / "survival" / "top5_rgcn_survival"
    summary_csv = surv_dir / "top5_rgcn_survival_summary.csv"
    rank6_csv = surv_dir / "rank6_replacement_survival_summary.csv"
    expr_path = ROOT / "data" / "external" / "CGGA_microRNA_198_expression.txt"
    clin_path = ROOT / "data" / "external" / "CGGA_microRNA_198_clinical.txt"

    summary = pd.read_csv(summary_csv).copy()
    expr = pd.read_csv(expr_path, sep="\t").set_index(pd.read_csv(expr_path, sep="\t").columns[0])
    clin = pd.read_csv(clin_path, sep="\t")[["CGGA_ID", "OS", "Censor (alive=0; dead=1)"]].copy()
    clin = clin.rename(columns={"CGGA_ID": "sample", "OS": "time", "Censor (alive=0; dead=1)": "event"})
    clin["sample"] = clin["sample"].astype(str)
    clin["time"] = pd.to_numeric(clin["time"], errors="coerce")
    clin["event"] = pd.to_numeric(clin["event"], errors="coerce")
    clin = clin.dropna(subset=["time", "event"])
    clin = clin[clin["time"] > 0].copy()

    top5 = summary.head(5).copy().reset_index(drop=True)
    dup_mask = top5.duplicated(subset=["expression_row"], keep="first")
    if dup_mask.any() and rank6_csv.exists():
        rank6 = pd.read_csv(rank6_csv)
        if not rank6.empty:
            replace_idx = int(np.where(dup_mask.to_numpy())[0][0])
            r = rank6.iloc[0].copy()
            for c in top5.columns:
                if c not in r.index:
                    r[c] = np.nan
            top5.loc[replace_idx] = r[top5.columns]

    return top5, expr, clin


def _build_analysis_df(expr_df, clin_df, row_id):
    values = pd.to_numeric(expr_df.loc[row_id], errors="coerce")
    d = pd.DataFrame({"sample": values.index.astype(str), "expression": values.values})
    d = d.merge(clin_df, on="sample", how="inner").dropna(subset=["expression", "time", "event"])
    med = d["expression"].median()
    d["group"] = (d["expression"] > med).astype(int)
    return d


def make_km_panel():
    top5, expr, clin = _load_km_inputs()

    fig, axes = plt.subplots(3, 2, figsize=(11.15, 10.75), facecolor="white")
    axes = axes.flatten()

    high_color = "#d62728"
    low_color = "#1f77b4"
    slots = [0, 1, 2, 3, 4]

    kmf = KaplanMeierFitter()
    for i, row in top5.iterrows():
        ax = axes[slots[i]]
        biomarker = str(row["biomarker"])
        expression_row = str(row["expression_row"])

        m = _build_analysis_df(expr, clin, expression_row)
        high_mask = m["group"] == 1
        low_mask = ~high_mask

        kmf.fit(m.loc[high_mask, "time"], m.loc[high_mask, "event"], label="High expression")
        kmf.plot_survival_function(ax=ax, ci_show=False, color=high_color, linewidth=3.4)

        kmf.fit(m.loc[low_mask, "time"], m.loc[low_mask, "event"], label="Low expression")
        kmf.plot_survival_function(ax=ax, ci_show=False, color=low_color, linewidth=3.4)

        hr = float(row["hr"])
        hr_low = float(row["hr_low"])
        hr_high = float(row["hr_high"])

        ax.text(
            0.03,
            0.06,
            f"HR {hr:.2f} ({hr_low:.2f}-{hr_high:.2f})",
            transform=ax.transAxes,
            fontsize=FONT,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#b0b0b0"},
        )

        ax.set_title(biomarker, fontsize=FONT, fontweight="bold", pad=4)
        ax.set_xlabel("Overall survival (days)", fontsize=FONT)
        ax.set_ylabel("Survival probability", fontsize=FONT)
        ax.set_ylim(0.12, 1.02)
        ax.grid(True, alpha=0.22, linewidth=0.7)
        ax.tick_params(labelsize=FONT)

        leg = ax.get_legend()
        if leg is not None:
            leg.remove()

    info_ax = axes[5]
    info_ax.set_xlim(0, 1)
    info_ax.set_ylim(0, 1)
    info_ax.axis("off")
    info_ax.plot([], [], color=high_color, linewidth=3.6, label="High expression")
    info_ax.plot([], [], color=low_color, linewidth=3.6, label="Low expression")
    info_ax.legend(loc="upper left", frameon=False, fontsize=FONT)
    info_ax.text(
        0.0,
        0.58,
        "Top-5 RGCN biomarkers\nMedian expression split",
        fontsize=FONT,
        va="top",
        clip_on=True,
    )

    fig.suptitle("Kaplan-Meier Survival Curves: Top 5 RGCN Biomarkers", fontsize=FONT, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.07, wspace=0.28, hspace=0.44)

    png = OUTDIR / "kaplan_meier_24pt.png"
    pdf = OUTDIR / "kaplan_meier_24pt.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)

    return png, pdf


def main():
    auc_png, auc_pdf = make_auc_curve()
    cox_png, cox_pdf = make_cox_forest()
    km_png, km_pdf = make_km_panel()

    print(f"Saved: {auc_png}")
    print(f"Saved: {auc_pdf}")
    print(f"Saved: {cox_png}")
    print(f"Saved: {cox_pdf}")
    print(f"Saved: {km_png}")
    print(f"Saved: {km_pdf}")


if __name__ == "__main__":
    main()
