import warnings
warnings.filterwarnings('ignore')

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from src.training.biomarker_labels import load_node_labels
from src.training.train_baselines import (
    HierarchicalNNClassifier,
    XGBClassifier,
    build_node_matrix,
    load_graph,
)


def build_folds(labels: np.ndarray, folds: int, seed: int):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(skf.split(np.arange(len(labels)), labels))


def compute_cnv_rf_oof(X_tab: np.ndarray, y: np.ndarray, folds_idx, seed: int):
    oof = np.zeros(len(y), dtype=np.float64)
    for fold_id, (train_idx, test_idx) in enumerate(folds_idx, start=1):
        rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            n_jobs=-1,
            random_state=seed + fold_id,
        )
        rf.fit(X_tab[train_idx], y[train_idx])
        oof[test_idx] = rf.predict_proba(X_tab[test_idx])[:, 1]
    return oof


def load_graph_oof(d: Path, labels: np.ndarray, p_rf_node: np.ndarray):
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


def compute_classical_oof(model_name: str, X: np.ndarray, y: np.ndarray, folds_idx, seed: int):
    oof = np.zeros(len(y), dtype=np.float64)
    for fold_id, (train_idx, test_idx) in enumerate(folds_idx, start=1):
        if model_name == "Random Forest":
            model = RandomForestClassifier(n_estimators=300, max_depth=12, n_jobs=-1, random_state=seed)
        elif model_name == "Logistic Regression":
            model = LogisticRegression(max_iter=3000, random_state=seed, class_weight="balanced")
        elif model_name == "KNN":
            model = KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1)
        elif model_name == "Hierarchical NN":
            model = HierarchicalNNClassifier(input_dim=X.shape[1], epochs=80, seed=seed)
        elif model_name == "XGBoost":
            if XGBClassifier is None:
                raise RuntimeError("XGBoost is unavailable in this environment")
            pos = float(np.sum(y[train_idx] == 1))
            neg = float(np.sum(y[train_idx] == 0))
            model = XGBClassifier(
                n_estimators=350,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=seed,
                n_jobs=-1,
                scale_pos_weight=neg / max(pos, 1.0),
            )
        else:
            raise ValueError(f"Unsupported model: {model_name}")

        model.fit(X[train_idx], y[train_idx])
        oof[test_idx] = model.predict_proba(X[test_idx])[:, 1]
    return oof


def main():
    seed = 42
    folds = 10
    alpha = 0.5  # common late-fusion weight for all comparators

    data = load_graph("results/hetero_graph_GBM.pt")
    labels, _ = load_node_labels()
    labels = labels.astype(int)
    folds_idx = build_folds(labels, folds=folds, seed=seed)

    # Feature matrices
    X_base = build_node_matrix(data, include_structural=False, node2vec_emb=None)

    cnv_vec_path = Path("results/node_cnv_vector.csv")
    if not cnv_vec_path.exists():
        raise FileNotFoundError(
            "Missing results/node_cnv_vector.csv. Run src/preprocessing/fetch_cnv_from_xena.py and src/graph/build_cnv_fusion_graphs.py first."
        )
    cnv_df = pd.read_csv(cnv_vec_path)
    cnv_vec = cnv_df["cnv_mean"].astype(float).to_numpy().reshape(-1, 1)
    if cnv_vec.shape[0] != X_base.shape[0]:
        raise ValueError(f"CNV vector length mismatch: cnv={cnv_vec.shape[0]} nodes={X_base.shape[0]}")

    X_tab = np.concatenate([X_base, cnv_vec], axis=1)

    print("Computing shared node-level CNV-RF branch OOF scores...")
    p_cnv_rf_node = compute_cnv_rf_oof(X_tab, labels, folds_idx, seed=seed)

    # Graph comparators: OOF scores written by train_cross_validation.py --model {rgcn,gat,gcn}
    # --outdir results/cv_results_<model>. Its folds use the same StratifiedKFold seed as
    # build_folds, so each node's CNV-RF score is out-of-fold too.
    graph_dirs = {
        "RGCN": Path("results/cv_results_rgcn"),
        "GAT": Path("results/cv_results_gat"),
        "GCN": Path("results/cv_results_gcn"),
    }

    base_scores = {}
    rf_branch_scores = {}
    y_refs = {}
    for name, d in graph_dirs.items():
        base_scores[name], y_refs[name], rf_branch_scores[name] = load_graph_oof(d, labels, p_cnv_rf_node)

    # Classical comparators rerun OOF
    for model_name in ["Random Forest", "Logistic Regression", "KNN", "Hierarchical NN"]:
        print(f"Computing OOF for {model_name}...")
        base_scores[model_name] = compute_classical_oof(model_name, X_base, labels, folds_idx, seed=seed)
        rf_branch_scores[model_name] = p_cnv_rf_node

    if XGBClassifier is not None:
        try:
            print("Computing OOF for XGBoost...")
            base_scores["XGBoost"] = compute_classical_oof("XGBoost", X_base, labels, folds_idx, seed=seed)
            rf_branch_scores["XGBoost"] = p_cnv_rf_node
        except Exception as ex:
            print(f"Skipping XGBoost: {ex}")

    # Apply common CNV+RF late-fusion wrapper to all comparators
    fused_scores = {}
    for model_name, p_base in base_scores.items():
        p_rf = rf_branch_scores[model_name]
        if len(p_rf) != len(p_base):
            raise ValueError(f"Wrapper branch length mismatch for {model_name}: base={len(p_base)} rf={len(p_rf)}")
        fused_scores[model_name] = alpha * p_base + (1.0 - alpha) * p_rf

    # Plot ROC curves
    curves = []
    for model_name, p_fused in fused_scores.items():
        y_ref = y_refs.get(model_name, labels)
        fpr, tpr, _ = roc_curve(y_ref, p_fused)
        curves.append((model_name, fpr, tpr, float(auc(fpr, tpr))))
    curves.sort(key=lambda x: x[3], reverse=True)

    outdir = Path("results/publication_figures")
    outdir.mkdir(parents=True, exist_ok=True)
    out_png = outdir / "final_aucroc_all_models_common_cnv_rf_latefusion.png"
    out_pdf = outdir / "final_aucroc_all_models_common_cnv_rf_latefusion.pdf"
    out_csv = outdir / "final_aucroc_all_models_common_cnv_rf_latefusion.csv"

    plt.figure(figsize=(12.8, 9.2))
    for model_name, fpr, tpr, model_auc in curves:
        if model_name == "RGCN":
            plt.plot(fpr, tpr, lw=3.8, color="#d62728", label=f"{model_name} + CNV-RF (AUC={model_auc:.3f})", zorder=6)
        else:
            plt.plot(fpr, tpr, lw=2.2, alpha=0.93, label=f"{model_name} + CNV-RF (AUC={model_auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Classifier")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("AUC-ROC Curves: All Comparators with Common CNV+RF Late-Fusion Wrapper")
    plt.grid(alpha=0.22)
    plt.legend(loc="lower right", fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()

    table = pd.DataFrame([
        {"model": model_name, "auc_roc": model_auc, "alpha": alpha}
        for model_name, _, _, model_auc in curves
    ])
    table.to_csv(out_csv, index=False)

    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_csv}")
    print(f"Top model: {curves[0][0]} AUC={curves[0][3]:.4f}")


if __name__ == "__main__":
    main()
