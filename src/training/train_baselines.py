#!/usr/bin/env python3
"""Baseline comparison for direct biomarker node classification.

Models in this script:
- Random Forest
- Logistic Regression
- K-Nearest Neighbors
- XGBoost (if installed)
- Node2Vec + Logistic Regression (if Node2Vec backend available)
- Hierarchical Neural Network (PyTorch MLP)
"""

import argparse
import random
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier

from src.training.biomarker_labels import load_node_labels
from src.utils.metrics import compute_metrics, find_best_threshold, seed_everything

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from torch_geometric.nn import Node2Vec
except ImportError:
    Node2Vec = None

try:
    from node2vec import Node2Vec as N2VPackage
except ImportError:
    N2VPackage = None


def load_graph(graph_path):
    return torch.load(graph_path, weights_only=False)


def build_structural_node_features(num_nodes, edge_index):
    g = nx.Graph()
    g.add_nodes_from(range(num_nodes))
    g.add_edges_from(edge_index.T.tolist())

    degree = nx.degree_centrality(g)
    betweenness = nx.betweenness_centrality(g, k=min(500, num_nodes), seed=42)
    try:
        eigen = nx.eigenvector_centrality(g, max_iter=2000)
    except Exception:
        eigen = {n: 0.0 for n in g.nodes()}

    return np.stack(
        [
            np.array([degree.get(i, 0.0) for i in range(num_nodes)], dtype=np.float32),
            np.array([betweenness.get(i, 0.0) for i in range(num_nodes)], dtype=np.float32),
            np.array([eigen.get(i, 0.0) for i in range(num_nodes)], dtype=np.float32),
        ],
        axis=1,
    )


class HierarchicalNNClassifier:
    def __init__(self, input_dim, hidden_dims=(256, 128, 64), dropout=0.4, lr=1e-3, epochs=120, batch_size=256, seed=42):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None

    def _build_model(self):
        layers = []
        in_dim = self.input_dim
        for hid in self.hidden_dims:
            layers.extend(
                [
                    torch.nn.Linear(in_dim, hid),
                    torch.nn.BatchNorm1d(hid),
                    torch.nn.LeakyReLU(0.2),
                    torch.nn.Dropout(self.dropout),
                ]
            )
            in_dim = hid
        layers.append(torch.nn.Linear(in_dim, 1))
        return torch.nn.Sequential(*layers)

    def fit(self, X_train, y_train):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.model = self._build_model().to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)

        pos = float(np.sum(y_train == 1))
        neg = float(np.sum(y_train == 0))
        pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=self.device)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        X = torch.tensor(X_train, dtype=torch.float32)
        y = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
        ds = torch.utils.data.TensorDataset(X, y)
        dl = torch.utils.data.DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        for _ in range(self.epochs):
            for xb, yb in dl:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                opt.zero_grad()
                logits = self.model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, X_test):
        self.model.eval()
        with torch.no_grad():
            x = torch.tensor(X_test, dtype=torch.float32, device=self.device)
            probs = torch.sigmoid(self.model(x)).cpu().numpy().reshape(-1)
        return np.column_stack([1.0 - probs, probs])

    def predict(self, X_test):
        probs = self.predict_proba(X_test)[:, 1]
        return (probs >= 0.5).astype(int)


def compute_node2vec_embeddings(num_nodes, edge_index, dim=64, epochs=30, seed=42):
    if Node2Vec is None and N2VPackage is None:
        print("Node2Vec backends unavailable; skipping Node2Vec baseline.")
        return None

    torch.manual_seed(seed)
    np.random.seed(seed)

    if Node2Vec is not None:
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = Node2Vec(
                edge_index=torch.tensor(edge_index, dtype=torch.long),
                embedding_dim=dim,
                walk_length=20,
                context_size=10,
                walks_per_node=10,
                num_negative_samples=1,
                p=1.0,
                q=1.0,
                sparse=True,
            ).to(device)
            loader = model.loader(batch_size=256, shuffle=True, num_workers=0)
            optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)

            model.train()
            for _ in range(epochs):
                for pos_rw, neg_rw in loader:
                    optimizer.zero_grad()
                    loss = model.loss(pos_rw.to(device), neg_rw.to(device))
                    loss.backward()
                    optimizer.step()

            return model.embedding.weight.detach().cpu().numpy().astype(np.float32)
        except ImportError:
            print("PyG Node2Vec backend unavailable at runtime; falling back to node2vec package.")

    if N2VPackage is None:
        print("node2vec package fallback unavailable; skipping Node2Vec baseline.")
        return None

    g = nx.Graph()
    g.add_nodes_from(range(num_nodes))
    g.add_edges_from(edge_index.T.tolist())
    node2vec = N2VPackage(g, dimensions=dim, walk_length=20, num_walks=15, workers=1, p=1.0, q=1.0, seed=seed)
    model = node2vec.fit(window=10, min_count=1, batch_words=128)

    emb = np.zeros((num_nodes, dim), dtype=np.float32)
    for n in range(num_nodes):
        emb[n] = model.wv[str(n)] if str(n) in model.wv else 0.0
    return emb


def build_node_matrix(data, include_structural=False, node2vec_emb=None, structural_edge_index=None):
    parts = [data.x.cpu().numpy().astype(np.float32)]
    if include_structural:
        edge_idx = structural_edge_index if structural_edge_index is not None else data.edge_index.cpu().numpy()
        parts.append(build_structural_node_features(int(data.num_nodes), edge_idx))
    if node2vec_emb is not None:
        parts.append(node2vec_emb.astype(np.float32))
    return np.concatenate(parts, axis=1)


def train_evaluate_baseline(model, X_train, y_train, X_test, y_test, seed=42):
    """Fit on the inner fitting split, calibrate on the inner validation split.

    The model is deliberately NOT refit on train+val after threshold selection.
    Refitting would mean the calibrated threshold was chosen for a different
    model than the one that produces test scores, and it would make this
    protocol inconsistent with the graph trainers (which select their threshold
    and early-stopping checkpoint on the same held-out validation split).
    """
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    fit_idx, val_idx = next(splitter.split(X_train, y_train))

    model.fit(X_train[fit_idx], y_train[fit_idx])
    val_scores = model.predict_proba(X_train[val_idx])[:, 1]
    threshold = find_best_threshold(y_train[val_idx], val_scores)

    y_scores = model.predict_proba(X_test)[:, 1]
    y_pred = (y_scores >= threshold).astype(int)
    metrics = compute_metrics(y_test, y_pred, y_scores)
    metrics["threshold"] = threshold
    return metrics


def run_cv(data, labels, model_builder, folds=10, seed=42, include_structural=False, use_node2vec=False):
    seed_everything(seed)

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    fold_results = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(np.arange(len(labels)), labels), start=1):
        train_mask = np.zeros(len(labels), dtype=bool)
        train_mask[train_idx] = True

        edge_arr = data.edge_index.cpu().numpy()
        keep = train_mask[edge_arr[0]] & train_mask[edge_arr[1]]
        train_edge_index = edge_arr[:, keep]

        n2v_emb = None
        if use_node2vec:
            n2v_emb = compute_node2vec_embeddings(
                num_nodes=int(data.num_nodes),
                edge_index=train_edge_index,
                dim=64,
                epochs=30,
                seed=seed + fold_idx,
            )
            if n2v_emb is None:
                raise RuntimeError("Node2Vec embeddings unavailable for this environment.")
            if n2v_emb is not None:
                # Keep test-node embeddings neutral in strict train-only embedding mode.
                n2v_emb[~train_mask] = 0.0

        node_matrix = build_node_matrix(
            data,
            include_structural=include_structural,
            node2vec_emb=n2v_emb,
            structural_edge_index=train_edge_index if include_structural else None,
        )

        model = model_builder(node_matrix.shape[1])
        metrics = train_evaluate_baseline(
            model,
            node_matrix[train_idx],
            labels[train_idx],
            node_matrix[test_idx],
            labels[test_idx],
            seed=seed + fold_idx,
        )
        fold_results.append(metrics)
        print(f"  Fold {fold_idx}/{folds}: ROC-AUC={metrics['roc_auc']:.4f}, F1={metrics['f1']:.4f}")

    return fold_results


def resolve_rgcn_results_path(rgcn_results_dir):
    if rgcn_results_dir:
        base = Path(rgcn_results_dir)
        candidate = base / "fold_results.csv"
        node_idx = base / "all_fold_node_indices.npy"
        return candidate if candidate.exists() and node_idx.exists() else None

    primary_dir = Path("results/cv_results")
    fallback_dir = Path("results/cv_results_prod")

    primary = primary_dir / "fold_results.csv"
    fallback = fallback_dir / "fold_results.csv"

    if primary.exists() and (primary_dir / "all_fold_node_indices.npy").exists():
        return primary
    if fallback.exists() and (fallback_dir / "all_fold_node_indices.npy").exists():
        return fallback
    return None


def main():
    parser = argparse.ArgumentParser(description="Node-level biomarker baseline benchmark")
    parser.add_argument("--graph-path", default="results/hetero_graph_GBM.pt")
    parser.add_argument("--outdir", default="results/baseline_comparison")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-structural-features", action="store_true")
    parser.add_argument(
        "--rgcn-results-dir",
        default=None,
        help="Directory containing graph-model node-classification fold_results.csv",
    )
    parser.add_argument("--node-mapping-path", default="results/node_mapping.json")
    parser.add_argument("--biomarkers-path", default="data/known_gbm_biomarkers.json")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Loading graph and node labels...")
    data = load_graph(args.graph_path)
    labels, stats = load_node_labels(
        node_mapping_path=args.node_mapping_path,
        biomarkers_path=args.biomarkers_path,
    )
    if int(data.num_nodes) != len(labels):
        raise ValueError(f"Node label length mismatch: graph={data.num_nodes}, labels={len(labels)}")

    print(f"  Nodes: {data.num_nodes}, Edges: {data.edge_index.shape[1]}, Features: {data.x.shape[1]}")
    print(f"  Positives: {stats['num_positive']}, Negatives: {stats['num_negative']}")

    results = {}

    print("\nRandom Forest\n---------------")
    results["Random Forest"] = run_cv(
        data,
        labels,
        lambda _in_dim: RandomForestClassifier(n_estimators=300, max_depth=12, n_jobs=-1, random_state=args.seed),
        folds=args.folds,
        seed=args.seed,
        include_structural=args.include_structural_features,
    )

    print("\nLogistic Regression\n-------------------")
    results["Logistic Regression"] = run_cv(
        data,
        labels,
        lambda _in_dim: LogisticRegression(max_iter=3000, random_state=args.seed, class_weight="balanced"),
        folds=args.folds,
        seed=args.seed,
        include_structural=args.include_structural_features,
    )

    print("\nK-Nearest Neighbors\n-------------------")
    results["KNN"] = run_cv(
        data,
        labels,
        lambda _in_dim: KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1),
        folds=args.folds,
        seed=args.seed,
        include_structural=args.include_structural_features,
    )

    if XGBClassifier is not None:
        print("\nXGBoost\n-------")
        pos = float(np.sum(labels == 1))
        neg = float(np.sum(labels == 0))
        scale_pos_weight = neg / max(pos, 1.0)
        results["XGBoost"] = run_cv(
            data,
            labels,
            lambda _in_dim: XGBClassifier(
                n_estimators=350,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=args.seed,
                n_jobs=-1,
                scale_pos_weight=scale_pos_weight,
            ),
            folds=args.folds,
            seed=args.seed,
            include_structural=args.include_structural_features,
        )
    else:
        print("\nXGBoost not installed; skipping XGBoost baseline.")

    print("\nNode2Vec + Logistic Regression\n------------------------------")
    try:
        results["Node2Vec + LR"] = run_cv(
            data,
            labels,
            lambda _in_dim: LogisticRegression(max_iter=3000, random_state=args.seed, class_weight="balanced"),
            folds=args.folds,
            seed=args.seed,
            include_structural=args.include_structural_features,
            use_node2vec=True,
        )
    except RuntimeError:
        print("Node2Vec embeddings unavailable; skipping Node2Vec + LR.")

    print("\nHierarchical Neural Network\n---------------------------")
    results["Hierarchical NN"] = run_cv(
        data,
        labels,
        lambda in_dim: HierarchicalNNClassifier(input_dim=in_dim, epochs=120, seed=args.seed),
        folds=args.folds,
        seed=args.seed,
        include_structural=args.include_structural_features,
    )

    rgcn_path = resolve_rgcn_results_path(args.rgcn_results_dir)
    if rgcn_path is not None:
        rgcn_df = pd.read_csv(rgcn_path)
        results["RGCN"] = rgcn_df.to_dict("records")
        print(f"Loaded graph model metrics from: {rgcn_path}")

    print("\nComparison Summary\n------------------")
    summary_data = []
    for model_name, fold_results in results.items():
        avg_metrics = {k: np.mean([f[k] for f in fold_results]) for k in fold_results[0].keys()}
        std_metrics = {k: np.std([f[k] for f in fold_results]) for k in fold_results[0].keys()}

        summary_data.append(
            {
                "Model": model_name,
                "ROC-AUC": f"{avg_metrics['roc_auc']:.4f} +/- {std_metrics['roc_auc']:.4f}",
                "PR-AUC": f"{avg_metrics['pr_auc']:.4f} +/- {std_metrics['pr_auc']:.4f}",
                "F1": f"{avg_metrics['f1']:.4f} +/- {std_metrics['f1']:.4f}",
                "Accuracy": f"{avg_metrics['accuracy']:.4f} +/- {std_metrics['accuracy']:.4f}",
            }
        )

        print(f"\n{model_name}:")
        print(f"  ROC-AUC:  {avg_metrics['roc_auc']:.4f} +/- {std_metrics['roc_auc']:.4f}")
        print(f"  PR-AUC:   {avg_metrics['pr_auc']:.4f} +/- {std_metrics['pr_auc']:.4f}")
        print(f"  F1:       {avg_metrics['f1']:.4f} +/- {std_metrics['f1']:.4f}")
        print(f"  Accuracy: {avg_metrics['accuracy']:.4f} +/- {std_metrics['accuracy']:.4f}")

    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(outdir / "model_comparison.csv", index=False)
    print(f"\nResults saved to {outdir / 'model_comparison.csv'}")

    for model_name, fold_results in results.items():
        if model_name != "RGCN":
            pd.DataFrame(fold_results).to_csv(outdir / f"{model_name.lower().replace(' ', '_')}_fold_results.csv", index=False)


if __name__ == "__main__":
    main()
