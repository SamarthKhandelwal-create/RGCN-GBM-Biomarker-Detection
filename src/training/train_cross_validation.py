#!/usr/bin/env python3
"""Cross-validation training for direct biomarker node classification.

This replaces edge/link prediction with node-level binary classification where
labels come from data/known_gbm_biomarkers.json mapped onto node_mapping.json.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, GCNConv, RGCNConv

# Add repo root to path when run as a script.
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.training.biomarker_labels import load_node_labels
from src.utils.metrics import (
    build_inductive_train_graph,
    compute_metrics,
    find_best_threshold,
    resolve_eval_graph,
    seed_everything,
)

try:
    from torch_geometric.nn import RGATConv
except Exception:
    RGATConv = None


class RGCNNodeClassifier(nn.Module):
    def __init__(self, in_dim, num_relations, hidden=64, out_dim=64):
        super().__init__()
        self.conv1 = RGCNConv(in_dim, hidden, num_relations)
        self.conv2 = RGCNConv(hidden, out_dim, num_relations)
        self.head = nn.Sequential(
            nn.Linear(out_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, edge_index, edge_attr):
        z = self.conv1(x, edge_index, edge_attr).relu()
        z = F.dropout(z, p=0.3, training=self.training)
        z = self.conv2(z, edge_index, edge_attr)
        return self.head(z).squeeze(1)


class GCNNodeClassifier(nn.Module):
    def __init__(self, in_dim, hidden=64, out_dim=64):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, out_dim)
        self.head = nn.Sequential(
            nn.Linear(out_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, edge_index, edge_attr=None):
        z = self.conv1(x, edge_index).relu()
        z = F.dropout(z, p=0.3, training=self.training)
        z = self.conv2(z, edge_index)
        return self.head(z).squeeze(1)


class GATNodeClassifier(nn.Module):
    def __init__(self, in_dim, hidden=64, out_dim=64, heads=4):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden, heads=heads, concat=True, dropout=0.3)
        self.conv2 = GATConv(hidden * heads, out_dim, heads=1, concat=False, dropout=0.3)
        self.head = nn.Sequential(
            nn.Linear(out_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, edge_index, edge_attr=None):
        z = F.elu(self.conv1(x, edge_index))
        z = F.dropout(z, p=0.3, training=self.training)
        z = self.conv2(z, edge_index)
        return self.head(z).squeeze(1)


class RGATNodeClassifier(nn.Module):
    def __init__(self, in_dim, num_relations, hidden=64, out_dim=64, heads=4):
        super().__init__()
        if RGATConv is None:
            raise ImportError("RGATConv unavailable in this torch-geometric build")
        self.conv1 = RGATConv(
            in_channels=in_dim,
            out_channels=hidden,
            num_relations=num_relations,
            heads=heads,
            concat=True,
            dropout=0.3,
        )
        self.conv2 = RGATConv(
            in_channels=hidden * heads,
            out_channels=out_dim,
            num_relations=num_relations,
            heads=1,
            concat=False,
            dropout=0.3,
        )
        self.head = nn.Sequential(
            nn.Linear(out_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, edge_index, edge_attr):
        if edge_attr is None:
            edge_attr = torch.zeros(edge_index.shape[1], dtype=torch.long, device=x.device)
        z = F.elu(self.conv1(x, edge_index, edge_attr))
        z = F.dropout(z, p=0.3, training=self.training)
        z = self.conv2(z, edge_index, edge_attr)
        return self.head(z).squeeze(1)


def build_model(model_name, data):
    in_dim = int(data.x.shape[1])
    num_rel = int(data.edge_attr.max().item()) + 1 if getattr(data, "edge_attr", None) is not None else 1
    if model_name == "rgcn":
        return RGCNNodeClassifier(in_dim=in_dim, num_relations=num_rel)
    if model_name == "gcn":
        return GCNNodeClassifier(in_dim=in_dim)
    if model_name == "gat":
        return GATNodeClassifier(in_dim=in_dim)
    if model_name == "rgat":
        return RGATNodeClassifier(in_dim=in_dim, num_relations=num_rel)
    raise ValueError(f"Unsupported model: {model_name}")


def train_fold(
    model,
    data,
    labels_t,
    train_idx,
    val_idx,
    test_idx,
    epochs,
    device,
    fold_id,
    outdir,
    train_edge_index,
    train_edge_attr,
    eval_edge_index,
    eval_edge_attr,
):
    x = data.x.to(device)
    edge_index = train_edge_index.to(device)
    edge_attr = train_edge_attr.to(device) if train_edge_attr is not None else None
    eval_edge_index_t = eval_edge_index.to(device)
    eval_edge_attr_t = eval_edge_attr.to(device) if eval_edge_attr is not None else None

    labels_t = labels_t.to(device)
    train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    val_idx_t = torch.tensor(val_idx, dtype=torch.long, device=device)
    test_idx_t = torch.tensor(test_idx, dtype=torch.long, device=device)

    pos_count = float(labels_t[train_idx_t].sum().item())
    neg_count = float(len(train_idx) - pos_count)
    pos_weight = torch.tensor([neg_count / max(pos_count, 1.0)], dtype=torch.float32, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_auc = -np.inf
    best_state = None
    wait = 0
    patience = 10

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        logits = model(x, edge_index, edge_attr)
        loss = loss_fn(logits[train_idx_t], labels_t[train_idx_t].float())
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_logits = model(x, eval_edge_index_t, eval_edge_attr_t)
                val_probs = torch.sigmoid(val_logits[val_idx_t]).detach().cpu().numpy()
                val_true = labels_t[val_idx_t].detach().cpu().numpy()
                if len(np.unique(val_true)) > 1:
                    val_auc = roc_auc_score(val_true, val_probs)
                else:
                    val_auc = 0.0

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    model_path = outdir / f"fold_{fold_id}_best_model.pt"
    torch.save(model.state_dict(), model_path)

    model.eval()
    with torch.no_grad():
        logits = model(x, eval_edge_index_t, eval_edge_attr_t)
        val_probs = torch.sigmoid(logits[val_idx_t]).detach().cpu().numpy()
        test_probs = torch.sigmoid(logits[test_idx_t]).detach().cpu().numpy()

    val_true = labels_t[val_idx_t].detach().cpu().numpy().astype(int)
    test_true = labels_t[test_idx_t].detach().cpu().numpy().astype(int)
    threshold = find_best_threshold(val_true, val_probs)
    test_pred = (test_probs >= threshold).astype(int)
    metrics = compute_metrics(test_true, test_pred, test_probs)
    metrics["threshold"] = threshold

    return metrics, test_true, test_probs, np.array(test_idx, dtype=np.int64)


def run_cv(
    graph_path,
    outdir,
    folds=10,
    epochs=100,
    seed=42,
    device="cpu",
    model_name="rgcn",
    eval_full_graph=True,
    node_mapping_path="results/node_mapping.json",
    biomarkers_path="data/known_gbm_biomarkers.json",
):
    print("=" * 70)
    print(f"DIRECT BIOMARKER NODE CLASSIFICATION ({model_name.upper()})")
    print("=" * 70)

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    data = torch.load(graph_path, weights_only=False)
    if not isinstance(data, Data):
        raise TypeError("Expected homogeneous PyG Data graph for node classification")

    labels_np, label_stats = load_node_labels(node_mapping_path=node_mapping_path, biomarkers_path=biomarkers_path)
    if data.num_nodes != len(labels_np):
        raise ValueError(
            f"Label length mismatch: graph has {data.num_nodes} nodes, labels have {len(labels_np)}"
        )

    print(f"Graph nodes: {data.num_nodes}, edges: {data.num_edges}, features: {data.x.shape[1]}")
    print(
        "Label stats: "
        f"pos={label_stats['num_positive']}, neg={label_stats['num_negative']}, "
        f"known={label_stats['known_biomarkers']}"
    )
    print(
        "Label coverage details: "
        f"mRNA_total={label_stats.get('mRNA_total', 0)} "
        f"mRNA_ensg={label_stats.get('mRNA_ensg_present', 0)} "
        f"mRNA_symbol_mapped={label_stats.get('mRNA_symbol_mapped', 0)} | "
        f"lnc_total={label_stats.get('lncRNA_total', 0)} "
        f"lnc_ensg={label_stats.get('lncRNA_ensg_present', 0)} "
        f"lnc_symbol_mapped={label_stats.get('lncRNA_symbol_mapped', 0)} | "
        f"miRNA_total={label_stats.get('miRNA_total', 0)}"
    )

    seed_everything(seed)

    labels_t = torch.tensor(labels_np, dtype=torch.long)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    fold_rows = []
    all_scores = []
    all_labels = []
    all_node_indices = []

    for fold_id, (train_idx_full, test_idx) in enumerate(skf.split(np.arange(data.num_nodes), labels_np), start=1):
        train_idx_full = np.array(train_idx_full, dtype=np.int64)

        inner_labels = labels_np[train_idx_full]
        try:
            inner_split = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=seed + fold_id)
            fit_rel, val_rel = next(inner_split.split(np.arange(len(train_idx_full)), inner_labels))
            train_idx = train_idx_full[fit_rel]
            val_idx = train_idx_full[val_rel]
        except ValueError:
            # Fallback for edge cases with too-few positives in tiny datasets.
            rng = np.random.RandomState(seed + fold_id)
            shuffled = np.array(train_idx_full, copy=True)
            rng.shuffle(shuffled)
            val_size = max(1, int(0.1 * len(shuffled)))
            val_idx = shuffled[:val_size]
            train_idx = shuffled[val_size:]
            if len(train_idx) == 0:
                train_idx = val_idx
                val_idx = shuffled[:1]

        train_edge_index, train_edge_attr = build_inductive_train_graph(data, train_idx)
        eval_edge_index, eval_edge_attr = resolve_eval_graph(
            data, train_edge_index, train_edge_attr, eval_full_graph
        )

        # Seed per fold before construction so weight init is reproducible and
        # matches the convention used by train_cnv_fusion_models.py.
        seed_everything(seed + fold_id)
        model = build_model(model_name, data).to(device)
        metrics, y_true, y_score, node_idx = train_fold(
            model=model,
            data=data,
            labels_t=labels_t,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            epochs=epochs,
            device=torch.device(device),
            fold_id=fold_id,
            outdir=Path(outdir),
            train_edge_index=train_edge_index,
            train_edge_attr=train_edge_attr,
            eval_edge_index=eval_edge_index,
            eval_edge_attr=eval_edge_attr,
        )

        fold_rows.append(metrics)
        all_scores.extend(y_score.tolist())
        all_labels.extend(y_true.tolist())
        all_node_indices.extend(node_idx.tolist())

        print(
            f"Fold {fold_id}/{folds}: "
            f"ROC-AUC={metrics['roc_auc']:.4f}, PR-AUC={metrics['pr_auc']:.4f}, F1={metrics['f1']:.4f}"
        )

    with open(outdir / "fold_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fold_rows[0].keys())
        writer.writeheader()
        writer.writerows(fold_rows)

    np.save(outdir / "all_fold_scores.npy", np.array(all_scores))
    np.save(outdir / "all_fold_labels.npy", np.array(all_labels))
    np.save(outdir / "all_fold_node_indices.npy", np.array(all_node_indices, dtype=np.int64))

    avg = {k: float(np.mean([r[k] for r in fold_rows])) for k in fold_rows[0].keys()}
    std = {k: float(np.std([r[k] for r in fold_rows])) for k in fold_rows[0].keys()}

    print("\n" + "=" * 70)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 70)
    for k in sorted(avg.keys()):
        print(f"{k:12s}: {avg[k]:.4f} ± {std[k]:.4f}")

    return fold_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Direct biomarker node classification with graph models")
    parser.add_argument("--graph-path", default="results/hetero_graph_GBM.pt")
    parser.add_argument("--outdir", default="results/cv_results")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--model",
        choices=["rgcn", "gcn", "gat", "rgat"],
        default="rgcn",
        help="Node-classification backbone",
    )
    parser.add_argument(
        "--eval-train-subgraph",
        action="store_true",
        help="Use train-only subgraph for validation/test scoring (legacy behavior).",
    )
    parser.add_argument("--node-mapping-path", default="results/node_mapping.json")
    parser.add_argument("--biomarkers-path", default="data/known_gbm_biomarkers.json")
    args = parser.parse_args()

    run_cv(
        graph_path=args.graph_path,
        outdir=args.outdir,
        folds=args.folds,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
        model_name=args.model,
        eval_full_graph=not args.eval_train_subgraph,
        node_mapping_path=args.node_mapping_path,
        biomarkers_path=args.biomarkers_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
