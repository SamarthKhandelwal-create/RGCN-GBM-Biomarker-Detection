#!/usr/bin/env python3
"""Single-run training for direct biomarker node classification."""

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch_geometric.nn import RGCNConv

sys.path.append(os.getcwd())
from src.training.biomarker_labels import load_node_labels
from src.utils.metrics import compute_metrics, find_best_threshold, seed_everything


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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    seed = 42
    seed_everything(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass

    graph_path = "results/hetero_graph_GBM.pt"
    if not os.path.exists(graph_path):
        raise FileNotFoundError(f"{graph_path} not found.")

    data = torch.load(graph_path, weights_only=False)
    labels_np, stats = load_node_labels()
    if int(data.num_nodes) != len(labels_np):
        raise ValueError(f"Label length mismatch: graph={data.num_nodes}, labels={len(labels_np)}")

    print(f"Loaded graph: nodes={data.num_nodes}, edges={data.num_edges}, features={data.x.shape[1]}")
    print(f"Label stats: pos={stats['num_positive']}, neg={stats['num_negative']}")

    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_attr = data.edge_attr.to(device)
    labels_t = torch.tensor(labels_np, dtype=torch.long, device=device)

    # Train/val/test split: 80/10/10 stratified
    idx = np.arange(data.num_nodes)
    sss_outer = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, temp_idx = next(sss_outer.split(idx, labels_np))

    temp_labels = labels_np[temp_idx]
    sss_inner = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_rel, test_rel = next(sss_inner.split(np.arange(len(temp_idx)), temp_labels))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    val_idx_t = torch.tensor(val_idx, dtype=torch.long, device=device)
    test_idx_t = torch.tensor(test_idx, dtype=torch.long, device=device)

    num_relations = int(edge_attr.max().item()) + 1 if edge_attr is not None else 1
    model = RGCNNodeClassifier(in_dim=int(data.x.shape[1]), num_relations=num_relations).to(device)

    pos = float(labels_t[train_idx_t].sum().item())
    neg = float(len(train_idx) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_auc = -np.inf
    best_state = None
    wait = 0
    patience = 10

    print("Starting node-classification training...")
    for epoch in range(1, 101):
        model.train()
        optimizer.zero_grad()
        logits = model(x, edge_index, edge_attr)
        loss = criterion(logits[train_idx_t], labels_t[train_idx_t].float())
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_probs = torch.sigmoid(logits[val_idx_t]).detach().cpu().numpy()
                val_true = labels_t[val_idx_t].detach().cpu().numpy()
                val_auc = roc_auc_score(val_true, val_probs) if len(np.unique(val_true)) > 1 else 0.0
            print(f"Epoch: {epoch:03d}, Loss: {loss.item():.4f}, Val AUC: {val_auc:.4f}")

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index, edge_attr)
        val_probs = torch.sigmoid(logits[val_idx_t]).detach().cpu().numpy()
        test_probs = torch.sigmoid(logits[test_idx_t]).detach().cpu().numpy()
    val_true = labels_t[val_idx_t].detach().cpu().numpy().astype(int)
    test_true = labels_t[test_idx_t].detach().cpu().numpy().astype(int)

    # Calibrate the decision threshold on validation, matching the CV trainers.
    # A fixed 0.5 cut is not comparable to their F1-optimal threshold under this
    # degree of class imbalance.
    threshold = find_best_threshold(val_true, val_probs)
    test_pred = (test_probs >= threshold).astype(int)

    metrics = compute_metrics(test_true, test_pred, test_probs)
    metrics["threshold"] = threshold
    print("Final Test Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    out_path = Path("results/model_node_classifier.pt")
    torch.save(model.state_dict(), out_path)
    print(f"Model saved to {out_path}")


if __name__ == "__main__":
    main()
