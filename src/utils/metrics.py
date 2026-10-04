"""Shared evaluation metrics and CV helpers for node classification.

All trainers must use these so that reported numbers are directly comparable.
Previously each trainer carried its own copy and they had already diverged:
PR-AUC was computed by ``average_precision_score`` in one script and by
trapezoidal ``auc(recall, precision)`` in another. Those are not the same
estimator -- trapezoidal interpolation of a PR curve is optimistically biased --
so cross-script comparisons were invalid.

PR-AUC here is ``average_precision_score`` throughout.
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_pred, y_scores):
    """Binary classification metrics.

    PR-AUC uses average precision (the step-wise estimator), which does not
    interpolate between operating points and is the appropriate choice under
    heavy class imbalance.
    """
    single_class = len(np.unique(y_true)) < 2
    return {
        "roc_auc": 0.0 if single_class else roc_auc_score(y_true, y_scores),
        "pr_auc": 0.0 if single_class else average_precision_score(y_true, y_scores),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def find_best_threshold(y_true, y_scores):
    """Pick the decision threshold maximizing F1 on held-out validation data."""
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.05, 0.95, 19):
        pred = (y_scores >= t).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t


def build_inductive_train_graph(data, train_idx):
    """Restrict message passing to train-train edges (inductive setting)."""
    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    train_mask[torch.tensor(train_idx, dtype=torch.long)] = True
    src = data.edge_index[0].cpu()
    dst = data.edge_index[1].cpu()
    edge_keep = train_mask[src] & train_mask[dst]

    edge_index = data.edge_index[:, edge_keep]
    edge_attr = data.edge_attr[edge_keep] if getattr(data, "edge_attr", None) is not None else None
    return edge_index, edge_attr


def resolve_eval_graph(data, train_edge_index, train_edge_attr, eval_full_graph):
    """Select the message-passing graph used to score validation/test nodes.

    ``eval_full_graph=True`` is the transductive convention: the ceRNA graph is
    fixed prior knowledge independent of the labels, so observing its structure
    at eval time does not leak label information. ``False`` gives the stricter
    inductive setting. Both trainers must use the same setting or their metrics
    are not comparable.
    """
    if eval_full_graph:
        edge_attr = data.edge_attr if getattr(data, "edge_attr", None) is not None else None
        return data.edge_index, edge_attr
    return train_edge_index, train_edge_attr


def seed_everything(seed):
    """Seed numpy/random/torch for reproducible weight init and dropout."""
    import random

    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
