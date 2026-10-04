#!/usr/bin/env python3
"""Hyperparameter search for the RGCN, then a single honest test evaluation.

Protocol
--------
Random search over RGCN configurations. For every configuration the same
10-fold stratified CV used for the reported results is run; inside each fold a
10% validation split is carved from the training portion. The model trains on
the fit portion and early-stops on validation, and the configuration is scored
by mean *validation* PR-AUC.

The test folds are never consulted during selection. Only after a configuration
is chosen is it evaluated on the test folds, exactly once, so the reported
number is an honest estimate rather than the maximum of a search.

CAVEAT, stated in the output: only the RGCN is tuned here. XGBoost is compared
at its existing untuned settings, so any RGCN win is a tuned-vs-untuned
comparison and is NOT evidence that the architecture is superior.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from scipy.stats import wilcoxon
from torch_geometric.nn import RGCNConv

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
SEED = 42


def seed_everything(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class RGCN(nn.Module):
    def __init__(self, in_dim, num_rel, hidden, out_dim, dropout, layers, num_bases):
        super().__init__()
        self.dropout = dropout
        kw = {} if num_bases is None else {"num_bases": num_bases}
        self.convs = nn.ModuleList()
        d = in_dim
        for _ in range(layers - 1):
            self.convs.append(RGCNConv(d, hidden, num_rel, **kw))
            d = hidden
        self.convs.append(RGCNConv(d, out_dim, num_rel, **kw))
        self.head = nn.Sequential(nn.Linear(out_dim, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x, ei, ea):
        for i, c in enumerate(self.convs):
            x = c(x, ei, ea)
            if i < len(self.convs) - 1:
                x = F.dropout(x.relu(), p=self.dropout, training=self.training)
        return self.head(x).squeeze(1)


def load_graph_and_labels():
    data = torch.load(RES / "hetero_graph_GBM.pt", weights_only=False)
    idx = np.load(RES / "cv_rgcn/all_fold_node_indices.npy")
    lab = np.load(RES / "cv_rgcn/all_fold_labels.npy")
    y = np.zeros(data.x.shape[0], dtype=np.int64)
    y[idx] = lab
    return data, y


def inductive_edges(data, train_idx):
    """Keep only edges whose endpoints are both in the training set."""
    mask = np.zeros(data.x.shape[0], dtype=bool)
    mask[train_idx] = True
    ei = data.edge_index.numpy()
    keep = mask[ei[0]] & mask[ei[1]]
    return (data.edge_index[:, torch.from_numpy(keep)],
            data.edge_attr[torch.from_numpy(keep)])


def folds(y, n=10):
    skf = StratifiedKFold(n_splits=n, shuffle=True, random_state=SEED)
    for fid, (tr_full, te) in enumerate(skf.split(np.arange(len(y)), y), 1):
        tr_full = np.asarray(tr_full)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED + fid)
        fit_rel, val_rel = next(sss.split(np.arange(len(tr_full)), y[tr_full]))
        yield fid, tr_full[fit_rel], tr_full[val_rel], te


def run_config(cfg, data, y, want_test=False):
    yt = torch.tensor(y, dtype=torch.float32)
    num_rel = int(data.edge_attr.max()) + 1
    val_aps, test_rows = [], []

    for fid, fit, val, te in folds(y):
        tr_ei, tr_ea = inductive_edges(data, fit)
        ev_ei, ev_ea = data.edge_index, data.edge_attr   # transductive eval, as reported

        seed_everything(SEED + fid)
        m = RGCN(data.x.shape[1], num_rel, cfg["hidden"], cfg["out_dim"],
                 cfg["dropout"], cfg["layers"], cfg["num_bases"])
        pos = float(y[fit].sum())
        neg = len(fit) - pos
        lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)]))
        opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])

        best, best_state, wait = -np.inf, None, 0
        for ep in range(cfg["epochs"]):
            m.train()
            opt.zero_grad()
            loss = lf(m(data.x, tr_ei, tr_ea)[fit], yt[fit])
            loss.backward()
            opt.step()
            if ep % 10 == 0:
                m.eval()
                with torch.no_grad():
                    p = torch.sigmoid(m(data.x, ev_ei, ev_ea)[val]).numpy()
                ap = average_precision_score(y[val], p) if y[val].sum() else 0.0
                if ap > best:
                    best, wait = ap, 0
                    best_state = {k: v.clone() for k, v in m.state_dict().items()}
                else:
                    wait += 1
                    if wait >= cfg["patience"]:
                        break
        if best_state:
            m.load_state_dict(best_state)

        m.eval()
        with torch.no_grad():
            logits = m(data.x, ev_ei, ev_ea)
            pv = torch.sigmoid(logits[val]).numpy()
            pt = torch.sigmoid(logits[te]).numpy()
        val_aps.append(average_precision_score(y[val], pv) if y[val].sum() else 0.0)
        if want_test:
            test_rows.append(dict(
                fold=fid,
                roc_auc=roc_auc_score(y[te], pt) if 0 < y[te].sum() < len(te) else np.nan,
                pr_auc=average_precision_score(y[te], pt) if y[te].sum() else np.nan))
    return float(np.mean(val_aps)), pd.DataFrame(test_rows)


SPACE = dict(
    hidden=[32, 64, 128, 256], out_dim=[32, 64, 128],
    dropout=[0.1, 0.2, 0.3, 0.4, 0.5], lr=[3e-4, 1e-3, 3e-3, 1e-2],
    wd=[0.0, 1e-5, 1e-4, 1e-3], epochs=[100, 200, 400],
    layers=[2, 3], patience=[10, 20], num_bases=[None, 2, 3],
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=60)
    ap.add_argument("--out", default=str(RES / "tuning_rgcn"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    data, y = load_graph_and_labels()
    print(f"graph: {data.x.shape[0]} nodes, {data.edge_index.shape[1]} edges, "
          f"{int(data.edge_attr.max())+1} relations; positives={int(y.sum())}", flush=True)

    rng = np.random.RandomState(SEED)
    seen, trials = set(), []
    t0 = time.time()
    while len(trials) < a.budget:
        cfg = {k: v[rng.randint(len(v))] for k, v in SPACE.items()}
        key = json.dumps(cfg, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        try:
            v, _ = run_config(cfg, data, y)
        except Exception as e:
            print(f"  config failed ({type(e).__name__}: {e}); skipping", flush=True)
            continue
        trials.append((v, cfg))
        print(f"  [{len(trials):3d}/{a.budget}] val PR-AUC={v:.4f}  "
              f"({time.time()-t0:.0f}s elapsed)", flush=True)

    trials.sort(key=lambda t: -t[0])
    best_val, best_cfg = trials[0]
    print(f"\nBEST val PR-AUC={best_val:.4f}\nconfig: {best_cfg}\n", flush=True)

    _, test = run_config(best_cfg, data, y, want_test=True)
    test.to_csv(out / "tuned_rgcn_fold_results.csv", index=False)

    xgb = pd.read_csv(RES / "baseline_comparison/xgboost_fold_results.csv")
    base = pd.read_csv(RES / "cv_rgcn/fold_results.csv")

    def line(name, d):
        return (f"{name:<22} ROC {d.roc_auc.mean():.4f} +/- {d.roc_auc.std(ddof=1):.4f}   "
                f"PR {d.pr_auc.mean():.4f} +/- {d.pr_auc.std(ddof=1):.4f}")

    print(line("RGCN (tuned)", test))
    print(line("RGCN (reported)", base))
    print(line("XGBoost (untuned)", xgb))

    res = {"best_val_pr_auc": best_val,
           "config": {k: (None if v is None else v) for k, v in best_cfg.items()},
           "tuned": {"roc": test.roc_auc.mean(), "pr": test.pr_auc.mean()}}
    print("\n=== paired Wilcoxon across the 10 folds ===")
    for label, other in (("XGBoost", xgb), ("RGCN reported", base)):
        for metric in ("roc_auc", "pr_auc"):
            x, z = test[metric].values, other[metric].values
            ok = ~(np.isnan(x) | np.isnan(z))
            stat, p = wilcoxon(x[ok], z[ok])
            delta = x[ok].mean() - z[ok].mean()
            res[f"tuned_vs_{label.split()[0].lower()}_{metric}"] = {"delta": delta, "p": p}
            print(f"  tuned RGCN vs {label:<14} {metric:<8} "
                  f"delta={delta:+.4f}  W={stat:.1f}  p={p:.4f}"
                  f"{'  *' if p < 0.05 else ''}")

    (out / "tuning_summary.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"\nNOTE: only the RGCN was tuned. XGBoost remains at its untuned settings,")
    print("so this is a tuned-vs-untuned comparison and does not by itself establish")
    print("that the architecture is superior.")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
