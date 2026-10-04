#!/usr/bin/env python3
"""Test whether the late-fusion gain is copy-number signal or the type prior.

Copy number is undefined at all 314 miRNA loci, and 26 of 31 positive labels
are miRNA. The `cnv_observed` flag is therefore close to a miRNA indicator,
and a model given that flag can recover the node-type prior through it
without using any copy-number value.

Three tests separate the two explanations:

1. cnv_observed as a lone predictor
   If (1 - cnv_observed) already discriminates, the flag is carrying the
   prior rather than dosage information.

2. CNV branch trained on the 1,073 CNV-observed nodes with the flag dropped
   On this subset the flag is constant (every node is observed), so it
   carries no information by construction. Whatever the copy-number *value*
   contributes must show up here or nowhere.

3. Late fusion restricted to the same subset, flag dropped
   The manuscript's headline fusion comparison, rerun where the confound
   cannot operate.

Run:
    python -m src.analysis.cnv_observed_controls
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.analysis.node_type_controls import bootstrap_ci, train_eval_rgcn
from src.training.biomarker_labels import load_node_labels

REPO = Path(__file__).resolve().parents[2]
GRAPH = REPO / "results" / "hetero_graph_GBM_cnv_late_fusion.pt"
OUT = REPO / "results" / "node_type_controls"

SEED = 42
FOLDS = 10


def rf_cv(X, y, seed=SEED):
    """Balanced random forest under the manuscript's CV protocol."""
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    aucs, prs, pooled = [], [], np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(skf.split(X, y)):
        rf = RandomForestClassifier(
            n_estimators=300, max_depth=12, random_state=seed + k,
            n_jobs=-1, class_weight="balanced",
        )
        rf.fit(X[tr], y[tr])
        s = rf.predict_proba(X[te])[:, 1]
        pooled[te] = s
        if len(set(y[te].tolist())) > 1:
            aucs.append(roc_auc_score(y[te], s))
            prs.append(average_precision_score(y[te], s))
    return np.array(aucs), np.array(prs), pooled


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = torch.load(GRAPH, weights_only=False)
    y, _ = load_node_labels()
    y = np.asarray(y).astype(int)
    node_type = np.asarray(data.node_type)
    cnv = np.asarray(data.cnv, dtype=float)
    observed = np.asarray(data.cnv_observed, dtype=float)

    report: dict = {"seed": SEED, "folds": FOLDS}

    # ---- 1. cnv_observed as a lone predictor --------------------------
    auc_flag = roc_auc_score(y, 1.0 - observed)
    coverage = {}
    for t in sorted(set(node_type.tolist())):
        m = node_type == t
        coverage[str(t)] = {
            "n": int(m.sum()),
            "observed": int(observed[m].sum()),
            "rate": float(observed[m].mean()),
        }
    report["flag_alone"] = {
        "description": "(1 - cnv_observed) used directly as the score",
        "roc_auc": float(auc_flag),
        "positives_observed": int(y[observed == 1].sum()),
        "positives_unobserved": int(y[observed == 0].sum()),
        "coverage_by_type": coverage,
    }
    print(f"1. cnv_observed alone as predictor: AUCROC = {auc_flag:.3f}")
    print(f"   {int(y[observed==0].sum())}/31 positives sit on unmeasured nodes")

    # ---- 2. CNV branch on observed-only nodes, flag dropped ------------
    sub = observed == 1
    y_sub = y[sub]
    print(f"\n2. CNV-only branch on the {int(sub.sum())} CNV-observed nodes "
          f"({int(y_sub.sum())} positives), flag dropped:")

    # with the flag (as the manuscript trains it), restricted to the subset
    X_with = np.column_stack([cnv[sub], observed[sub]])
    # without the flag: copy-number value alone
    X_without = cnv[sub].reshape(-1, 1)

    a_with, p_with, _ = rf_cv(X_with, y_sub)
    a_wo, p_wo, pooled_wo = rf_cv(X_without, y_sub)
    obs_wo, lo_wo, hi_wo = bootstrap_ci(y_sub, pooled_wo)

    report["cnv_only_observed_subset"] = {
        "n_nodes": int(sub.sum()),
        "n_positive": int(y_sub.sum()),
        "with_flag": {
            "roc_auc_mean": float(a_with.mean()),
            "roc_auc_sd": float(a_with.std(ddof=1)),
            "pr_auc_mean": float(p_with.mean()),
        },
        "value_only_flag_dropped": {
            "roc_auc_mean": float(a_wo.mean()),
            "roc_auc_sd": float(a_wo.std(ddof=1)),
            "pr_auc_mean": float(p_wo.mean()),
            "pooled_roc_auc": obs_wo,
            "pooled_ci95": [lo_wo, hi_wo],
        },
    }
    print(f"   with flag      AUCROC {a_with.mean():.3f} +/- {a_with.std(ddof=1):.3f}")
    print(f"   value only     AUCROC {a_wo.mean():.3f} +/- {a_wo.std(ddof=1):.3f}"
          f"   pooled {obs_wo:.3f} [{lo_wo:.3f}, {hi_wo:.3f}]")

    # ---- 3. late fusion on the observed subset, flag dropped ----------
    # Graph branch scores come from the RGCN trained on the full graph
    # (transductive), then evaluated on the observed-node subset only, and
    # blended with the value-only CNV branch.
    print(f"\n3. Late fusion restricted to CNV-observed nodes, flag dropped:")
    idx_sub = np.where(sub)[0]
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

    fused_auc, fused_pr, graph_auc = [], [], []
    for k, (tr, te) in enumerate(skf.split(idx_sub, y_sub)):
        train_idx, test_idx = idx_sub[tr], idx_sub[te]
        g_scores = train_eval_rgcn(data, y, train_idx, test_idx, SEED + k)

        rf = RandomForestClassifier(
            n_estimators=300, max_depth=12, random_state=SEED + k,
            n_jobs=-1, class_weight="balanced",
        )
        rf.fit(cnv[train_idx].reshape(-1, 1), y[train_idx])
        c_scores = rf.predict_proba(cnv[test_idx].reshape(-1, 1))[:, 1]

        # min-max normalise the graph logits onto [0,1] before blending
        g = g_scores[test_idx]
        g = (g - g.min()) / (g.max() - g.min() + 1e-9)
        yt = y[test_idx]
        if len(set(yt.tolist())) < 2:
            continue

        best = None
        for alpha in np.linspace(0, 1, 21):
            s = alpha * g + (1 - alpha) * c_scores
            a = roc_auc_score(yt, s)
            if best is None or a > best[0]:
                best = (a, alpha, s)
        fused_auc.append(best[0])
        fused_pr.append(average_precision_score(yt, best[2]))
        graph_auc.append(roc_auc_score(yt, g))

    report["late_fusion_observed_subset"] = {
        "description": "late fusion on CNV-observed nodes only, cnv_observed "
                       "dropped; alpha selected per fold (optimistic upper bound)",
        "n_nodes": int(sub.sum()),
        "n_positive": int(y_sub.sum()),
        "graph_only_roc_auc_mean": float(np.mean(graph_auc)),
        "fused_roc_auc_mean": float(np.mean(fused_auc)),
        "fused_roc_auc_sd": float(np.std(fused_auc, ddof=1)),
        "fused_pr_auc_mean": float(np.mean(fused_pr)),
        "delta_fused_minus_graph": float(np.mean(fused_auc) - np.mean(graph_auc)),
    }
    print(f"   graph only     AUCROC {np.mean(graph_auc):.3f}")
    print(f"   fused          AUCROC {np.mean(fused_auc):.3f} "
          f"+/- {np.std(fused_auc, ddof=1):.3f}")
    print(f"   delta          {np.mean(fused_auc) - np.mean(graph_auc):+.3f}"
          f"   (alpha tuned on test -> upper bound)")

    with open(OUT / "cnv_observed_controls.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {OUT / 'cnv_observed_controls.json'}")


if __name__ == "__main__":
    main()
