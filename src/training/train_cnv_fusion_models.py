#!/usr/bin/env python3
"""Train and evaluate CNV fusion variants for direct biomarker node classification.

Fusion variants:
- early: CNV already appended to node features, single graph stream.
- intermediate: graph stream + CNV MLP stream fused in-node before classification.
- late: weighted blend of graph probability and tabular CNV classifier probability.

This script also benchmarks a non-CNV graph baseline under the same CV
protocol and reports uplift deltas for each CNV fusion mode.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch_geometric.nn import RGCNConv

from src.training.biomarker_labels import load_node_labels
from src.utils.metrics import (
    build_inductive_train_graph,
    compute_metrics,
    find_best_threshold,
    resolve_eval_graph,
    seed_everything,
)


class GraphNodeClassifier(nn.Module):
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


class IntermediateFusionNodeModel(nn.Module):
    def __init__(self, feat_dim, num_relations, graph_hidden=64, graph_out=64, cnv_hidden=16, cnv_in=1):
        super().__init__()
        self.graph = GraphNodeClassifier(in_dim=feat_dim, num_relations=num_relations, hidden=graph_hidden, out_dim=graph_out)
        # cnv_in is 2 when the graph carries an observed-mask alongside the CNV
        # value, so the gate can learn to suppress imputed zeros.
        self.cnv_in = cnv_in
        self.cnv_encoder = nn.Sequential(
            nn.Linear(cnv_in, cnv_hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(cnv_hidden, cnv_hidden),
            nn.ReLU(),
        )
        # Learnable gate to scale CNV contribution; helps avoid CNV overfitting.
        self.cnv_gate = nn.Sequential(
            nn.Linear(cnv_hidden, 1),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Linear(graph_out + cnv_hidden, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x, edge_index, edge_attr, cnv):
        graph_logits_hidden = self.graph.conv1(x, edge_index, edge_attr).relu()
        graph_logits_hidden = F.dropout(graph_logits_hidden, p=0.3, training=self.training)
        graph_emb = self.graph.conv2(graph_logits_hidden, edge_index, edge_attr)
        cnv_emb = self.cnv_encoder(cnv.view(-1, self.cnv_in))
        gate = self.cnv_gate(cnv_emb)
        z = torch.cat([graph_emb, cnv_emb * gate], dim=1)
        return self.head(z).squeeze(1)


def cnv_columns(data):
    """CNV value plus its observed-mask as a [num_nodes, k] float array.

    The mask lets tabular models separate a genuine copy-neutral call (GISTIC2
    code 0) from an imputed zero for a node absent from the CNV matrix. Graphs
    built before the mask was introduced fall back to the value alone.
    """
    cnv = data.cnv.detach().cpu().numpy().reshape(-1, 1)
    observed = getattr(data, "cnv_observed", None)
    if observed is None:
        return cnv
    return np.concatenate([cnv, observed.detach().cpu().numpy().reshape(-1, 1)], axis=1)


def cnv_tensor_for_model(data, device):
    """CNV columns as a [num_nodes, k] tensor on `device`.

    Falls back to a zero column for graphs with no CNV attached (the no-CNV
    baseline), so the same training loop serves every fusion mode.
    """
    if not hasattr(data, "cnv"):
        return torch.zeros(data.num_nodes, 1, dtype=torch.float32, device=device)
    return torch.tensor(cnv_columns(data), dtype=torch.float32, device=device)


def train_graph_node_model(
    model,
    data,
    labels_t,
    train_idx,
    val_idx,
    epochs,
    seed,
    device,
    train_edge_index,
    train_edge_attr,
    eval_edge_index,
    eval_edge_attr,
):
    # Weight init happens in the caller; this seeds dropout masks and any other
    # stochastic op inside the training loop. Callers seed before constructing
    # the model so that initialization is reproducible too.
    seed_everything(seed)

    x = data.x.to(device)
    edge_index = train_edge_index.to(device)
    edge_attr = train_edge_attr.to(device) if train_edge_attr is not None else None
    eval_edge_index_t = eval_edge_index.to(device)
    eval_edge_attr_t = eval_edge_attr.to(device) if eval_edge_attr is not None else None
    cnv = cnv_tensor_for_model(data, device)

    train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    val_idx_t = torch.tensor(val_idx, dtype=torch.long, device=device)
    labels_t = labels_t.to(device)

    pos = float(labels_t[train_idx_t].sum().item())
    neg = float(len(train_idx) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_auc = -np.inf
    best_state = None
    wait = 0
    patience = 10

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        if isinstance(model, IntermediateFusionNodeModel):
            logits = model(x, edge_index, edge_attr, cnv)
        else:
            logits = model(x, edge_index, edge_attr)
        loss = loss_fn(logits[train_idx_t], labels_t[train_idx_t].float())
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                if isinstance(model, IntermediateFusionNodeModel):
                    val_logits = model(x, eval_edge_index_t, eval_edge_attr_t, cnv)
                else:
                    val_logits = model(x, eval_edge_index_t, eval_edge_attr_t)
                val_probs = torch.sigmoid(val_logits[val_idx_t]).detach().cpu().numpy()
                val_true = labels_t[val_idx_t].detach().cpu().numpy()
                val_auc = roc_auc_score(val_true, val_probs) if len(np.unique(val_true)) > 1 else 0.0
            if val_auc > best_auc:
                best_auc = val_auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)


def eval_graph_node_model(model, data, test_idx, device, eval_edge_index, eval_edge_attr):
    x = data.x.to(device)
    edge_index = eval_edge_index.to(device)
    edge_attr = eval_edge_attr.to(device) if eval_edge_attr is not None else None
    cnv = cnv_tensor_for_model(data, device)

    test_idx_t = torch.tensor(test_idx, dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        if isinstance(model, IntermediateFusionNodeModel):
            logits = model(x, edge_index, edge_attr, cnv)
        else:
            logits = model(x, edge_index, edge_attr)
        probs = torch.sigmoid(logits[test_idx_t]).detach().cpu().numpy()
    return probs


def run_variant(mode, graph_path, outdir, folds, epochs, seed, device, eval_full_graph=True):
    data = torch.load(graph_path, weights_only=False)
    labels_np, stats = load_node_labels()
    if int(data.num_nodes) != len(labels_np):
        raise ValueError(f"Label length mismatch for {mode}: graph={data.num_nodes}, labels={len(labels_np)}")

    print(f"[{mode}] Nodes={data.num_nodes} Pos={stats['num_positive']} Neg={stats['num_negative']}")
    print(
        f"[{mode}] Label coverage: "
        f"mRNA_total={stats.get('mRNA_total', 0)} mRNA_ensg={stats.get('mRNA_ensg_present', 0)} "
        f"mRNA_symbol_mapped={stats.get('mRNA_symbol_mapped', 0)} | "
        f"lnc_total={stats.get('lncRNA_total', 0)} lnc_ensg={stats.get('lncRNA_ensg_present', 0)} "
        f"lnc_symbol_mapped={stats.get('lncRNA_symbol_mapped', 0)} | "
        f"miRNA_total={stats.get('miRNA_total', 0)}"
    )

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    labels_t = torch.tensor(labels_np, dtype=torch.long)

    fold_rows = []
    all_scores = []
    all_labels = []
    all_nodes = []

    for fold_id, (train_idx_full, test_idx) in enumerate(skf.split(np.arange(data.num_nodes), labels_np), start=1):
        train_idx_full = np.array(train_idx_full, dtype=np.int64)

        inner_labels = labels_np[train_idx_full]
        try:
            inner_split = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=seed + fold_id)
            fit_rel, val_rel = next(inner_split.split(np.arange(len(train_idx_full)), inner_labels))
            train_idx = train_idx_full[fit_rel]
            val_idx = train_idx_full[val_rel]
        except ValueError:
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

        print(f"[{mode}] Fold {fold_id}/{folds}")

        fold_seed = seed + fold_id
        num_relations = int(data.edge_attr.max().item()) + 1

        if mode in ("baseline", "early", "intermediate"):
            # Seed before construction so weight initialization is reproducible.
            seed_everything(fold_seed)
            if mode == "intermediate":
                if not hasattr(data, "cnv"):
                    raise RuntimeError("Intermediate graph missing CNV vector")
                model = IntermediateFusionNodeModel(
                    feat_dim=int(data.x.shape[1]),
                    num_relations=num_relations,
                    cnv_in=cnv_columns(data).shape[1],
                ).to(device)
            else:
                model = GraphNodeClassifier(
                    in_dim=int(data.x.shape[1]),
                    num_relations=num_relations,
                    hidden=64,
                    out_dim=64,
                ).to(device)

            train_graph_node_model(
                model,
                data,
                labels_t,
                train_idx,
                val_idx,
                epochs,
                fold_seed,
                device,
                train_edge_index,
                train_edge_attr,
                eval_edge_index,
                eval_edge_attr,
            )
            val_probs = eval_graph_node_model(model, data, val_idx, device, eval_edge_index, eval_edge_attr)
            probs = eval_graph_node_model(model, data, test_idx, device, eval_edge_index, eval_edge_attr)
            threshold = find_best_threshold(labels_np[val_idx].astype(int), val_probs)

        elif mode == "cnv_only":
            # Ablation: tabular CNV signal alone, no graph stream. Supports the
            # claim that fusion beats either single mechanism.
            if not hasattr(data, "cnv"):
                raise RuntimeError("CNV-only mode requires a graph carrying a CNV vector")
            cnv = cnv_columns(data)

            rf = RandomForestClassifier(
                n_estimators=300, max_depth=12, random_state=fold_seed, n_jobs=-1,
                class_weight="balanced",
            )
            rf.fit(cnv[train_idx], labels_np[train_idx])
            val_probs = rf.predict_proba(cnv[val_idx])[:, 1]
            probs = rf.predict_proba(cnv[test_idx])[:, 1]
            threshold = find_best_threshold(labels_np[val_idx].astype(int), val_probs)

        elif mode == "late":
            if not hasattr(data, "cnv"):
                raise RuntimeError("Late graph missing CNV vector")

            seed_everything(fold_seed)
            graph_model = GraphNodeClassifier(
                in_dim=int(data.x.shape[1]),
                num_relations=num_relations,
                hidden=64,
                out_dim=64,
            ).to(device)
            train_graph_node_model(
                graph_model,
                data,
                labels_t,
                train_idx,
                val_idx,
                epochs,
                fold_seed,
                device,
                train_edge_index,
                train_edge_attr,
                eval_edge_index,
                eval_edge_attr,
            )

            p_graph_val = eval_graph_node_model(graph_model, data, val_idx, device, eval_edge_index, eval_edge_attr)
            p_graph_test = eval_graph_node_model(graph_model, data, test_idx, device, eval_edge_index, eval_edge_attr)

            node_tab = np.concatenate(
                [data.x.detach().cpu().numpy(), cnv_columns(data)], axis=1
            )

            y_val = labels_np[val_idx]

            # Fit on the fitting split only. The RF is not refit on train+val
            # afterwards, because alpha and the threshold are both selected on
            # val -- refitting would make those selections reflect a different
            # model than the one that produces test scores.
            rf = RandomForestClassifier(
                n_estimators=300, max_depth=12, random_state=fold_seed, n_jobs=-1,
                class_weight="balanced",
            )
            rf.fit(node_tab[train_idx], labels_np[train_idx])
            p_rf_val = rf.predict_proba(node_tab[val_idx])[:, 1]
            p_rf_test = rf.predict_proba(node_tab[test_idx])[:, 1]

            best_alpha = 0.5
            best_auc = -np.inf
            for alpha in np.linspace(0.0, 1.0, 21):
                p = alpha * p_graph_val + (1.0 - alpha) * p_rf_val
                auc_val = roc_auc_score(y_val, p) if len(np.unique(y_val)) > 1 else 0.0
                if auc_val > best_auc:
                    best_auc = auc_val
                    best_alpha = float(alpha)

            probs = best_alpha * p_graph_test + (1.0 - best_alpha) * p_rf_test
            threshold = find_best_threshold(y_val, best_alpha * p_graph_val + (1.0 - best_alpha) * p_rf_val)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        y_true = labels_np[test_idx].astype(int)
        y_pred = (probs >= threshold).astype(int)
        metrics = compute_metrics(y_true, y_pred, probs)
        metrics["threshold"] = threshold
        if mode == "late":
            metrics["alpha"] = best_alpha

        fold_rows.append(metrics)
        all_scores.extend(probs.tolist())
        all_labels.extend(y_true.tolist())
        all_nodes.extend(np.array(test_idx, dtype=np.int64).tolist())

    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(outdir / "fold_results.csv", index=False)
    np.save(outdir / "all_fold_scores.npy", np.array(all_scores))
    np.save(outdir / "all_fold_labels.npy", np.array(all_labels))
    np.save(outdir / "all_fold_node_indices.npy", np.array(all_nodes, dtype=np.int64))

    avg = {k: float(np.mean([r[k] for r in fold_rows])) for k in fold_rows[0].keys()}
    std = {k: float(np.std([r[k] for r in fold_rows])) for k in fold_rows[0].keys()}

    print(f"[{mode}] Summary:")
    for k in sorted(avg.keys()):
        print(f"  {k}: {avg[k]:.4f} +/- {std[k]:.4f}")
    if mode == "late":
        alphas = [r["alpha"] for r in fold_rows]
        print(f"  per-fold alpha: {['%.2f' % a for a in alphas]}")

    # Per-fold vectors are needed for paired significance tests against baseline.
    per_fold = {k: np.array([r[k] for r in fold_rows], dtype=float) for k in fold_rows[0].keys()}
    return avg, std, per_fold


def main() -> int:
    parser = argparse.ArgumentParser(description="CNV fusion direct biomarker classification")
    parser.add_argument("--baseline-graph", default="results/hetero_graph_GBM.pt")
    parser.add_argument("--early-graph", default="results/hetero_graph_GBM_cnv_early_fusion.pt")
    parser.add_argument("--intermediate-graph", default="results/hetero_graph_GBM_cnv_intermediate_fusion.pt")
    parser.add_argument("--late-graph", default="results/hetero_graph_GBM_cnv_late_fusion.pt")
    parser.add_argument("--outdir", default="results/cnv_fusion_results")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--eval-train-subgraph",
        action="store_true",
        help="Score val/test nodes on the train-only subgraph (inductive). Default is "
             "the transductive full-graph convention, matching train_cross_validation.py.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    out_root = Path(args.outdir)
    eval_full_graph = not args.eval_train_subgraph

    baseline_path = Path(args.baseline_graph)
    if not baseline_path.exists():
        raise FileNotFoundError(f"Missing baseline graph: {baseline_path}")

    def summarize(mode_label, avg, std, per_fold, baseline_per_fold=None, baseline_avg=None):
        row = {
            "fusion_mode": mode_label,
            "roc_auc_mean": avg.get("roc_auc", np.nan),
            "roc_auc_std": std.get("roc_auc", np.nan),
            "pr_auc_mean": avg.get("pr_auc", np.nan),
            "pr_auc_std": std.get("pr_auc", np.nan),
            "f1_mean": avg.get("f1", np.nan),
            "f1_std": std.get("f1", np.nan),
            "accuracy_mean": avg.get("accuracy", np.nan),
            "accuracy_std": std.get("accuracy", np.nan),
        }
        if baseline_avg is None:
            row.update(
                delta_roc_auc_vs_baseline=0.0,
                delta_pr_auc_vs_baseline=0.0,
                delta_f1_vs_baseline=0.0,
                wilcoxon_p_roc_auc=np.nan,
                wilcoxon_p_pr_auc=np.nan,
            )
            return row

        row.update(
            delta_roc_auc_vs_baseline=avg.get("roc_auc", np.nan) - baseline_avg.get("roc_auc", np.nan),
            delta_pr_auc_vs_baseline=avg.get("pr_auc", np.nan) - baseline_avg.get("pr_auc", np.nan),
            delta_f1_vs_baseline=avg.get("f1", np.nan) - baseline_avg.get("f1", np.nan),
        )
        # Paired signed-rank test across folds: is the uplift distinguishable
        # from fold-to-fold noise? Reported as-is, never used to gate the run.
        for metric in ("roc_auc", "pr_auc"):
            try:
                diff = per_fold[metric] - baseline_per_fold[metric]
                p = np.nan if np.allclose(diff, 0.0) else float(wilcoxon(per_fold[metric], baseline_per_fold[metric]).pvalue)
            except Exception:
                p = np.nan
            row[f"wilcoxon_p_{metric}"] = p
        return row

    baseline_avg, baseline_std, baseline_per_fold = run_variant(
        mode="baseline",
        graph_path=baseline_path,
        outdir=out_root / "baseline",
        folds=args.folds,
        epochs=args.epochs,
        seed=args.seed,
        device=device,
        eval_full_graph=eval_full_graph,
    )

    summary_rows = [summarize("baseline_no_cnv", baseline_avg, baseline_std, baseline_per_fold)]

    # cnv_only is an ablation, not a fusion mode: it needs any graph carrying the
    # CNV vector, and uses only the tabular CNV column.
    for mode, path in [
        ("cnv_only", Path(args.late_graph)),
        ("early", Path(args.early_graph)),
        ("intermediate", Path(args.intermediate_graph)),
        ("late", Path(args.late_graph)),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing graph for {mode}: {path}")

        avg, std, per_fold = run_variant(
            mode=mode,
            graph_path=path,
            outdir=out_root / mode,
            folds=args.folds,
            epochs=args.epochs,
            seed=args.seed,
            device=device,
            eval_full_graph=eval_full_graph,
        )
        summary_rows.append(
            summarize(mode, avg, std, per_fold, baseline_per_fold, baseline_avg)
        )

    summary_df = pd.DataFrame(summary_rows)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_root / "fusion_summary.csv", index=False)
    print(f"Saved fusion summary: {out_root / 'fusion_summary.csv'}")

    # Report the comparison honestly; do not gate the run on the outcome.
    # A guardrail that failed when CNV did not help -- and suggested retrying
    # with a different seed -- would select for favourable noise.
    cnv_rows = summary_df[summary_df["fusion_mode"].isin(["early", "intermediate", "late"])]
    improved = cnv_rows[
        (cnv_rows["delta_roc_auc_vs_baseline"] > 0.0) | (cnv_rows["delta_pr_auc_vs_baseline"] > 0.0)
    ]["fusion_mode"].tolist()
    if improved:
        print(f"CNV fusion modes improving over baseline: {', '.join(improved)}")
    else:
        print(
            "NOTE: no CNV fusion mode improved ROC-AUC or PR-AUC over baseline_no_cnv "
            "at this seed. This is a reportable negative result -- do not re-roll the "
            "seed to obtain a positive one."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
