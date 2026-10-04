#!/usr/bin/env python3
"""Create three CNV-integrated graph variants.

1) Early fusion: append CNV value (and observed-mask) to node feature vector.
2) Intermediate fusion: keep original node features, store CNV as data.cnv.
3) Late fusion: keep original node features, store CNV as data.cnv for separate stream.

All variants also carry ``data.cnv_observed``, a binary mask marking nodes that
had an actual CNV measurement. This matters because GISTIC2 encodes copy-neutral
as 0, so an unmapped node imputed to 0 is otherwise indistinguishable from a
genuinely copy-neutral one. miRNA and lncRNA nodes are largely absent from
gene-level CNV matrices, so most of them are imputed.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.utils.ids import normalize_id

RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", "results"))
BASE_GRAPH = RESULTS_DIR / "hetero_graph_GBM.pt"
NODE_MAPPING = RESULTS_DIR / "node_mapping.json"
CNV_SCORES = RESULTS_DIR / "cnv_gene_scores.csv"

EARLY_OUT = RESULTS_DIR / "hetero_graph_GBM_cnv_early_fusion.pt"
INTER_OUT = RESULTS_DIR / "hetero_graph_GBM_cnv_intermediate_fusion.pt"
LATE_OUT = RESULTS_DIR / "hetero_graph_GBM_cnv_late_fusion.pt"
CNV_VEC_OUT = RESULTS_DIR / "node_cnv_vector.csv"
CNV_COVERAGE_OUT = RESULTS_DIR / "cnv_coverage_report.json"


def main() -> int:
    if not BASE_GRAPH.exists():
        raise FileNotFoundError(f"Missing base graph: {BASE_GRAPH}")
    if not NODE_MAPPING.exists():
        raise FileNotFoundError(f"Missing node mapping: {NODE_MAPPING}")
    if not CNV_SCORES.exists():
        raise FileNotFoundError(f"Missing CNV file: {CNV_SCORES}. Run fetch_cnv_from_xena.py first.")

    base = torch.load(BASE_GRAPH, weights_only=False)
    with open(NODE_MAPPING, "r", encoding="utf-8") as f:
        node_map = json.load(f)

    cnv_df = pd.read_csv(CNV_SCORES)
    cnv_map = {
        normalize_id(k): float(v)
        for k, v in zip(cnv_df["normalized_id"].astype(str), cnv_df["cnv_mean"].astype(float))
    }

    num_nodes = int(base.x.shape[0])
    cnv_vec = np.zeros(num_nodes, dtype=np.float32)
    observed = np.zeros(num_nodes, dtype=np.float32)

    for gene_id, idx in node_map.items():
        key = normalize_id(gene_id)
        if key in cnv_map:
            value = np.float32(cnv_map[key])
            # Guard against inf/NaN in the source matrix: treat as unobserved
            # rather than propagating a non-finite value into the features.
            if np.isfinite(value):
                cnv_vec[int(idx)] = value
                observed[int(idx)] = 1.0

    cnv_tensor = torch.tensor(cnv_vec, dtype=torch.float32).view(-1, 1)
    observed_tensor = torch.tensor(observed, dtype=torch.float32).view(-1, 1)

    # Early fusion graph: CNV value AND its observed-mask enter the features, so
    # the network can distinguish "copy-neutral" from "not measured".
    early = base.clone()
    early.x = torch.cat([base.x, cnv_tensor, observed_tensor], dim=1)
    early.cnv = cnv_tensor.squeeze(1)
    early.cnv_observed = observed_tensor.squeeze(1)
    torch.save(early, EARLY_OUT)

    # Intermediate fusion graph
    inter = base.clone()
    inter.cnv = cnv_tensor.squeeze(1)
    inter.cnv_observed = observed_tensor.squeeze(1)
    torch.save(inter, INTER_OUT)

    # Late fusion graph
    late = base.clone()
    late.cnv = cnv_tensor.squeeze(1)
    late.cnv_observed = observed_tensor.squeeze(1)
    torch.save(late, LATE_OUT)

    pd.DataFrame(
        {
            "node_idx": np.arange(num_nodes, dtype=np.int64),
            "cnv_mean": cnv_vec,
            "cnv_observed": observed.astype(int),
        }
    ).to_csv(CNV_VEC_OUT, index=False)

    # Coverage by node type is a reportable methods number: it quantifies how
    # much direct CNV signal each RNA class actually receives.
    type_names = {0: "mRNA", 1: "lncRNA", 2: "miRNA", -1: "unassigned"}
    coverage = {"num_nodes": num_nodes, "observed_total": int(observed.sum())}
    if hasattr(base, "node_type"):
        node_type = base.node_type.cpu().numpy()
        for t, name in type_names.items():
            mask = node_type == t
            total = int(mask.sum())
            if total:
                coverage[name] = {
                    "total": total,
                    "cnv_observed": int(observed[mask].sum()),
                    "coverage_rate": round(float(observed[mask].mean()), 4),
                }
    CNV_COVERAGE_OUT.write_text(json.dumps(coverage, indent=2), encoding="utf-8")

    print(f"Saved early fusion graph: {EARLY_OUT}")
    print(f"Saved intermediate fusion graph: {INTER_OUT}")
    print(f"Saved late fusion graph: {LATE_OUT}")
    print(f"Saved CNV node vector: {CNV_VEC_OUT}")
    print(f"Saved CNV coverage report: {CNV_COVERAGE_OUT}")
    print(f"CNV observed for {int(observed.sum())}/{num_nodes} nodes "
          f"({observed.mean():.1%})")
    for name in ("mRNA", "lncRNA", "miRNA"):
        if name in coverage:
            c = coverage[name]
            print(f"  {name}: {c['cnv_observed']}/{c['total']} ({c['coverage_rate']:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
