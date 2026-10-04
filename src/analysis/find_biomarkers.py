#!/usr/bin/env python3
"""Biomarker discovery from direct node-classification outputs and DE lists."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch

from src.utils.ids import normalize_id

RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "biomarkers"


def resolve_cv_dir(cv_dir_arg):
    if cv_dir_arg is not None:
        cv_dir = Path(cv_dir_arg)
        if not cv_dir.exists():
            raise FileNotFoundError(f"CV directory not found: {cv_dir}")
        return cv_dir

    preferred = RESULTS_DIR / "cv_results"
    fallback = RESULTS_DIR / "cv_results_prod"
    if preferred.exists():
        return preferred
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"No CV results directory found. Expected one of: {preferred} or {fallback}")


def load_de_info():
    de_info = {}

    mrna = RESULTS_DIR / "DE_mRNA_logFC_abs_gt1.tsv"
    if mrna.exists():
        df = pd.read_csv(mrna, sep="\t")
        for _, row in df.iterrows():
            gid = normalize_id(row["ensembl_id"])
            de_info[gid] = {
                "type": "mRNA",
                "symbol": row.get("gene_symbol", ""),
                "lfc": row.get("log2FoldChange", 0.0),
            }

    lncrna = RESULTS_DIR / "DE_lncRNA_logFC_abs_gt1.tsv"
    if lncrna.exists():
        df = pd.read_csv(lncrna, sep="\t")
        for _, row in df.iterrows():
            gid = normalize_id(row["ensembl_id"])
            de_info[gid] = {
                "type": "lncRNA",
                "symbol": row.get("gene_symbol", ""),
                "lfc": row.get("log2FoldChange", 0.0),
            }

    mirna = RESULTS_DIR / "DE_miRNA_logFC_abs_gt1.tsv"
    if mirna.exists():
        df = pd.read_csv(mirna, sep="\t")
        for _, row in df.iterrows():
            mid = normalize_id(row["mirna_id"])
            de_info[mid] = {
                "type": "miRNA",
                "symbol": mid,
                "lfc": row.get("log2FoldChange", 0.0),
            }

    return de_info


def main():
    parser = argparse.ArgumentParser(description="Biomarker discovery from node-level CV outputs")
    parser.add_argument(
        "--cv-dir",
        type=str,
        default=None,
        help="Path to node CV output directory (fold_results.csv, all_fold_scores.npy, all_fold_node_indices.npy)",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv_dir = resolve_cv_dir(args.cv_dir)

    fold_results = pd.read_csv(cv_dir / "fold_results.csv")
    scores = np.load(cv_dir / "all_fold_scores.npy")
    labels = np.load(cv_dir / "all_fold_labels.npy")

    node_idx_path = cv_dir / "all_fold_node_indices.npy"
    if not node_idx_path.exists():
        raise FileNotFoundError(
            f"Missing node-level prediction index file: {node_idx_path}. "
            "Refusing to run fallback ranking without model node outputs."
        )
    node_indices = np.load(node_idx_path)

    print(f"Loaded CV directory: {cv_dir}")
    print(f"Loaded {len(fold_results)} fold results, {len(scores)} node predictions")

    node_mapping = {}
    mapping_path = RESULTS_DIR / "node_mapping.json"
    if mapping_path.exists():
        with open(mapping_path, "r", encoding="utf-8") as f:
            node_mapping = json.load(f)

    de_info = load_de_info()
    print(f"Loaded {len(de_info)} DE genes")

    node_mapping_norm = {normalize_id(g): int(i) for g, i in node_mapping.items()}

    if len(node_indices) != len(scores):
        raise ValueError(
            "Node index length does not match score length; cannot build model signal safely. "
            f"indices={len(node_indices)} scores={len(scores)}"
        )

    node_signal = defaultdict(float)
    node_count = defaultdict(int)
    for nidx, score in zip(node_indices, scores):
        ni = int(nidx)
        node_signal[ni] += float(score)
        node_count[ni] += 1
    print(f"Aggregated model signal for {len(node_signal)} nodes")

    centrality = {
        "connectedness": defaultdict(float),
        "betweenness": defaultdict(float),
        "eigenvector": defaultdict(float),
    }
    graph_path = RESULTS_DIR / "hetero_graph_GBM.pt"
    if graph_path.exists():
        graph_data = torch.load(graph_path, weights_only=False)
        nx_graph = nx.Graph()
        nx_graph.add_nodes_from(range(int(graph_data.x.shape[0])))
        nx_graph.add_edges_from(graph_data.edge_index.t().cpu().numpy().tolist())

        centrality["connectedness"] = nx.degree_centrality(nx_graph)
        centrality["betweenness"] = nx.betweenness_centrality(nx_graph, k=min(500, nx_graph.number_of_nodes()), seed=42)
        try:
            centrality["eigenvector"] = nx.eigenvector_centrality(nx_graph, max_iter=2000)
        except Exception:
            centrality["eigenvector"] = {n: 0.0 for n in nx_graph.nodes()}
        print("Computed centrality features")
    else:
        print(f"Graph not found at {graph_path}; centrality features set to 0")

    type_weight = {"mRNA": 1.0, "lncRNA": 0.8, "miRNA": 0.9}
    candidates = []

    for gene_id, info in de_info.items():
        gene_idx = node_mapping_norm.get(normalize_id(gene_id))
        model_signal = 0.0
        connectedness = 0.0
        betweenness = 0.0
        eigenvector = 0.0

        if gene_idx is not None:
            gi = int(gene_idx)
            if node_count.get(gi, 0) > 0:
                model_signal = node_signal[gi] / node_count[gi]
            connectedness = float(centrality["connectedness"].get(gi, 0.0))
            betweenness = float(centrality["betweenness"].get(gi, 0.0))
            eigenvector = float(centrality["eigenvector"].get(gi, 0.0))

        structural_boost = 1.0 + connectedness + betweenness + eigenvector
        confidence = abs(float(info["lfc"])) * type_weight.get(info["type"], 0.5) * (1.0 + model_signal) * structural_boost

        candidates.append(
            {
                "gene_id": gene_id,
                "symbol": info["symbol"],
                "type": info["type"],
                "log2FC": float(info["lfc"]),
                "model_signal": float(model_signal),
                "connectedness": connectedness,
                "betweenness": betweenness,
                "eigenvector": eigenvector,
                "confidence_score": float(confidence),
            }
        )

    biomarker_df = pd.DataFrame(candidates).sort_values("confidence_score", ascending=False)
    top_biomarkers = biomarker_df.head(100)
    top_biomarkers.to_csv(OUTPUT_DIR / "top_biomarkers.csv", index=False)
    print(f"Saved {len(top_biomarkers)} biomarkers to {OUTPUT_DIR / 'top_biomarkers.csv'}")

    print("\nTop 10 biomarker candidates:")
    for i, (_, row) in enumerate(top_biomarkers.head(10).iterrows(), start=1):
        print(f"  {i}. {row['symbol']} ({row['type']}) log2FC={row['log2FC']:.2f} score={row['model_signal']:.3f}")


if __name__ == "__main__":
    main()
