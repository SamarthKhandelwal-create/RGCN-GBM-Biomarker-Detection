#!/usr/bin/env python3
"""
Combined Biomarker Ranking: DE + RGCN Network Importance

Combines differential expression magnitude with network-derived metrics:
1. DE Score: |log2FC| (expression dysregulation)
2. Network Degree: Number of predicted interactions (network centrality)
3. RGCN Confidence: Average prediction score for edges involving the node

Final Score = w1*DE_norm + w2*Degree_norm + w3*Confidence_norm
"""

import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from collections import defaultdict

RESULTS_DIR = Path("results")
CV_DIR = RESULTS_DIR / "cv_results_prod"
OUTPUT_DIR = RESULTS_DIR / "biomarkers"


def load_graph_and_mapping():
    """Load the heterogeneous graph and node mapping."""
    graph = torch.load(RESULTS_DIR / "hetero_graph_GBM.pt", weights_only=False)
    
    with open(RESULTS_DIR / "node_mapping.json") as f:
        node_mapping = json.load(f)
    
    # Reverse mapping: index -> gene_id
    idx_to_gene = {v: k for k, v in node_mapping.items()}
    
    return graph, node_mapping, idx_to_gene


def compute_network_metrics(graph, idx_to_gene):
    """Compute network-based metrics for each node."""
    edge_index = graph.edge_index.numpy()
    num_nodes = graph.num_nodes
    
    # Degree (in + out)
    degree = defaultdict(int)
    for i in range(edge_index.shape[1]):
        src, dst = edge_index[0, i], edge_index[1, i]
        degree[src] += 1
        degree[dst] += 1
    
    # Convert to gene IDs
    network_metrics = {}
    for idx in range(num_nodes):
        gene_id = idx_to_gene.get(idx, f"node_{idx}")
        network_metrics[gene_id] = {
            'degree': degree.get(idx, 0),
            'node_idx': idx
        }
    
    return network_metrics


def load_rgcn_predictions():
    """Load RGCN prediction scores from CV results."""
    scores = np.load(CV_DIR / "all_fold_scores.npy")
    labels = np.load(CV_DIR / "all_fold_labels.npy")
    
    # These are edge-level predictions; we'll use overall model confidence
    # For node-level, we'd need to trace which edges involve which nodes
    # Here we just report overall model performance
    mean_score = np.mean(scores)
    return mean_score, scores, labels


def load_de_info():
    """Load differential expression results."""
    de_info = {}
    
    # mRNA
    if (RESULTS_DIR / "DE_mRNA_logFC_abs_gt1.tsv").exists():
        df = pd.read_csv(RESULTS_DIR / "DE_mRNA_logFC_abs_gt1.tsv", sep='\t')
        for _, row in df.iterrows():
            de_info[row['ensembl_id']] = {
                'type': 'mRNA',
                'symbol': row.get('gene_symbol', row['ensembl_id']),
                'lfc': row.get('log2FoldChange', 0),
                'padj': row.get('padj', 1.0)
            }
    
    # lncRNA
    if (RESULTS_DIR / "DE_lncRNA_logFC_abs_gt1.tsv").exists():
        df = pd.read_csv(RESULTS_DIR / "DE_lncRNA_logFC_abs_gt1.tsv", sep='\t')
        for _, row in df.iterrows():
            de_info[row['ensembl_id']] = {
                'type': 'lncRNA',
                'symbol': row.get('gene_symbol', row['ensembl_id']),
                'lfc': row.get('log2FoldChange', 0),
                'padj': row.get('padj', 1.0)
            }
    
    # miRNA
    if (RESULTS_DIR / "DE_miRNA_logFC_abs_gt1.tsv").exists():
        df = pd.read_csv(RESULTS_DIR / "DE_miRNA_logFC_abs_gt1.tsv", sep='\t')
        for _, row in df.iterrows():
            de_info[row['mirna_id']] = {
                'type': 'miRNA',
                'symbol': row['mirna_id'],
                'lfc': row.get('log2FoldChange', 0),
                'padj': row.get('padj', 1.0)
            }
    
    return de_info


def normalize_scores(values):
    """Min-max normalize to [0, 1]."""
    values = np.array(values)
    if values.max() == values.min():
        return np.zeros_like(values)
    return (values - values.min()) / (values.max() - values.min())


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Loading graph and mappings...")
    graph, node_mapping, idx_to_gene = load_graph_and_mapping()
    
    print("Computing network metrics...")
    network_metrics = compute_network_metrics(graph, idx_to_gene)
    
    print("Loading DE results...")
    de_info = load_de_info()
    
    print("Loading RGCN predictions...")
    model_conf, scores, labels = load_rgcn_predictions()
    print(f"  Model mean prediction score: {model_conf:.3f}")
    
    # Combine metrics for nodes that have DE info AND are in the graph
    combined_data = []
    
    for gene_id, de in de_info.items():
        # Check if gene is in the network
        if gene_id in network_metrics:
            net = network_metrics[gene_id]
            combined_data.append({
                'gene_id': gene_id,
                'symbol': de['symbol'],
                'type': de['type'],
                'log2FC': de['lfc'],
                'padj': de.get('padj', 1.0),
                'abs_log2FC': abs(de['lfc']),
                'degree': net['degree'],
                'in_network': True
            })
        else:
            # Gene has DE but not in network
            combined_data.append({
                'gene_id': gene_id,
                'symbol': de['symbol'],
                'type': de['type'],
                'log2FC': de['lfc'],
                'padj': de.get('padj', 1.0),
                'abs_log2FC': abs(de['lfc']),
                'degree': 0,
                'in_network': False
            })
    
    df = pd.DataFrame(combined_data)
    print(f"Combined {len(df)} genes ({df['in_network'].sum()} in network)")
    
    # Normalize scores
    df['de_score_norm'] = normalize_scores(df['abs_log2FC'].values)
    df['degree_norm'] = normalize_scores(df['degree'].values)
    
    # Combined score with weights
    # Weight differential expression and network importance equally
    w_de = 0.5      # Weight for DE magnitude
    w_degree = 0.5  # Weight for network centrality
    
    df['combined_score'] = (
        w_de * df['de_score_norm'] + 
        w_degree * df['degree_norm']
    )
    
    # Sort by combined score
    df_sorted = df.sort_values('combined_score', ascending=False)
    
    # Save full results
    df_sorted.to_csv(OUTPUT_DIR / "combined_biomarkers.csv", index=False)
    
    # Top 50 combined biomarkers
    top50 = df_sorted.head(50)
    top50.to_csv(OUTPUT_DIR / "top50_combined_biomarkers.csv", index=False)
    
    # Print summary
    print("\nTop 20 Combined Biomarkers (DE + Network Importance)")
    print("-" * 55)
    print(f"{'Rank':<5} {'Symbol':<20} {'Type':<8} {'log2FC':>10} {'Degree':>8} {'Combined':>10}")
    print("-"*80)
    
    for i, (_, row) in enumerate(top50.head(20).iterrows(), 1):
        symbol = row['symbol'][:18] if len(str(row['symbol'])) > 18 else row['symbol']
        print(f"{i:<5} {symbol:<20} {row['type']:<8} {row['log2FC']:>10.2f} {row['degree']:>8} {row['combined_score']:>10.3f}")
    
    # Compare with DE-only ranking
    print("\nComparison: Combined vs DE-Only Ranking")
    print("-" * 40)
    
    df_de_only = df.sort_values('abs_log2FC', ascending=False)
    
    print("\nTop 10 by DE only:")
    for i, (_, row) in enumerate(df_de_only.head(10).iterrows(), 1):
        print(f"  {i}. {row['symbol']} (|log2FC|={row['abs_log2FC']:.2f})")
    
    print("\nTop 10 by Combined Score:")
    for i, (_, row) in enumerate(df_sorted.head(10).iterrows(), 1):
        print(f"  {i}. {row['symbol']} (combined={row['combined_score']:.3f}, degree={row['degree']})")
    
    # Network hubs with moderate DE
    print("\nNetwork Hubs (High Degree, in Network)")
    print("-" * 40)
    network_genes = df[df['in_network']].sort_values('degree', ascending=False)
    print(f"\nTop 10 most connected genes:")
    for i, (_, row) in enumerate(network_genes.head(10).iterrows(), 1):
        print(f"  {i}. {row['symbol']} - Degree: {row['degree']}, log2FC: {row['log2FC']:.2f}")
    
    # Summary statistics
    print("\nSummary")
    print("-" * 10)
    print(f"Total DE genes: {len(df)}")
    print(f"DE genes in network: {df['in_network'].sum()}")
    print(f"DE genes not in network: {(~df['in_network']).sum()}")
    print(f"Average degree (network genes): {df[df['in_network']]['degree'].mean():.1f}")
    print(f"Max degree: {df['degree'].max()}")
    
    print(f"\nResults saved to:")
    print(f"  - {OUTPUT_DIR / 'combined_biomarkers.csv'}")
    print(f"  - {OUTPUT_DIR / 'top50_combined_biomarkers.csv'}")


if __name__ == "__main__":
    main()
