#!/usr/bin/env python3
"""
RGCN-Integrated Biomarker Ranking

Uses the trained RGCN model to compute node-level importance scores:
1. DE Score: |log2FC| (expression dysregulation)
2. RGCN Embedding Importance: L2 norm of learned node embeddings
3. RGCN Edge Confidence: Average prediction confidence for edges involving each node
4. Network Degree: Number of edges in the ceRNA network

This truly integrates the RGCN predictions with differential expression.
"""

import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.model import RGCN_LinkPredictor

RESULTS_DIR = Path("results")
CV_DIR = RESULTS_DIR / "cv_results_prod"
OUTPUT_DIR = RESULTS_DIR / "biomarkers"


def load_graph():
    """Load the heterogeneous graph."""
    graph = torch.load(RESULTS_DIR / "hetero_graph_GBM.pt", weights_only=False)
    return graph


def load_node_mapping():
    """Load node ID mapping."""
    with open(RESULTS_DIR / "node_mapping.json") as f:
        node_mapping = json.load(f)
    idx_to_gene = {v: k for k, v in node_mapping.items()}
    return node_mapping, idx_to_gene


class RGCN_Encoder(torch.nn.Module):
    """RGCN encoder matching the trained model architecture."""
    
    def __init__(self, in_channels, hidden_channels=64, out_channels=64, num_relations=2):
        super().__init__()
        from torch_geometric.nn import RGCNConv
        self.conv1 = RGCNConv(in_channels, hidden_channels, num_relations)
        self.conv2 = RGCNConv(hidden_channels, out_channels, num_relations)
    
    def forward(self, x, edge_index, edge_type):
        x = self.conv1(x, edge_index, edge_type).relu()
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.conv2(x, edge_index, edge_type)
        return x


def load_trained_model(graph, fold=0):
    """Load a trained RGCN model from cross-validation."""
    model_path = CV_DIR / f"fold_{fold}_best_model.pt"
    
    # Initialize model matching saved architecture: 2 relations, 64 output
    model = RGCN_Encoder(
        in_channels=graph.x.shape[1],
        hidden_channels=64,
        out_channels=64,
        num_relations=2
    )
    
    # Load trained weights
    state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    
    return model


def compute_node_embeddings(model, graph):
    """Get node embeddings from the trained RGCN encoder."""
    # Ensure edge_type uses only 2 relations (0 and 1) to match trained model
    edge_type = graph.edge_attr.clone()
    edge_type = torch.clamp(edge_type, 0, 1)  # Map any edge type >= 2 to 1
    
    with torch.no_grad():
        embeddings = model(graph.x, graph.edge_index, edge_type)
    return embeddings


def compute_embedding_importance(embeddings):
    """Compute importance scores from embeddings (L2 norm)."""
    # L2 norm of each node's embedding vector
    importance = torch.norm(embeddings, p=2, dim=1).numpy()
    return importance


def compute_edge_confidence_per_node(model, graph, embeddings, idx_to_gene):
    """
    For each node, compute the average edge confidence score
    using dot-product similarity between embeddings.
    """
    edge_index = graph.edge_index
    num_nodes = graph.num_nodes
    
    # Compute edge scores via dot product (common link prediction approach)
    with torch.no_grad():
        src_emb = embeddings[edge_index[0]]
        dst_emb = embeddings[edge_index[1]]
        # Dot product + sigmoid for probability
        edge_scores = torch.sigmoid((src_emb * dst_emb).sum(dim=1)).numpy()
    
    # Aggregate confidence scores per node
    node_confidences = defaultdict(list)
    
    for i in range(edge_index.shape[1]):
        src, dst = edge_index[0, i].item(), edge_index[1, i].item()
        score = edge_scores[i]
        node_confidences[src].append(score)
        node_confidences[dst].append(score)
    
    # Average confidence per node
    avg_confidence = {}
    for node_idx in range(num_nodes):
        if node_idx in node_confidences:
            avg_confidence[node_idx] = np.mean(node_confidences[node_idx])
        else:
            avg_confidence[node_idx] = 0.0
    
    return avg_confidence


def compute_novel_edge_potential(model, graph, embeddings, idx_to_gene, top_k=1000):
    """
    Find potential novel edges (not in graph) with high RGCN confidence.
    This identifies nodes that could have undiscovered interactions.
    """
    num_nodes = graph.num_nodes
    existing_edges = set(map(tuple, graph.edge_index.t().numpy()))
    
    # Sample random non-edges and score them
    novel_edge_scores = defaultdict(list)
    
    np.random.seed(42)
    sampled = 0
    attempts = 0
    max_attempts = top_k * 100
    
    candidate_edges = []
    while sampled < top_k and attempts < max_attempts:
        src = np.random.randint(0, num_nodes)
        dst = np.random.randint(0, num_nodes)
        if src != dst and (src, dst) not in existing_edges:
            candidate_edges.append([src, dst])
            sampled += 1
        attempts += 1
    
    if candidate_edges:
        candidate_tensor = torch.tensor(candidate_edges, dtype=torch.long).t()
        
        with torch.no_grad():
            logits = model.decode(embeddings, candidate_tensor)
            probs = torch.sigmoid(logits).numpy()
        
        # High-confidence novel edges (potential discoveries)
        for i, (src, dst) in enumerate(candidate_edges):
            if probs[i] > 0.5:  # Model thinks this should be an edge
                novel_edge_scores[src].append(probs[i])
                novel_edge_scores[dst].append(probs[i])
    
    # Average novel edge potential per node
    novel_potential = {}
    for node_idx in range(num_nodes):
        if node_idx in novel_edge_scores:
            novel_potential[node_idx] = np.mean(novel_edge_scores[node_idx])
        else:
            novel_potential[node_idx] = 0.0
    
    return novel_potential


def load_de_info():
    """Load differential expression results."""
    de_info = {}
    
    for fname, id_col, rna_type in [
        ("DE_mRNA_logFC_abs_gt1.tsv", "ensembl_id", "mRNA"),
        ("DE_lncRNA_logFC_abs_gt1.tsv", "ensembl_id", "lncRNA"),
        ("DE_miRNA_logFC_abs_gt1.tsv", "mirna_id", "miRNA"),
    ]:
        fpath = RESULTS_DIR / fname
        if fpath.exists():
            df = pd.read_csv(fpath, sep='\t')
            for _, row in df.iterrows():
                gene_id = row[id_col]
                de_info[gene_id] = {
                    'type': rna_type,
                    'symbol': row.get('gene_symbol', gene_id) if rna_type != 'miRNA' else gene_id,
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


def ensemble_across_folds(graph, idx_to_gene, num_folds=10):
    """
    Average RGCN metrics across all trained folds for robustness.
    """
    all_embedding_importance = []
    all_edge_confidence = []
    
    for fold in range(num_folds):
        model_path = CV_DIR / f"fold_{fold}_best_model.pt"
        if not model_path.exists():
            continue
        
        print(f"  Processing fold {fold}...")
        model = load_trained_model(graph, fold)
        embeddings = compute_node_embeddings(model, graph)
        
        # Embedding importance
        emb_imp = compute_embedding_importance(embeddings)
        all_embedding_importance.append(emb_imp)
        
        # Edge confidence
        edge_conf = compute_edge_confidence_per_node(model, graph, embeddings, idx_to_gene)
        all_edge_confidence.append(edge_conf)
    
    # Average across folds
    avg_embedding_importance = np.mean(all_embedding_importance, axis=0)
    
    avg_edge_confidence = {}
    for node_idx in range(graph.num_nodes):
        confidences = [ec.get(node_idx, 0) for ec in all_edge_confidence]
        avg_edge_confidence[node_idx] = np.mean(confidences)
    
    return avg_embedding_importance, avg_edge_confidence


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Loading graph...")
    graph = load_graph()
    node_mapping, idx_to_gene = load_node_mapping()
    
    print("Loading DE results...")
    de_info = load_de_info()
    
    print("Computing RGCN metrics across all folds...")
    embedding_importance, edge_confidence = ensemble_across_folds(graph, idx_to_gene)
    
    # Compute degree from graph
    edge_index = graph.edge_index.numpy()
    degree = defaultdict(int)
    for i in range(edge_index.shape[1]):
        degree[edge_index[0, i]] += 1
        degree[edge_index[1, i]] += 1
    
    # Build combined dataframe
    print("\nBuilding combined ranking...")
    combined_data = []
    
    for gene_id, info in de_info.items():
        if gene_id in node_mapping:
            node_idx = node_mapping[gene_id]
            combined_data.append({
                'gene_id': gene_id,
                'symbol': info['symbol'],
                'type': info['type'],
                'log2FC': info['lfc'],
                'abs_log2FC': abs(info['lfc']),
                'degree': degree.get(node_idx, 0),
                'embedding_importance': embedding_importance[node_idx],
                'edge_confidence': edge_confidence.get(node_idx, 0),
                'in_network': True
            })
        else:
            combined_data.append({
                'gene_id': gene_id,
                'symbol': info['symbol'],
                'type': info['type'],
                'log2FC': info['lfc'],
                'abs_log2FC': abs(info['lfc']),
                'degree': 0,
                'embedding_importance': 0,
                'edge_confidence': 0,
                'in_network': False
            })
    
    df = pd.DataFrame(combined_data)
    
    # Normalize scores
    df['de_norm'] = normalize_scores(df['abs_log2FC'].values)
    df['degree_norm'] = normalize_scores(df['degree'].values)
    df['emb_norm'] = normalize_scores(df['embedding_importance'].values)
    df['conf_norm'] = normalize_scores(df['edge_confidence'].values)
    
    # Combined RGCN score (embedding + confidence)
    df['rgcn_score'] = 0.5 * df['emb_norm'] + 0.5 * df['conf_norm']
    
    # Final combined score: DE + RGCN
    w_de = 0.4      # DE magnitude
    w_rgcn = 0.4    # RGCN importance
    w_degree = 0.2  # Network centrality
    
    df['combined_score'] = (
        w_de * df['de_norm'] + 
        w_rgcn * df['rgcn_score'] + 
        w_degree * df['degree_norm']
    )
    
    # Sort by combined score
    df_sorted = df.sort_values('combined_score', ascending=False)
    
    # Save results
    df_sorted.to_csv(OUTPUT_DIR / "rgcn_integrated_biomarkers.csv", index=False)
    df_sorted.head(50).to_csv(OUTPUT_DIR / "top50_rgcn_biomarkers.csv", index=False)
    
    # Print results
    print("\nTop 20 RGCN-Integrated Biomarkers")
    print("-" * 40)
    print(f"{'Rank':<5} {'Symbol':<20} {'Type':<8} {'log2FC':>8} {'Degree':>6} {'RGCN':>8} {'Combined':>10}")
    print("-"*90)
    
    for i, (_, row) in enumerate(df_sorted.head(20).iterrows(), 1):
        symbol = str(row['symbol'])[:18]
        print(f"{i:<5} {symbol:<20} {row['type']:<8} {row['log2FC']:>8.2f} {row['degree']:>6} {row['rgcn_score']:>8.3f} {row['combined_score']:>10.3f}")
    
    # Show what RGCN adds vs DE-only
    print("\nGenes Promoted by RGCN (High RGCN score, moderate DE)")
    print("-" * 60)
    
    # Find genes where RGCN rank >> DE rank
    df_sorted['rgcn_rank'] = df_sorted['rgcn_score'].rank(ascending=False)
    df_sorted['de_rank'] = df_sorted['abs_log2FC'].rank(ascending=False)
    df_sorted['rank_improvement'] = df_sorted['de_rank'] - df_sorted['rgcn_rank']
    
    promoted = df_sorted[df_sorted['in_network']].nlargest(10, 'rank_improvement')
    
    print(f"{'Symbol':<20} {'Type':<8} {'log2FC':>8} {'RGCN':>8} {'DE Rank':>10} {'RGCN Rank':>10}")
    print("-"*70)
    for _, row in promoted.iterrows():
        print(f"{row['symbol']:<20} {row['type']:<8} {row['log2FC']:>8.2f} {row['rgcn_score']:>8.3f} {row['de_rank']:>10.0f} {row['rgcn_rank']:>10.0f}")
    
    # Summary
    print("\nSummary")
    print("-" * 10)
    print(f"Total genes: {len(df)}")
    print(f"Genes in network (with RGCN embeddings): {df['in_network'].sum()}")
    print(f"\nScoring weights:")
    print(f"  - DE magnitude: {w_de*100:.0f}%")
    print(f"  - RGCN importance: {w_rgcn*100:.0f}%")
    print(f"  - Network degree: {w_degree*100:.0f}%")
    print(f"\nRGCN metrics include:")
    print(f"  - Embedding importance: L2 norm of learned node embeddings")
    print(f"  - Edge confidence: Average model confidence for edges involving the node")
    
    print(f"\nResults saved to:")
    print(f"  - {OUTPUT_DIR / 'rgcn_integrated_biomarkers.csv'}")
    print(f"  - {OUTPUT_DIR / 'top50_rgcn_biomarkers.csv'}")


if __name__ == "__main__":
    main()
