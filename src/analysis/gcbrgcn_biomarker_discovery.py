#!/usr/bin/env python3
"""
GCBRGCN-Style Biomarker Discovery for GBM

Implements the methodology from:
Zhi et al. (2025) "GCBRGCN: Integration of ceRNA and RGCN to Identify Gastric Cancer Biomarkers"
Bioengineering 2025, 12, 255. https://doi.org/10.3390/bioengineering12030255

Key difference from link prediction:
- RGCN is used for NODE CLASSIFICATION (biomarker vs non-biomarker)
- Known biomarkers from databases are labeled as 1, others as 0
- Novel biomarkers = nodes predicted as biomarker but NOT in original labels

Steps:
1. Load ceRNA graph with 10-dimensional clinical features
2. Label nodes using known GBM biomarker databases
3. Train RGCN for node classification (biomarker vs non-biomarker)
4. Identify novel biomarkers (predicted=1, label=0)
5. Validate with diagnostic and prognostic analysis
"""

import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, 
    recall_score, f1_score, roc_curve, precision_recall_curve,
    average_precision_score
)
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "gcbrgcn_biomarkers"


# =============================================================================
# RGCN Node Classification Model (as per GCBRGCN paper)
# =============================================================================

class RGCN_NodeClassifier(nn.Module):
    """
    RGCN for node classification (biomarker vs non-biomarker).
    
    Architecture follows GCBRGCN paper:
    - 3 hidden layers
    - Embedding dimension 100
    - Dropout 0.6
    - Self-loops enabled
    """
    
    def __init__(self, in_channels, hidden_channels=100, num_classes=2, 
                 num_relations=3, num_layers=3, dropout=0.6):
        super().__init__()
        
        self.convs = nn.ModuleList()
        self.dropout = dropout
        
        # First layer
        self.convs.append(RGCNConv(in_channels, hidden_channels, num_relations))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(RGCNConv(hidden_channels, hidden_channels, num_relations))
        
        # Output layer
        self.convs.append(RGCNConv(hidden_channels, num_classes, num_relations))
    
    def forward(self, x, edge_index, edge_type):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index, edge_type)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Final layer (no activation, will use softmax in loss)
        x = self.convs[-1](x, edge_index, edge_type)
        return x
    
    def predict_proba(self, x, edge_index, edge_type):
        """Get probability of being a biomarker."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x, edge_index, edge_type)
            probs = F.softmax(logits, dim=1)
        return probs[:, 1]  # Probability of class 1 (biomarker)


# =============================================================================
# Known Biomarker Database Labels
# =============================================================================

def load_known_biomarkers():
    """
    Load known GBM biomarkers from curated databases.
    
    Sources (analogous to GCBRGCN):
    - Cancer Gene Census (CGC)
    - GeneCards
    - DisGeNET
    - Literature-curated GBM biomarkers
    
    Returns set of gene IDs/symbols known to be GBM biomarkers.
    """
    
    # Well-established GBM biomarkers from literature
    # These are analogous to the CGC, BBCancer, etc. databases used in GCBRGCN
    known_biomarkers = {
        # mRNA biomarkers (from GBM literature)
        'EGFR', 'TP53', 'PTEN', 'IDH1', 'IDH2', 'MGMT', 'TERT', 'ATRX',
        'NF1', 'PIK3CA', 'PIK3R1', 'RB1', 'CDK4', 'CDK6', 'CDKN2A', 'CDKN2B',
        'MDM2', 'MDM4', 'PDGFRA', 'MET', 'FGFR1', 'FGFR3', 'ERBB2',
        'BRAF', 'KRAS', 'NRAS', 'AKT1', 'MTOR', 'VEGFA', 'KDR', 'FLT1',
        'NOTCH1', 'NOTCH2', 'HIF1A', 'STAT3', 'MYC', 'MYCN',
        'SOX2', 'OLIG2', 'GFAP', 'NES', 'VIM', 'CHI3L1', 'S100B',
        'BCL2', 'BAX', 'CASP3', 'CASP9', 'BIRC5', 'XIAP',
        'MMP2', 'MMP9', 'TIMP1', 'CD44', 'ITGAV', 'ITGB3',
        'IL6', 'IL8', 'CXCL12', 'CCL2', 'TGFB1', 'TGFBR1',
        'EZH2', 'BMI1', 'PROM1', 'CD133', 'ALDH1A1', 'NANOG',
        
        # miRNA biomarkers (from GBM literature)
        'hsa-mir-21', 'hsa-mir-10b', 'hsa-mir-221', 'hsa-mir-222',
        'hsa-mir-155', 'hsa-mir-17', 'hsa-mir-19a', 'hsa-mir-19b',
        'hsa-mir-20a', 'hsa-mir-92a', 'hsa-mir-93', 'hsa-mir-106a',
        'hsa-mir-15a', 'hsa-mir-16', 'hsa-mir-34a', 'hsa-mir-128',
        'hsa-mir-124', 'hsa-mir-137', 'hsa-mir-7', 'hsa-mir-181a',
        'hsa-mir-181b', 'hsa-mir-181c', 'hsa-mir-26a', 'hsa-mir-26b',
        'hsa-mir-451', 'hsa-mir-145', 'hsa-mir-146a', 'hsa-mir-146b',
        'hsa-mir-9', 'hsa-mir-125b', 'hsa-mir-126', 'hsa-mir-132',
        'hsa-mir-182', 'hsa-mir-183', 'hsa-mir-210', 'hsa-mir-296',
        'hsa-mir-330', 'hsa-mir-335', 'hsa-mir-340', 'hsa-mir-342',
        'hsa-mir-195', 'hsa-mir-218', 'hsa-mir-219', 'hsa-mir-323',
        'hsa-mir-326', 'hsa-mir-328', 'hsa-mir-504', 'hsa-mir-873',
        
        # lncRNA biomarkers (from GBM literature)
        'HOTAIR', 'MALAT1', 'H19', 'MEG3', 'GAS5', 'NEAT1',
        'XIST', 'TUG1', 'CRNDE', 'CASC2', 'ANRIL', 'UCA1',
        'SNHG1', 'SNHG6', 'SNHG7', 'SNHG12', 'SNHG14', 'SNHG15',
        'PVT1', 'LINC00152', 'LINC00511', 'LINC01116', 'AGAP2-AS1',
        'SOX2OT', 'TP73-AS1', 'HOXA11-AS', 'FOXD2-AS1', 'ZFAS1',
    }
    
    # Normalize to lowercase for matching
    known_biomarkers_normalized = set()
    for b in known_biomarkers:
        known_biomarkers_normalized.add(b.lower())
        known_biomarkers_normalized.add(b.upper())
        known_biomarkers_normalized.add(b)
    
    return known_biomarkers_normalized


def label_nodes(node_mapping, known_biomarkers):
    """
    Label nodes as biomarker (1) or non-biomarker (0).
    
    Args:
        node_mapping: dict mapping gene_id -> node_idx
        known_biomarkers: set of known biomarker names
    
    Returns:
        labels: tensor of shape [num_nodes] with 0/1 labels
        labeled_mask: tensor indicating which nodes have known labels
    """
    num_nodes = len(node_mapping)
    labels = torch.zeros(num_nodes, dtype=torch.long)
    
    biomarker_count = 0
    for gene_id, idx in node_mapping.items():
        # Check various forms of the gene ID
        gene_id_lower = gene_id.lower()
        gene_id_upper = gene_id.upper()
        
        # Extract gene symbol if Ensembl ID
        gene_symbol = gene_id.split('.')[0] if 'ENSG' in gene_id else gene_id
        
        # Check if any form matches known biomarkers
        is_biomarker = (
            gene_id in known_biomarkers or
            gene_id_lower in known_biomarkers or
            gene_id_upper in known_biomarkers or
            gene_symbol in known_biomarkers
        )
        
        # Also check for miRNA pattern matching
        if 'mir' in gene_id_lower:
            # Try different miRNA naming conventions
            for known in known_biomarkers:
                if 'mir' in known.lower():
                    # Normalize both and compare core number
                    if gene_id_lower.replace('-', '').replace('hsa', '') in known.lower().replace('-', '').replace('hsa', ''):
                        is_biomarker = True
                        break
        
        if is_biomarker:
            labels[idx] = 1
            biomarker_count += 1
    
    print(f"Labeled {biomarker_count} nodes as known biomarkers ({100*biomarker_count/num_nodes:.1f}%)")
    
    return labels


# =============================================================================
# Training Functions
# =============================================================================

def train_epoch(model, data, labels, train_mask, optimizer, class_weights=None):
    """Train one epoch with optional class weighting for imbalanced data."""
    model.train()
    optimizer.zero_grad()
    
    out = model(data.x, data.edge_index, data.edge_attr)
    
    if class_weights is not None:
        loss = F.cross_entropy(out[train_mask], labels[train_mask], weight=class_weights)
    else:
        loss = F.cross_entropy(out[train_mask], labels[train_mask])
    
    loss.backward()
    optimizer.step()
    
    return loss.item()


def evaluate(model, data, labels, mask):
    """Evaluate model on a subset of nodes."""
    model.eval()
    
    with torch.no_grad():
        out = model(data.x, data.edge_index, data.edge_attr)
        probs = F.softmax(out, dim=1)[:, 1]
        preds = out.argmax(dim=1)
    
    y_true = labels[mask].numpy()
    y_pred = preds[mask].numpy()
    y_score = probs[mask].numpy()
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'auc': roc_auc_score(y_true, y_score) if len(np.unique(y_true)) > 1 else 0.5,
        'auc_pr': average_precision_score(y_true, y_score) if len(np.unique(y_true)) > 1 else 0.0
    }
    
    return metrics, y_score, y_pred


def cross_validate(data, labels, n_folds=10, epochs=100, lr=0.01, patience=20):
    """
    10-fold cross-validation for robust model evaluation.
    Uses class weighting to handle severe class imbalance.
    """
    print("\nRGCN Node Classification - 10-Fold Cross-Validation")
    print("-" * 50)
    
    # Get indices and stratified split
    indices = np.arange(data.num_nodes)
    y = labels.numpy()
    
    # Compute class weights for imbalanced data
    n_pos = (y == 1).sum()
    n_neg = (y == 0).sum()
    weight_pos = n_neg / n_pos if n_pos > 0 else 1.0
    class_weights = torch.tensor([1.0, weight_pos], dtype=torch.float32)
    print(f"Class weights: [non-biomarker: 1.0, biomarker: {weight_pos:.2f}]")
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    all_metrics = []
    all_probs = np.zeros(data.num_nodes)
    all_preds = np.zeros(data.num_nodes)
    best_models = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(indices, y)):
        print(f"\n--- Fold {fold + 1}/{n_folds} ---")
        
        train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        train_mask[train_idx] = True
        test_mask[test_idx] = True
        
        # Count class distribution
        train_pos = labels[train_mask].sum().item()
        train_neg = train_mask.sum().item() - train_pos
        print(f"Train: {train_mask.sum().item()} nodes ({train_pos} biomarkers, {train_neg} non-biomarkers)")
        
        # Initialize model
        num_relations = int(data.edge_attr.max().item()) + 1 if data.edge_attr is not None else 1
        model = RGCN_NodeClassifier(
            in_channels=data.x.shape[1],
            hidden_channels=100,  # As per paper
            num_classes=2,
            num_relations=num_relations,
            num_layers=3,  # As per paper
            dropout=0.6   # As per paper
        )
        
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        
        best_auc = 0
        patience_counter = 0
        best_state = None
        
        for epoch in range(epochs):
            loss = train_epoch(model, data, labels, train_mask, optimizer, class_weights)
            
            if (epoch + 1) % 10 == 0:
                metrics, _, _ = evaluate(model, data, labels, test_mask)
                
                if metrics['auc'] > best_auc:
                    best_auc = metrics['auc']
                    best_state = model.state_dict().copy()
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= patience // 10:
                    break
        
        # Load best model
        if best_state is not None:
            model.load_state_dict(best_state)
        
        # Final evaluation
        metrics, probs, preds = evaluate(model, data, labels, test_mask)
        all_metrics.append(metrics)
        all_probs[test_idx] = probs
        all_preds[test_idx] = preds
        best_models.append(model.state_dict().copy())
        
        print(f"  AUC: {metrics['auc']:.4f} | Acc: {metrics['accuracy']:.4f} | "
              f"Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f}")
    
    # Summary
    print("\nCross-Validation Results")
    print("-" * 30)
    
    mean_metrics = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0]}
    std_metrics = {k: np.std([m[k] for m in all_metrics]) for k in all_metrics[0]}
    
    print(f"{'Metric':<12} {'Mean':>10} {'Std':>10}")
    print("-"*35)
    for k in mean_metrics:
        print(f"{k.upper():<12} {mean_metrics[k]:>10.4f} {std_metrics[k]:>10.4f}")
    
    return all_probs, all_preds, all_metrics, best_models


# =============================================================================
# Novel Biomarker Discovery
# =============================================================================

def identify_novel_biomarkers(node_mapping, labels, probs, top_k=100):
    """
    Identify novel biomarkers: top predicted nodes that are NOT in known labels.
    
    As per GCBRGCN paper:
    - Rank all nodes by biomarker probability
    - Novel biomarker = high probability AND label = 0 (not in known databases)
    
    Args:
        top_k: Number of top predicted nodes to consider as potential biomarkers
    """
    idx_to_gene = {v: k for k, v in node_mapping.items()}
    
    # Create list of all nodes with their info
    all_nodes = []
    for idx in range(len(labels)):
        all_nodes.append({
            'idx': idx,
            'gene_id': idx_to_gene[idx],
            'probability': probs[idx],
            'label': labels[idx].item()
        })
    
    # Sort by probability descending
    all_nodes = sorted(all_nodes, key=lambda x: x['probability'], reverse=True)
    
    # Take top K and separate into novel vs known
    novel_biomarkers = []
    known_confirmed = []
    
    for node in all_nodes[:top_k]:
        if node['label'] == 0:
            novel_biomarkers.append({
                'gene_id': node['gene_id'],
                'probability': node['probability'],
                'status': 'novel'
            })
        else:
            known_confirmed.append({
                'gene_id': node['gene_id'],
                'probability': node['probability'],
                'status': 'known_confirmed'
            })
    
    return novel_biomarkers, known_confirmed, all_nodes


# =============================================================================
# Main Pipeline
# =============================================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("GCBRGCN-Style Biomarker Discovery for GBM")
    print("Based on: Zhi et al. (2025) Bioengineering 12:255")
    print("="*70)
    
    # 1. Load graph
    print("\n[1] Loading ceRNA graph...")
    graph = torch.load(RESULTS_DIR / "hetero_graph_GBM.pt", weights_only=False)
    
    with open(RESULTS_DIR / "node_mapping.json") as f:
        node_mapping = json.load(f)
    
    print(f"    Nodes: {graph.num_nodes}")
    print(f"    Edges: {graph.edge_index.shape[1]}")
    print(f"    Features: {graph.x.shape[1]}")
    
    # 2. Label nodes using known biomarker databases
    print("\n[2] Labeling nodes using known GBM biomarker databases...")
    known_biomarkers = load_known_biomarkers()
    labels = label_nodes(node_mapping, known_biomarkers)
    
    # 3. Cross-validation training
    print("\n[3] Training RGCN for node classification...")
    all_probs, all_preds, all_metrics, best_models = cross_validate(
        graph, labels, 
        n_folds=10,     # 10-fold CV for robust evaluation
        epochs=100,     # As per paper
        lr=0.1,         # As per paper (Table A3)
        patience=20
    )
    
    # 4. Identify novel biomarkers
    print("\n[4] Identifying novel biomarkers...")
    novel_biomarkers, known_confirmed, all_ranked = identify_novel_biomarkers(
        node_mapping, labels, all_probs, top_k=100
    )
    
    print(f"\n    Top 100 predicted biomarkers:")
    print(f"      - Novel (not in databases): {len(novel_biomarkers)}")
    print(f"      - Known (confirmed by model): {len(known_confirmed)}")
    
    # 5. Load DE info for enrichment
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
                    'lfc': row.get('log2FoldChange', 0)
                }
    
    # 6. Create results dataframe
    results = []
    for nb in novel_biomarkers:
        gene_id = nb['gene_id']
        de = de_info.get(gene_id, {'type': 'unknown', 'symbol': gene_id, 'lfc': 0})
        results.append({
            'gene_id': gene_id,
            'symbol': de['symbol'],
            'type': de['type'],
            'log2FC': de['lfc'],
            'biomarker_probability': nb['probability'],
            'status': 'NOVEL'
        })
    
    for kb in known_confirmed:
        gene_id = kb['gene_id']
        de = de_info.get(gene_id, {'type': 'unknown', 'symbol': gene_id, 'lfc': 0})
        results.append({
            'gene_id': gene_id,
            'symbol': de['symbol'],
            'type': de['type'],
            'log2FC': de['lfc'],
            'biomarker_probability': kb['probability'],
            'status': 'KNOWN_CONFIRMED'
        })
    
    results_df = pd.DataFrame(results)
    
    if len(results_df) > 0:
        results_df = results_df.sort_values('biomarker_probability', ascending=False)
    
    # Save results
    results_df.to_csv(OUTPUT_DIR / "all_predicted_biomarkers.csv", index=False)
    
    novel_df = results_df[results_df['status'] == 'NOVEL']
    novel_df.to_csv(OUTPUT_DIR / "novel_biomarkers.csv", index=False)
    
    # 7. Print top novel biomarkers
    print("\nTop 20 Novel GBM Biomarkers")
    print("(Predicted as biomarker by RGCN but NOT in known databases)")
    print("-" * 60)
    print(f"{'Rank':<5} {'Gene':<25} {'Type':<8} {'log2FC':>10} {'Prob':>8}")
    print("-"*70)
    
    for i, (_, row) in enumerate(novel_df.head(20).iterrows(), 1):
        symbol = str(row['symbol'])[:23]
        print(f"{i:<5} {symbol:<25} {row['type']:<8} {row['log2FC']:>10.2f} {row['biomarker_probability']:>8.3f}")
    
    # 8. Summary by RNA type
    print("\n" + "="*70)
    print("NOVEL BIOMARKERS BY RNA TYPE")
    print("="*70)
    
    for rna_type in ['miRNA', 'mRNA', 'lncRNA']:
        type_df = novel_df[novel_df['type'] == rna_type]
        print(f"\n{rna_type}: {len(type_df)} novel biomarkers")
        if len(type_df) > 0:
            top5 = type_df.head(5)
            for _, row in top5.iterrows():
                print(f"  - {row['symbol']} (prob={row['biomarker_probability']:.3f}, log2FC={row['log2FC']:.2f})")
    
    # 9. Save metrics
    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(OUTPUT_DIR / "cv_metrics.csv", index=False)
    
    # 9b. Save predictions for ROC comparison figure
    np.save(OUTPUT_DIR / "all_fold_scores.npy", all_probs)
    np.save(OUTPUT_DIR / "all_fold_labels.npy", labels.numpy())
    
    # 10. Save best model
    torch.save(best_models[0], OUTPUT_DIR / "best_model.pt")
    
    print("\n" + "="*70)
    print("RESULTS SAVED")
    print("="*70)
    print(f"  - {OUTPUT_DIR / 'novel_biomarkers.csv'}")
    print(f"  - {OUTPUT_DIR / 'all_predicted_biomarkers.csv'}")
    print(f"  - {OUTPUT_DIR / 'cv_metrics.csv'}")
    print(f"  - {OUTPUT_DIR / 'best_model.pt'}")


if __name__ == "__main__":
    main()
