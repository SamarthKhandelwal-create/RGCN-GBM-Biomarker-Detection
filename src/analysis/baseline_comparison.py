#!/usr/bin/env python3
"""
Baseline Model Comparison for Node Classification

Compares RGCN against traditional ML models for biomarker classification:
- Random Forest
- Multi-Layer Perceptron (MLP)
- Logistic Regression

Following Zhi et al. (2025) methodology for fair comparison.
"""

import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, average_precision_score
)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "gcbrgcn_biomarkers" / "baseline_comparison"


def load_known_biomarkers():
    """Load known GBM biomarkers from file, with legacy fallback set."""
    known_biomarkers = set()

    biomarker_file = Path("data") / "known_gbm_biomarkers.json"
    if biomarker_file.exists():
        try:
            with open(biomarker_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, dict):
                for v in data.values():
                    if isinstance(v, list):
                        known_biomarkers.update(str(x).lower() for x in v)
                    elif isinstance(v, str):
                        known_biomarkers.add(v.lower())
            elif isinstance(data, list):
                known_biomarkers.update(str(x).lower() for x in data)
        except Exception:
            pass

    fallback = {
        # Cancer Gene Census - GBM related
        'egfr', 'tp53', 'pten', 'cdkn2a', 'cdkn2b', 'rb1', 'nf1',
        'pdgfra', 'idh1', 'idh2', 'atrx', 'tert', 'pik3ca', 'pik3r1',
        
        # GBM-specific from literature
        'mgmt', 'vegfa', 'mki67', 'cdkn1a', 'mdm2', 'cdk4', 'cdk6',
        'met', 'erbb2', 'akt1', 'mtor', 'mapk1', 'mapk3',
        
        # miRNAs associated with GBM
        'hsa-mir-21', 'hsa-mir-10b', 'hsa-mir-221', 'hsa-mir-222',
        'hsa-mir-34a', 'hsa-mir-128', 'hsa-mir-137', 'hsa-mir-7',
        'hsa-mir-181a', 'hsa-mir-181b', 'hsa-mir-26a', 'hsa-mir-451',
        
        # lncRNAs in GBM
        'hotair', 'malat1', 'h19', 'meg3', 'gas5', 'neat1',
    }
    known_biomarkers.update(fallback)
    return known_biomarkers


def label_nodes(node_mapping, known_biomarkers):
    """Label nodes as biomarker (1) or non-biomarker (0)."""
    labels = torch.zeros(len(node_mapping), dtype=torch.long)
    
    for gene_id, idx in node_mapping.items():
        gene_lower = gene_id.lower()
        gene_symbol = gene_id.split('.')[0].lower()
        
        if gene_lower in known_biomarkers or gene_symbol in known_biomarkers:
            labels[idx] = 1
    
    return labels


def run_baseline_models(X, y, n_folds=10):
    """
    Run baseline models with 10-fold cross-validation.
    
    Models:
    - Random Forest
    - MLP (Multi-Layer Perceptron)
    - Logistic Regression
    """
    print("\nBaseline Model Comparison - 10-Fold Cross-Validation")
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Class weights for imbalanced data
    n_pos = (y == 1).sum()
    n_neg = (y == 0).sum()
    class_weight = {0: 1.0, 1: n_neg / n_pos}
    
    print(f"\nData: {len(y)} samples, {(y==1).sum()} biomarkers ({100*(y==1).sum()/len(y):.1f}%)")
    print(f"Class weight for biomarkers: {class_weight[1]:.2f}")
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(
            class_weight=class_weight,
            max_iter=1000,
            random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            class_weight=class_weight,
            random_state=42,
            n_jobs=-1
        ),
        'MLP': MLPClassifier(
            hidden_layer_sizes=(100, 50),
            max_iter=500,
            random_state=42,
            early_stopping=True
        ),
    }
    
    results = {}
    
    for model_name, model in models.items():
        print(f"\n--- {model_name} ---")
        
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        fold_metrics = []
        all_probs = np.zeros(len(y))
        all_preds = np.zeros(len(y))
        
        for fold, (train_idx, test_idx) in enumerate(skf.split(X_scaled, y)):
            X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Train
            model_clone = clone_model(model)
            model_clone.fit(X_train, y_train)
            
            # Predict
            y_prob = model_clone.predict_proba(X_test)[:, 1]
            y_pred = model_clone.predict(X_test)
            
            all_probs[test_idx] = y_prob
            all_preds[test_idx] = y_pred
            
            # Metrics for this fold
            metrics = compute_metrics(y_test, y_pred, y_prob)
            fold_metrics.append(metrics)
        
        # Aggregate metrics
        mean_metrics = {k: np.mean([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
        std_metrics = {k: np.std([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
        
        results[model_name] = {
            'mean': mean_metrics,
            'std': std_metrics,
            'all_probs': all_probs,
            'all_preds': all_preds
        }
        
        print(f"  AUC: {mean_metrics['auc']:.4f} ± {std_metrics['auc']:.4f}")
        print(f"  Accuracy: {mean_metrics['accuracy']:.4f} ± {std_metrics['accuracy']:.4f}")
        print(f"  F1: {mean_metrics['f1']:.4f} ± {std_metrics['f1']:.4f}")
    
    return results


def clone_model(model):
    """Clone a sklearn model."""
    from sklearn.base import clone
    return clone(model)


def compute_metrics(y_true, y_pred, y_prob):
    """Compute classification metrics."""
    metrics = {}
    
    # AUC-ROC
    if len(np.unique(y_true)) > 1:
        metrics['auc'] = roc_auc_score(y_true, y_prob)
        metrics['auc_pr'] = average_precision_score(y_true, y_prob)
    else:
        metrics['auc'] = 0.5
        metrics['auc_pr'] = 0.0
    
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
    metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
    
    return metrics


def load_rgcn_results():
    """Load RGCN results from current CV outputs (with legacy fallback)."""
    candidates = [
        RESULTS_DIR / "cv_results" / "fold_results.csv",
        RESULTS_DIR / "cv_results_prod" / "fold_results.csv",
        RESULTS_DIR / "gcbrgcn_biomarkers" / "cv_metrics.csv",
    ]

    cv_metrics_path = next((p for p in candidates if p.exists()), None)
    if cv_metrics_path is None:
        return None
    
    df = pd.read_csv(cv_metrics_path)
    auc_col = 'auc' if 'auc' in df.columns else ('roc_auc' if 'roc_auc' in df.columns else None)
    aupr_col = 'auc_pr' if 'auc_pr' in df.columns else ('pr_auc' if 'pr_auc' in df.columns else None)
    if auc_col is None:
        return None

    mean_metrics = {
        'auc': df[auc_col].mean(),
        'accuracy': df['accuracy'].mean() if 'accuracy' in df.columns else np.nan,
        'precision': df['precision'].mean() if 'precision' in df.columns else np.nan,
        'recall': df['recall'].mean() if 'recall' in df.columns else np.nan,
        'f1': df['f1'].mean() if 'f1' in df.columns else np.nan,
        'auc_pr': df[aupr_col].mean() if aupr_col is not None else np.nan
    }
    std_metrics = {
        'auc': df[auc_col].std(),
        'accuracy': df['accuracy'].std() if 'accuracy' in df.columns else np.nan,
        'precision': df['precision'].std() if 'precision' in df.columns else np.nan,
        'recall': df['recall'].std() if 'recall' in df.columns else np.nan,
        'f1': df['f1'].std() if 'f1' in df.columns else np.nan,
        'auc_pr': df[aupr_col].std() if aupr_col is not None else np.nan
    }
    return {'mean': mean_metrics, 'std': std_metrics}


def generate_comparison_table(results, rgcn_results):
    """Generate and save comparison table."""
    
    # Add RGCN to results
    if rgcn_results:
        results['RGCN'] = rgcn_results
    
    # Create DataFrame
    rows = []
    for model_name, res in results.items():
        row = {
            'Model': model_name,
            'AUC-ROC': f"{res['mean']['auc']:.4f} ± {res['std']['auc']:.4f}",
            'AUC-PR': f"{res['mean']['auc_pr']:.4f} ± {res['std']['auc_pr']:.4f}",
            'Accuracy': f"{res['mean']['accuracy']:.4f} ± {res['std']['accuracy']:.4f}",
            'Precision': f"{res['mean']['precision']:.4f} ± {res['std']['precision']:.4f}",
            'Recall': f"{res['mean']['recall']:.4f} ± {res['std']['recall']:.4f}",
            'F1': f"{res['mean']['f1']:.4f} ± {res['std']['f1']:.4f}",
            'AUC_mean': res['mean']['auc'],  # For sorting
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df = df.sort_values('AUC_mean', ascending=False)
    df = df.drop('AUC_mean', axis=1)
    
    return df


def main():
    print("\nBaseline Model Comparison for Node Classification")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load graph
    graph_path = RESULTS_DIR / "hetero_graph_GBM.pt"
    if not graph_path.exists():
        print(f"ERROR: {graph_path} not found")
        return
    
    graph = torch.load(graph_path, weights_only=False)
    
    # Load node mapping
    with open(RESULTS_DIR / "node_mapping.json") as f:
        node_mapping = json.load(f)
    
    # Get features and labels
    X = graph.x.numpy()
    known_biomarkers = load_known_biomarkers()
    labels = label_nodes(node_mapping, known_biomarkers)
    y = labels.numpy()
    
    print(f"\nLoaded graph with {X.shape[0]} nodes, {X.shape[1]} features")
    print(f"Biomarkers: {(y==1).sum()}, Non-biomarkers: {(y==0).sum()}")
    
    # Run baseline models
    baseline_results = run_baseline_models(X, y, n_folds=10)
    
    # Load RGCN results
    rgcn_results = load_rgcn_results()
    
    # Generate comparison table
    print("\nModel Comparison Results")
    print("-" * 30)
    
    comparison_df = generate_comparison_table(baseline_results.copy(), rgcn_results)
    
    # Print table
    print("\n")
    print(comparison_df.to_string(index=False))
    
    # Save results
    comparison_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    
    # Save predictions for ROC comparison figure
    for model_name, res in baseline_results.items():
        model_key = model_name.lower().replace(' ', '_')
        np.save(OUTPUT_DIR / f"{model_key}_scores.npy", res['all_probs'])
        np.save(OUTPUT_DIR / f"{model_key}_labels.npy", y)
    print("\n  Saved prediction scores for ROC comparison")
    
    # Save detailed results
    detailed_results = []
    for model_name, res in baseline_results.items():
        for metric, value in res['mean'].items():
            detailed_results.append({
                'model': model_name,
                'metric': metric,
                'mean': value,
                'std': res['std'][metric]
            })
    
    if rgcn_results:
        for metric, value in rgcn_results['mean'].items():
            detailed_results.append({
                'model': 'RGCN',
                'metric': metric,
                'mean': value,
                'std': rgcn_results['std'][metric]
            })
    
    pd.DataFrame(detailed_results).to_csv(OUTPUT_DIR / "detailed_metrics.csv", index=False)
    
    print(f"\n\nResults saved to: {OUTPUT_DIR}")
    print("  - model_comparison.csv")
    print("  - detailed_metrics.csv")
    
    # Print summary
    print("\nSummary")
    print("-" * 15)
    
    # Find best model by AUC
    all_results = {**baseline_results}
    if rgcn_results:
        all_results['RGCN'] = rgcn_results
    
    best_model = max(all_results.items(), key=lambda x: x[1]['mean']['auc'])
    print(f"\nBest model by AUC-ROC: {best_model[0]} ({best_model[1]['mean']['auc']:.4f})")
    
    if rgcn_results:
        rgcn_auc = rgcn_results['mean']['auc']
        for model_name, res in baseline_results.items():
            diff = rgcn_auc - res['mean']['auc']
            direction = "better" if diff > 0 else "worse"
            print(f"RGCN vs {model_name}: {abs(diff):.4f} {direction}")


if __name__ == "__main__":
    main()
