#!/usr/bin/env python3
"""
Generate ROC Comparison Figure
==============================
Creates a publication-quality ROC curve plot comparing all 4 models:
- RGCN (graph-based)
- Logistic Regression
- MLP
- Random Forest

Outputs: results/gcbrgcn_biomarkers/figures/roc_comparison.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from pathlib import Path
import json

# Paths
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "gcbrgcn_biomarkers"
BASELINE_DIR = RESULTS_DIR / "baseline_comparison"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_rgcn_predictions():
    """Load RGCN predictions from cross-validation."""
    scores_file = RESULTS_DIR / "all_fold_scores.npy"
    labels_file = RESULTS_DIR / "all_fold_labels.npy"
    
    if scores_file.exists() and labels_file.exists():
        scores = np.load(scores_file)
        labels = np.load(labels_file)
        return labels, scores
    return None, None


def load_baseline_predictions():
    """Load baseline model predictions."""
    predictions = {}
    
    for model_name in ["logistic_regression", "mlp", "random_forest"]:
        scores_file = BASELINE_DIR / f"{model_name}_scores.npy"
        labels_file = BASELINE_DIR / f"{model_name}_labels.npy"
        
        if scores_file.exists() and labels_file.exists():
            scores = np.load(scores_file)
            labels = np.load(labels_file)
            predictions[model_name] = (labels, scores)
    
    return predictions


def plot_roc_comparison():
    """Generate comparative ROC curve figure."""
    
    # Set up publication-quality figure
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(8, 8), dpi=300)
    
    # Color palette for models
    colors = {
        'RGCN': '#2E86AB',           # Blue
        'Logistic Regression': '#A23B72',  # Purple
        'MLP': '#F18F01',             # Orange
        'Random Forest': '#C73E1D'    # Red
    }
    
    # Line styles
    linestyles = {
        'RGCN': '-',
        'Logistic Regression': '--',
        'MLP': '-.',
        'Random Forest': ':'
    }
    
    # Load RGCN predictions
    rgcn_labels, rgcn_scores = load_rgcn_predictions()
    
    # Load baseline predictions
    baseline_preds = load_baseline_predictions()
    
    # Store results for legend ordering
    results = []
    
    # Plot RGCN ROC
    if rgcn_labels is not None:
        fpr, tpr, _ = roc_curve(rgcn_labels, rgcn_scores)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, 
                color=colors['RGCN'], 
                linestyle=linestyles['RGCN'],
                linewidth=2.5, 
                label=f'RGCN (AUC = {roc_auc:.3f})')
        results.append(('RGCN', roc_auc))
        print(f"RGCN: AUC = {roc_auc:.3f}")
    
    # Plot baseline models
    model_display_names = {
        'logistic_regression': 'Logistic Regression',
        'mlp': 'MLP',
        'random_forest': 'Random Forest'
    }
    
    for model_key, display_name in model_display_names.items():
        if model_key in baseline_preds:
            labels, scores = baseline_preds[model_key]
            fpr, tpr, _ = roc_curve(labels, scores)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, 
                    color=colors[display_name], 
                    linestyle=linestyles[display_name],
                    linewidth=2, 
                    label=f'{display_name} (AUC = {roc_auc:.3f})')
            results.append((display_name, roc_auc))
            print(f"{display_name}: AUC = {roc_auc:.3f}")
    
    # Plot diagonal reference line
    ax.plot([0, 1], [0, 1], 
            color='gray', 
            linestyle='--', 
            linewidth=1.5, 
            label='Random Chance (AUC = 0.500)',
            alpha=0.7)
    
    # Formatting
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('False Positive Rate', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=14, fontweight='bold')
    ax.set_title('ROC Curve Comparison: GBM Biomarker Classification', 
                 fontsize=16, fontweight='bold', pad=15)
    
    # Legend - sorted by AUC descending
    ax.legend(loc='lower right', fontsize=11, framealpha=0.95)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Tight layout
    plt.tight_layout()
    
    # Save figure
    output_path = FIGURES_DIR / "roc_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print(f"\nSaved ROC comparison figure to: {output_path}")
    
    # Also save as PDF for publication
    pdf_path = FIGURES_DIR / "roc_comparison.pdf"
    plt.savefig(pdf_path, dpi=300, bbox_inches='tight', format='pdf')
    print(f"Saved PDF version to: {pdf_path}")
    
    plt.close()
    
    return output_path


def main():
    """Main execution."""
    print("Generating ROC Comparison Figure")
    print("-" * 35)
    
    # Check if we have the necessary data
    if not RESULTS_DIR.exists():
        print(f"Error: Results directory not found: {RESULTS_DIR}")
        print("Please run gcbrgcn_biomarker_discovery.py first.")
        return
    
    # Generate the figure
    output_path = plot_roc_comparison()
    
    print("\nROC Comparison Complete!")


if __name__ == "__main__":
    main()
