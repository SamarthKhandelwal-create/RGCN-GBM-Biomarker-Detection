#!/usr/bin/env python3
"""
Generate publication-quality GO and KEGG enrichment bar plots.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Settings
RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Publication style
plt.rcParams.update({
    # Match the manuscript body font (Frontiers class loads Times) so figure
    # text and running text are typographically consistent.
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Nimbus Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    # Keep text as text in vector output rather than converting to paths.
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'font.size': 12,
    'axes.titlesize': 15,
    'axes.labelsize': 13,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def load_enrichment_data(filepath, top_n=15):
    """Load and prepare enrichment data."""
    df = pd.read_csv(filepath, sep='\t')
    df = df.head(top_n).copy()
    
    # Clean term names (remove GO ID from term)
    df['Term_Clean'] = df['Term'].str.replace(r'\s*\(GO:\d+\)', '', regex=True)
    
    # Truncate long term names for better display
    df['Term_Clean'] = df['Term_Clean'].apply(
        lambda x: x[:64] + '...' if len(x) > 64 else x
    )
    
    # Calculate -log10(adjusted p-value)
    df['-log10(padj)'] = -np.log10(df['Adjusted P-value'].clip(lower=1e-50))
    
    # Parse overlap for gene count
    df['Gene_Count'] = df['Overlap'].str.split('/').str[0].astype(int)
    
    return df


def create_enrichment_barplot(df, title, output_path, color_palette='Blues_r'):
    """Create horizontal bar plot for enrichment results."""
    fig, ax = plt.subplots(figsize=(10, 7.5))
    
    # Sort by significance
    df_sorted = df.sort_values('-log10(padj)', ascending=True)
    
    # Create colormap based on gene count
    colors = plt.get_cmap(color_palette)(
        np.linspace(0.3, 0.9, len(df_sorted))
    )
    
    # Create bars
    bars = ax.barh(
        range(len(df_sorted)), 
        df_sorted['-log10(padj)'],
        color=colors,
        edgecolor='black',
        linewidth=0.5
    )
    
    # Add gene counts as text
    for i, (idx, row) in enumerate(df_sorted.iterrows()):
        ax.text(
            row['-log10(padj)'] + 0.5, i,
            f"n={row['Gene_Count']}",
            va='center', ha='left',
            fontsize=11, color='gray'
        )

    # Labels
    ax.set_yticks(range(len(df_sorted)))
    ax.set_yticklabels(df_sorted['Term_Clean'], fontsize=12)
    ax.set_xlabel(r'$-\log_{10}$(Adjusted $P$-value)', fontweight='bold')
    ax.set_title(title, fontweight='bold', fontsize=15)

    # Add significance threshold line
    sig_threshold = -np.log10(0.05)
    ax.axvline(x=sig_threshold, color='red', linestyle='--', linewidth=1, alpha=0.7)
    ax.text(sig_threshold + 0.3, len(df_sorted) - 1, 'p=0.05',
            color='red', fontsize=11, va='top')
    
    # Adjust x-axis
    max_val = df_sorted['-log10(padj)'].max()
    ax.set_xlim(0, max_val * 1.15)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(str(output_path).replace('.png', '.pdf'), format='pdf',
                bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def create_dot_plot(df, title, output_path):
    """Create dot plot showing enrichment score and gene ratio."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Parse gene ratio
    df['Gene_Ratio'] = df['Overlap'].apply(
        lambda x: int(x.split('/')[0]) / int(x.split('/')[1])
    )
    df['Gene_Count'] = df['Overlap'].str.split('/').str[0].astype(int)
    
    # Sort by significance
    df_sorted = df.sort_values('-log10(padj)', ascending=True)
    
    # Create scatter plot
    scatter = ax.scatter(
        df_sorted['Gene_Ratio'],
        range(len(df_sorted)),
        c=df_sorted['-log10(padj)'],
        s=df_sorted['Gene_Count'] * 3,
        cmap='RdYlBu_r',
        edgecolors='black',
        linewidth=0.5,
        alpha=0.8
    )
    
    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label(r'$-\log_{10}(p_{\mathrm{adj}})$', fontsize=10)
    
    # Labels
    ax.set_yticks(range(len(df_sorted)))
    ax.set_yticklabels(df_sorted['Term_Clean'], fontsize=9)
    ax.set_xlabel('Gene Ratio', fontweight='bold')
    ax.set_title(title, fontweight='bold', fontsize=12)
    
    # Legend for size
    sizes = [20, 50, 100]
    for size in sizes:
        ax.scatter([], [], c='gray', s=size * 3, label=f'{size} genes',
                   edgecolors='black', linewidth=0.5)
    ax.legend(title='Gene Count', loc='lower right', framealpha=0.9, fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(str(output_path).replace('.png', '.pdf'), format='pdf',
                bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def create_combined_figure(go_df, kegg_df, output_path):
    """Create combined figure with both GO and KEGG results."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    
    for ax, df, title, cmap in zip(
        axes, 
        [go_df, kegg_df],
        ['GO Biological Process', 'KEGG Pathway'],
        ['Blues_r', 'Reds_r']
    ):
        df_sorted = df.sort_values('-log10(padj)', ascending=True)
        
        colors = plt.get_cmap(cmap)(np.linspace(0.3, 0.9, len(df_sorted)))
        
        bars = ax.barh(
            range(len(df_sorted)), 
            df_sorted['-log10(padj)'],
            color=colors,
            edgecolor='black',
            linewidth=0.5
        )
        
        ax.set_yticks(range(len(df_sorted)))
        ax.set_yticklabels(df_sorted['Term_Clean'], fontsize=8)
        ax.set_xlabel(r'$-\log_{10}$(Adjusted $P$-value)', fontweight='bold')
        ax.set_title(title, fontweight='bold', fontsize=11)
        
        # Significance line
        sig_threshold = -np.log10(0.05)
        ax.axvline(x=sig_threshold, color='red', linestyle='--', linewidth=1, alpha=0.7)
        
        max_val = df_sorted['-log10(padj)'].max()
        ax.set_xlim(0, max_val * 1.1)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(str(output_path).replace('.png', '.pdf'), format='pdf',
                bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    print("Loading enrichment data...")
    
    # Load data
    go_df = load_enrichment_data(RESULTS_DIR / "enrichr_go_bp.tsv", top_n=15)
    kegg_df = load_enrichment_data(RESULTS_DIR / "enrichr_kegg.tsv", top_n=15)
    
    print(f"GO terms: {len(go_df)}, KEGG pathways: {len(kegg_df)}")
    
    # Generate individual bar plots
    create_enrichment_barplot(
        go_df, 
        "GO Biological Process Enrichment\n(DE Genes in GBM)",
        OUTPUT_DIR / "GO_BP_enrichment.png",
        color_palette='Blues_r'
    )
    
    create_enrichment_barplot(
        kegg_df,
        "KEGG Pathway Enrichment\n(DE Genes in GBM)", 
        OUTPUT_DIR / "KEGG_enrichment.png",
        color_palette='Reds_r'
    )
    
    # Generate dot plots
    create_dot_plot(
        go_df,
        "GO Biological Process Enrichment",
        OUTPUT_DIR / "GO_BP_dotplot.png"
    )
    
    create_dot_plot(
        kegg_df,
        "KEGG Pathway Enrichment",
        OUTPUT_DIR / "KEGG_dotplot.png"
    )
    
    # Generate combined figure
    create_combined_figure(
        go_df.head(12), 
        kegg_df.head(12),
        OUTPUT_DIR / "enrichment_combined.png"
    )
    
    # PDFs are written directly by each plotting function (see save_figure),
    # so the vector content is preserved. Rasterising the PNG into a PDF --
    # which this script previously did -- produced figures whose text could not
    # be selected, searched or scaled, and is not suitable for submission.
    
    print(f"\nAll figures saved to: {OUTPUT_DIR}")



if __name__ == "__main__":
    main()
