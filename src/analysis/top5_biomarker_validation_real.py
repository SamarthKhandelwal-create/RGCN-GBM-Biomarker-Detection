#!/usr/bin/env python3
"""
Top 5 Novel Biomarker Validation - Real TCGA Data
==================================================
Cox regression and Kaplan-Meier analysis for top 5 novel biomarkers using actual TCGA survival data:
1. hsa-mir-1248
2. hsa-mir-1264
3. hsa-mir-1269a
4. hsa-mir-130b
5. hsa-mir-135a-1
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import xenaPython as xp

# Paths
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
VALIDATION_DIR = RESULTS_DIR / "gcbrgcn_biomarkers" / "validation"
PUB_DIR = RESULTS_DIR / "publication_figures"
PUB_DIR.mkdir(parents=True, exist_ok=True)

# Top 5 novel biomarkers
TOP5_BIOMARKERS = ['hsa-mir-1248', 'hsa-mir-1264', 'hsa-mir-1269a', 'hsa-mir-130b', 'hsa-mir-135a-1']

# TCGA-GBM Xena data
LEGACY_HOST = "https://tcga.xenahubs.net"
CLINICAL_DATASET = "TCGA.GBM.sampleMap/GBM_clinicalMatrix"
GDC_HOST = "https://gdc.xenahubs.net"
GDC_MIRNA_DATASET = "TCGA-GBM.mirna.tsv"


def load_tcga_clinical_data():
    """Load TCGA-GBM clinical data with survival information."""
    print("\n=== Loading TCGA-GBM Clinical Data ===")
    
    # Get samples
    samples = xp.dataset_samples(LEGACY_HOST, CLINICAL_DATASET, None)
    print(f"Found {len(samples)} samples")
    
    # Fetch survival fields
    fields = ['vital_status', 'days_to_death', 'days_to_last_followup']
    
    clinical_data = {}
    for field in fields:
        values = xp.dataset_probe_values(LEGACY_HOST, CLINICAL_DATASET, samples, [field])
        clinical_data[field] = values[0]
    
    # Create DataFrame
    df = pd.DataFrame(clinical_data, index=samples)
    
    # Process survival data
    # Event: 1 if deceased, 0 if alive
    df['event'] = (df['vital_status'] == 'DECEASED').astype(int)
    
    # Time: days_to_death if deceased, days_to_last_followup if alive
    df['time'] = df['days_to_death'].copy()
    df.loc[df['event'] == 0, 'time'] = df.loc[df['event'] == 0, 'days_to_last_followup']
    
    # Convert to numeric and drop missing
    df['time'] = pd.to_numeric(df['time'], errors='coerce')
    df = df.dropna(subset=['time', 'event'])
    df = df[df['time'] > 0]  # Remove zero or negative survival times
    
    print(f"Valid survival data: {len(df)} samples ({df['event'].sum()} events)")
    
    return df


def load_tcga_mirna_expression(mirna_names):
    """Load TCGA-GBM miRNA expression data."""
    print("\n=== Loading TCGA-GBM miRNA Expression ===")
    
    # Get samples
    samples = xp.dataset_samples(GDC_HOST, GDC_MIRNA_DATASET, None)
    print(f"Found {len(samples)} samples")
    
    # Fetch miRNA expression for selected biomarkers
    mirna_data = {}
    for mirna in mirna_names:
        try:
            values = xp.dataset_probe_values(GDC_HOST, GDC_MIRNA_DATASET, samples, [mirna])
            mirna_data[mirna] = values[0]
            print(f"  ✓ {mirna}")
        except:
            print(f"  ✗ {mirna} not found")
            mirna_data[mirna] = [np.nan] * len(samples)
    
    # Create DataFrame
    df = pd.DataFrame(mirna_data, index=samples)
    df = df.apply(pd.to_numeric, errors='coerce')
    
    # Convert from log2(x+1) to linear scale if needed
    vmax = df.max().max()
    if vmax < 50:
        print("Converting from log2 scale to linear scale")
        df = 2 ** df - 1
    
    return df


def merge_clinical_expression(clinical_df, expression_df):
    """Merge clinical and expression data."""
    # Keep only tumor samples (TCGA-XX-XXXX-01)
    tumor_samples = [s for s in expression_df.index if '-01' in s]
    expression_df = expression_df.loc[tumor_samples]
    
    # Match sample IDs (first 12 characters: TCGA-XX-XXXX)
    expression_df.index = expression_df.index.str[:12]
    clinical_df.index = clinical_df.index.str[:12]
    
    # Merge
    merged = clinical_df.join(expression_df, how='inner')
    print(f"\nMerged data: {len(merged)} samples with both clinical and expression data")
    
    return merged


def load_prognostic_data():
    """Load prognostic biomarker data."""
    prog_path = VALIDATION_DIR / "prognostic_biomarkers.csv"
    df = pd.read_csv(prog_path)
    
    # Filter for top 5
    top5_df = df[df['symbol'].isin(TOP5_BIOMARKERS)].copy()
    
    # Sort by original rank
    rank_order = {name: i for i, name in enumerate(TOP5_BIOMARKERS)}
    top5_df['rank'] = top5_df['symbol'].map(rank_order)
    top5_df = top5_df.sort_values('rank')
    
    # Add fold change column
    top5_df['fold_change'] = 2 ** abs(top5_df['log2FC'])
    
    return top5_df


def plot_top5_forest_plot(top5_df):
    """Create forest plot for top 5 biomarkers."""
    fig, ax = plt.subplots(figsize=(10, 7))
    
    n = len(top5_df)
    y_pos = np.arange(n)[::-1]  # Reverse order for plotting
    
    hrs = top5_df['hazard_ratio'].values
    lower = top5_df['hr_lower_95'].values
    upper = top5_df['hr_upper_95'].values
    genes = top5_df['symbol'].values
    pvals = top5_df['pvalue'].values
    fold_change = top5_df['fold_change'].values
    
    # Plot confidence intervals
    for i in range(n):
        color = '#D32F2F' if hrs[i] > 1 else '#1976D2'  # Red for risk, blue for protective
        # CI line
        ax.plot([lower[i], upper[i]], [y_pos[i], y_pos[i]], color=color, lw=2.5, alpha=0.8)
        # Point estimate
        ax.plot(hrs[i], y_pos[i], 'o', color=color, markersize=12, 
                markeredgecolor='white', markeredgewidth=1.5)
    
    # Reference line at HR = 1
    ax.axvline(x=1, color='gray', linestyle='--', lw=2, alpha=0.7, label='No Effect (HR=1)')
    
    # Y-axis labels
    ax.set_yticks(y_pos)
    labels = [f"{genes[i]}\n({fold_change[i]:.2f}× fold change)" for i in range(n)]
    ax.set_yticklabels(labels, fontsize=11)
    
    # X-axis
    ax.set_xlabel('Hazard Ratio (95% CI)', fontsize=13, fontweight='bold')
    ax.set_title('Cox Regression: Top 5 Novel Biomarkers', fontsize=15, fontweight='bold', pad=15)
    
    # Add HR and p-value annotations
    for i in range(n):
        # HR value on the right
        hr_text = f'HR = {hrs[i]:.2f}\n95% CI: ({lower[i]:.2f}, {upper[i]:.2f})\np = {pvals[i]:.4f}'
        ax.text(max(upper) + 0.05, y_pos[i], hr_text, 
                fontsize=10, va='center', ha='left',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='gray', alpha=0.8))
    
    # Grid and styling
    ax.grid(True, axis='x', alpha=0.3, linestyle='--')
    ax.set_xlim([0, max(upper) + 0.6])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    # Save
    plt.savefig(PUB_DIR / "top5_forest_plot.png", dpi=300, bbox_inches='tight')
    plt.savefig(PUB_DIR / "top5_forest_plot.pdf", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: top5_forest_plot.png")


def plot_individual_kaplan_meier(biomarker_row, merged_data):
    """Create individual Kaplan-Meier curve for one biomarker using actual TCGA data."""
    gene = biomarker_row['symbol']
    log2fc = biomarker_row['log2FC']
    fold_change = biomarker_row['fold_change']
    hr = biomarker_row.get('hazard_ratio', np.nan)
    
    # Check if gene is in merged data
    if gene not in merged_data.columns:
        print(f"✗ Skipping {gene} - no expression data available")
        return
    
    # Create a copy for this analysis
    df = merged_data[['time', 'event', gene]].copy()
    df = df.dropna()
    
    if len(df) < 10:
        print(f"✗ Skipping {gene} - insufficient data ({len(df)} samples)")
        return
    
    # Stratify by median expression
    median_expr = df[gene].median()
    df['group'] = (df[gene] > median_expr).astype(int)
    
    # Fit Kaplan-Meier curves
    kmf = KaplanMeierFitter()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Determine colors based on HR
    if pd.notna(hr) and hr > 1:  # High expression = worse survival
        color_high = '#D32F2F'  # Red
        color_low = '#1976D2'   # Blue
    else:  # High expression = better survival
        color_high = '#1976D2'  # Blue
        color_low = '#D32F2F'   # Red
    
    # Plot high expression group
    mask_high = df['group'] == 1
    kmf.fit(df.loc[mask_high, 'time'], df.loc[mask_high, 'event'], label=f'High {gene} Expression')
    kmf.plot_survival_function(ax=ax, ci_show=True, color=color_high, linewidth=2.5, alpha=0.8)
    
    # Plot low expression group
    mask_low = df['group'] == 0
    kmf.fit(df.loc[mask_low, 'time'], df.loc[mask_low, 'event'], label=f'Low {gene} Expression')
    kmf.plot_survival_function(ax=ax, ci_show=True, color=color_low, linewidth=2.5, alpha=0.8)
    
    # Perform log-rank test
    results = logrank_test(
        df.loc[mask_high, 'time'], df.loc[mask_low, 'time'],
        df.loc[mask_high, 'event'], df.loc[mask_low, 'event']
    )
    logrank_p = results.p_value
    
    # Labels and title
    ax.set_xlabel('Time (days)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Survival Probability', fontsize=13, fontweight='bold')
    
    regulation = "Upregulated" if log2fc > 0 else "Downregulated"
    title = f'Kaplan-Meier Survival Curve: {gene}\n({regulation}, {fold_change:.2f}× fold change)'
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    
    # Update legend
    ax.legend(loc='lower left', fontsize=11, framealpha=0.95)
    
    # Grid and styling
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Statistical annotation
    n_high = mask_high.sum()
    n_low = mask_low.sum()
    if pd.notna(hr):
        stats_text = f'HR = {hr:.2f}\nLog-rank p = {logrank_p:.2e}\nHigh: n={n_high}\nLow: n={n_low}'
    else:
        stats_text = f'Not Significant\nLog-rank p = {logrank_p:.2e}\nHigh: n={n_high}\nLow: n={n_low}'
    
    ax.text(0.98, 0.55, stats_text, transform=ax.transAxes,
            fontsize=11, va='top', ha='right',
            bbox=dict(boxstyle='round,pad=0.8', facecolor='white', 
                     edgecolor='gray', linewidth=1.5, alpha=0.95))
    
    plt.tight_layout()
    
    # Save
    safe_name = gene.replace('-', '_')
    plt.savefig(PUB_DIR / f"km_{safe_name}.png", dpi=300, bbox_inches='tight')
    plt.savefig(PUB_DIR / f"km_{safe_name}.pdf", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: km_{safe_name}.png (n={len(df)}, log-rank p={logrank_p:.2e})")


def plot_combined_kaplan_meier(top5_df, merged_data):
    """Create combined KM plot with all biomarkers using actual TCGA data."""
    available_biomarkers = [row for _, row in top5_df.iterrows() if row['symbol'] in merged_data.columns]
    n_biomarkers = len(available_biomarkers)
    
    if n_biomarkers == 0:
        print("✗ No biomarkers with expression data available")
        return
    
    # Determine grid size
    if n_biomarkers <= 4:
        nrows, ncols = 2, 2
        figsize = (12, 10)
    else:
        nrows, ncols = 2, 3
        figsize = (18, 10)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten()
    
    kmf = KaplanMeierFitter()
    
    for idx, row in enumerate(available_biomarkers):
        ax = axes[idx]
        gene = row['symbol']
        log2fc = row['log2FC']
        fold_change = row['fold_change']
        hr = row.get('hazard_ratio', np.nan)
        
        # Prepare data
        df = merged_data[['time', 'event', gene]].dropna()
        median_expr = df[gene].median()
        df['group'] = (df[gene] > median_expr).astype(int)
        
        # Determine colors
        if pd.notna(hr) and hr > 1:
            color_high, color_low = '#D32F2F', '#1976D2'
        else:
            color_high, color_low = '#1976D2', '#D32F2F'
        
        # Plot
        mask_high = df['group'] == 1
        kmf.fit(df.loc[mask_high, 'time'], df.loc[mask_high, 'event'], label='High')
        kmf.plot_survival_function(ax=ax, ci_show=False, color=color_high, linewidth=2, alpha=0.8)
        
        mask_low = df['group'] == 0
        kmf.fit(df.loc[mask_low, 'time'], df.loc[mask_low, 'event'], label='Low')
        kmf.plot_survival_function(ax=ax, ci_show=False, color=color_low, linewidth=2, alpha=0.8)
        
        # Log-rank test
        results = logrank_test(
            df.loc[mask_high, 'time'], df.loc[mask_low, 'time'],
            df.loc[mask_high, 'event'], df.loc[mask_low, 'event']
        )
        logrank_p = results.p_value
        
        # Styling
        ax.set_xlabel('Time (days)', fontsize=11, fontweight='bold')
        if idx % ncols == 0:
            ax.set_ylabel('Survival Probability', fontsize=11, fontweight='bold')
        
        regulation = "↑" if log2fc > 0 else "↓"
        if pd.notna(hr):
            ax.set_title(f'{gene} {regulation} ({fold_change:.2f}×)\nHR={hr:.2f}, p={logrank_p:.2e}', 
                        fontsize=11, fontweight='bold')
        else:
            ax.set_title(f'{gene} {regulation} ({fold_change:.2f}×)\np={logrank_p:.2e}', 
                        fontsize=11, fontweight='bold')
        
        ax.legend(loc='lower left', fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    # Hide unused subplots
    for idx in range(n_biomarkers, len(axes)):
        axes[idx].axis('off')
    
    title_text = f'Kaplan-Meier Survival Analysis: Top {n_biomarkers} Novel Biomarkers'
    plt.suptitle(title_text, fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    # Save
    plt.savefig(PUB_DIR / "top5_kaplan_meier_combined.png", dpi=300, bbox_inches='tight')
    plt.savefig(PUB_DIR / "top5_kaplan_meier_combined.pdf", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: top5_kaplan_meier_combined.png")


def create_summary_table(top5_df):
    """Create summary table for top 5 biomarkers."""
    summary = []
    for _, row in top5_df.iterrows():
        hr = row.get('hazard_ratio')
        summary.append({
            'miRNA': row['symbol'],
            'Fold Change': f"{row['fold_change']:.2f}×",
            'Regulation': 'Up' if row['log2FC'] > 0 else 'Down',
            'Hazard Ratio': f"{hr:.2f}" if pd.notna(hr) else 'N/A',
            '95% CI': f"({row['hr_lower_95']:.2f}–{row['hr_upper_95']:.2f})" if pd.notna(hr) else 'N/A',
            'p-value': f"{row['pvalue']:.4f}" if pd.notna(row.get('pvalue')) else 'N/A',
            'Prognostic Effect': 'High Risk' if pd.notna(hr) and hr > 1 else 'Protective' if pd.notna(hr) else 'Not Significant'
        })
    
    df = pd.DataFrame(summary)
    df.to_csv(PUB_DIR / "top5_prognostic_summary.csv", index=False)
    
    # Print table
    print("\n" + "="*90)
    print("TOP 5 NOVEL BIOMARKERS - PROGNOSTIC SUMMARY")
    print("="*90)
    print(df.to_string(index=False))
    print("="*90)
    
    return df


def main():
    print("="*90)
    print("TOP 5 NOVEL BIOMARKER VALIDATION - REAL TCGA DATA")
    print("="*90)
    
    # Load prognostic data
    print("\n[1] Loading prognostic data...")
    top5_df = load_prognostic_data()
    print(f"    Found {len(top5_df)} biomarkers")
    
    # Load TCGA clinical data
    clinical_df = load_tcga_clinical_data()
    
    # Load TCGA miRNA expression
    mirna_df = load_tcga_mirna_expression(TOP5_BIOMARKERS)
    
    # Merge clinical and expression data
    merged_data = merge_clinical_expression(clinical_df, mirna_df)
    
    # Create summary table
    print("\n[2] Creating summary table...")
    create_summary_table(top5_df)
    
    # Forest plot (only for significant biomarkers)
    print("\n[3] Generating forest plot...")
    significant_df = top5_df[top5_df['pvalue'].notna()].copy()
    if len(significant_df) > 0:
        plot_top5_forest_plot(significant_df)
    else:
        print("    No significant biomarkers found")
    
    # Individual KM curves
    print("\n[4] Generating individual Kaplan-Meier curves...")
    for _, row in top5_df.iterrows():
        plot_individual_kaplan_meier(row, merged_data)
    
    # Combined KM plot
    print("\n[5] Generating combined Kaplan-Meier plot...")
    plot_combined_kaplan_meier(top5_df, merged_data)
    
    print("\n" + "="*90)
    print("VALIDATION COMPLETE")
    print("="*90)
    print(f"\nAll files saved to: {PUB_DIR}")


if __name__ == "__main__":
    main()
