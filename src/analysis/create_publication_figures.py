"""
Create Publication-Quality Kaplan-Meier Figures
Using validated external data from CGGA microRNA_198

This script creates:
1. Multi-panel KM plot for top validated miRNAs
2. Forest plot of hazard ratios
3. Summary table suitable for publication
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path

# Add project root
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

RESULTS_DIR = project_root / "results" / "external_validation"
DATA_DIR = project_root / "data" / "external"
FIGURES_DIR = RESULTS_DIR / "figures"

def load_data():
    """Load CGGA clinical and expression data."""
    clinical = pd.read_csv(DATA_DIR / "CGGA_microRNA_198_clinical.txt", sep='\t')
    expr = pd.read_csv(DATA_DIR / "CGGA_microRNA_198_expression.txt", sep='\t', index_col=0)
    return expr, clinical

def load_results():
    """Load validation results."""
    return pd.read_csv(RESULTS_DIR / "external_validation_results.csv")

def create_multipanel_km(expr_df, clinical_df, top_mirnas, output_name="top_validated_km"):
    """
    Create publication-quality multi-panel KM plot.
    """
    n_plots = len(top_mirnas)
    n_cols = min(3, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4.5*n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    clinical_indexed = clinical_df.set_index('CGGA_ID')
    time_col = 'OS'
    event_col = 'Censor (alive=0; dead=1)'
    
    colors = {'Low': '#2196F3', 'High': '#F44336'}
    
    for idx, (our_mirna, data_mirna, _) in enumerate(top_mirnas):
        ax_row = idx // n_cols
        ax_col = idx % n_cols
        ax = axes[ax_row, ax_col]
        
        if data_mirna not in expr_df.index:
            ax.set_title(f"{our_mirna} - Not Found", fontsize=11)
            continue
            
        expr_values = expr_df.loc[data_mirna]
        common_samples = list(set(expr_values.index) & set(clinical_indexed.index))
        
        analysis_df = pd.DataFrame({
            'expression': expr_values[common_samples],
            'survival_time': clinical_indexed.loc[common_samples, time_col],
            'event': clinical_indexed.loc[common_samples, event_col]
        }).dropna()
        
        analysis_df['event'] = analysis_df['event'].astype(int)
        
        median_expr = analysis_df['expression'].median()
        analysis_df['group'] = (analysis_df['expression'] >= median_expr).astype(int)
        
        low_group = analysis_df[analysis_df['group'] == 0]
        high_group = analysis_df[analysis_df['group'] == 1]
        
        kmf = KaplanMeierFitter()
        
        kmf.fit(low_group['survival_time'], low_group['event'], label=f'Low (n={len(low_group)})')
        kmf.plot_survival_function(ax=ax, ci_show=True, color=colors['Low'], linewidth=2)
        
        kmf.fit(high_group['survival_time'], high_group['event'], label=f'High (n={len(high_group)})')
        kmf.plot_survival_function(ax=ax, ci_show=True, color=colors['High'], linewidth=2)
        
        lr_result = logrank_test(
            low_group['survival_time'], high_group['survival_time'],
            event_observed_A=low_group['event'], event_observed_B=high_group['event']
        )
        
        expr_mean = analysis_df['expression'].mean()
        expr_std = analysis_df['expression'].std()
        analysis_df['expr_z'] = (analysis_df['expression'] - expr_mean) / expr_std
        
        cox_df = analysis_df[['survival_time', 'event', 'expr_z']].copy()
        cox_df.columns = ['T', 'E', 'expression']
        
        cph = CoxPHFitter(penalizer=0.01)
        cph.fit(cox_df, duration_col='T', event_col='E')
        hr = np.exp(cph.params_['expression'])
        ci_lower = np.exp(cph.summary.loc['expression', 'coef lower 95%'])
        ci_upper = np.exp(cph.summary.loc['expression', 'coef upper 95%'])
        
        clean_name = our_mirna.replace('hsa-', '').upper().replace('MIR-', 'miR-')
        ax.set_title(f'{clean_name}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Time (days)', fontsize=10)
        ax.set_ylabel('Survival Probability', fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.set_xlim(left=0)
        
        p_str = f'{lr_result.p_value:.1e}' if lr_result.p_value < 0.001 else f'{lr_result.p_value:.3f}'
        stats_text = f'Log-rank p = {p_str}\nHR = {hr:.2f} ({ci_lower:.2f}-{ci_upper:.2f})'
        
        ax.text(0.98, 0.02, stats_text, transform=ax.transAxes, 
                fontsize=9, verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='gray'))
        
        ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
        ax.grid(True, alpha=0.3)
    
    for idx in range(n_plots, n_rows * n_cols):
        ax_row = idx // n_cols
        ax_col = idx % n_cols
        axes[ax_row, ax_col].axis('off')
    
    plt.suptitle('External Validation: CGGA microRNA_198 Cohort (n=188)', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    for ext in ['png', 'pdf']:
        outpath = FIGURES_DIR / f"{output_name}.{ext}"
        plt.savefig(outpath, dpi=300, bbox_inches='tight')
        print(f"Saved: {outpath}")
    
    plt.close()


def create_forest_plot(results_df, output_name="forest_plot_hazard_ratios"):
    """Create forest plot of hazard ratios."""
    df = results_df.dropna(subset=['cox_hr', 'hr_ci_lower', 'hr_ci_upper']).copy()
    df = df.sort_values('cox_hr', ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, len(df) * 0.5 + 2))
    
    y_positions = range(len(df))
    
    for i, (_, row) in enumerate(df.iterrows()):
        hr = row['cox_hr']
        ci_low = row['hr_ci_lower']
        ci_high = row['hr_ci_upper']
        p_val = row['logrank_p']
        
        if p_val < 0.01:
            color = '#2E7D32'
            marker = 's'
        elif p_val < 0.05:
            color = '#1976D2'
            marker = 'o'
        else:
            color = '#757575'
            marker = 'o'
        
        ax.errorbar(hr, i, xerr=[[hr - ci_low], [ci_high - hr]], 
                   fmt=marker, color=color, capsize=4, capthick=1.5, 
                   markersize=8, linewidth=1.5)
    
    ax.axvline(x=1, color='black', linestyle='--', linewidth=1, alpha=0.7)
    
    ax.set_yticks(list(y_positions))
    ax.set_yticklabels([row['miRNA'].replace('hsa-', '').upper().replace('MIR-', 'miR-') 
                       for _, row in df.iterrows()])
    
    ax.set_xlabel('Hazard Ratio (95% CI) [per 1 SD increase]', fontsize=11)
    ax.set_title('Forest Plot: miRNA Hazard Ratios\nCGGA microRNA_198 Cohort', 
                fontsize=12, fontweight='bold')
    
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='s', color='#2E7D32', linestyle='None', markersize=8, label='p < 0.01'),
        Line2D([0], [0], marker='o', color='#1976D2', linestyle='None', markersize=8, label='p < 0.05'),
        Line2D([0], [0], marker='o', color='#757575', linestyle='None', markersize=8, label='p >= 0.05')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)
    
    ax.set_xlim(0.3, 2.5)
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    for ext in ['png', 'pdf']:
        outpath = FIGURES_DIR / f"{output_name}.{ext}"
        plt.savefig(outpath, dpi=300, bbox_inches='tight')
        print(f"Saved: {outpath}")
    
    plt.close()


def create_summary_table(results_df, output_name="validation_summary_table"):
    """Create publication-ready summary table."""
    df = results_df.copy()
    
    summary = pd.DataFrame({
        'miRNA': df['miRNA'].str.replace('hsa-', '').str.upper().str.replace('MIR-', 'miR-'),
        'n': df['n_samples'],
        'Median OS (Low)': df['median_survival_low'].round(0).astype(int).astype(str) + ' d',
        'Median OS (High)': df['median_survival_high'].round(0).astype(int).astype(str) + ' d',
        'HR (95% CI)': df.apply(lambda r: f"{r['cox_hr']:.2f} ({r['hr_ci_lower']:.2f}-{r['hr_ci_upper']:.2f})", axis=1),
        'Log-rank p': df['logrank_p'].apply(lambda x: f'{x:.2e}' if x < 0.001 else f'{x:.3f}'),
        'Cox p': df['cox_p'].apply(lambda x: f'{x:.2e}' if x < 0.001 else f'{x:.3f}'),
        'Significant': df['logrank_p'].apply(lambda x: 'Yes' if x < 0.05 else 'No')
    })
    
    summary = summary.sort_values('Log-rank p')
    
    outpath = RESULTS_DIR / f"{output_name}.csv"
    summary.to_csv(outpath, index=False)
    print(f"Saved: {outpath}")
    
    md_path = RESULTS_DIR / f"{output_name}.md"
    with open(md_path, 'w') as f:
        f.write("# External Validation Summary\n\n")
        f.write("## Dataset: CGGA microRNA_198 (n=188 glioma patients)\n\n")
        f.write("### Validated miRNA Biomarkers\n\n")
        f.write("| miRNA | n | Median OS (Low) | Median OS (High) | HR (95% CI) | Log-rank p | Significant |\n")
        f.write("|-------|---|-----------------|------------------|-------------|------------|-------------|\n")
        for _, row in summary.iterrows():
            f.write(f"| {row['miRNA']} | {row['n']} | {row['Median OS (Low)']} | {row['Median OS (High)']} | {row['HR (95% CI)']} | {row['Log-rank p']} | {row['Significant']} |\n")
        
        sig_count = (df['logrank_p'] < 0.05).sum()
        f.write(f"\n### Key Findings\n\n")
        f.write(f"- **{sig_count} of {len(df)} miRNAs** showed significant prognostic value (p < 0.05)\n")
        f.write(f"- All analyses used **real per-patient miRNA expression measurements**\n")
        f.write(f"- Stratification by **median expression** (standard approach)\n")
        f.write(f"- Hazard ratios represent risk **per 1 standard deviation increase** in expression\n")
    
    print(f"Saved: {md_path}")
    
    return summary


def main():
    print("\nCreating Publication-Quality Figures")
    print("-" * 40)
    
    expr_df, clinical_df = load_data()
    results_df = load_results()
    
    print(f"\nLoaded {len(results_df)} validation results")
    
    significant = results_df[results_df['logrank_p'] < 0.05].sort_values('logrank_p')
    print(f"Significant miRNAs: {len(significant)}")
    
    if len(significant) > 0:
        top_mirnas = [
            (row['miRNA'], row['data_miRNA'], 'up' if row['cox_hr'] > 1 else 'down')
            for _, row in significant.head(6).iterrows()
        ]
        
        print(f"\nTop validated miRNAs:")
        for m, dm, direction in top_mirnas:
            p_val = significant[significant['miRNA'] == m]['logrank_p'].values[0]
            hr = significant[significant['miRNA'] == m]['cox_hr'].values[0]
            print(f"  {m} -> {dm}: HR={hr:.2f}, p={p_val:.2e}")
        
        print("\nCreating multi-panel KM plot...")
        create_multipanel_km(expr_df, clinical_df, top_mirnas, "top_validated_km_multipanel")
    
    print("\nCreating forest plot...")
    create_forest_plot(results_df)
    
    print("\nCreating summary table...")
    create_summary_table(results_df)
    
    print("\nPublication Figures Complete")
    print("-" * 30)
    print(f"\nOutput directory: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
