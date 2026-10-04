# scripts

Convenience scripts for visualization, figure generation, and quick checks.
None are required to run the core pipeline in `src/`.

Run them from the repository root so that `from src.…` imports resolve:

```bash
python scripts/verify_graph.py
```

## Graph and model inspection

- `verify_graph.py` — basic graph integrity checks (node/edge counts, types).
- `action_graph_explorer.py` — interactive exploration of the ceRNA graph.
- `action_benchmark_leaderboard.py` — tabulate model comparison results.
- `action_live_training.py` — training run with live progress output.
- `plot_filtered_aucroc.py` — ROC curves filtered to selected models.

## ceRNA network figures

- `plot_cerna_network.py` — static ceRNA network rendering.
- `animate_cerna_network.py` — animated network traversal.

## Survival analysis

- `plot_overall_survival_tcga.py` — overall survival curve for the TCGA cohort.

## Cohort and enrichment figures

- `create_cohort_demographics_visuals.py` — cohort demographic summaries.
- `generate_enrichment_figures.py` — KEGG/GO enrichment bar charts.

## CNV

- `rerun_common_cnv_rf_wrapper.py` — re-run the CNV RandomForest arm standalone.

`rerun_common_cnv_rf_wrapper.py`, `recreate_three_figures_24pt.py` and
`plot_filtered_aucroc.py` read graph-model scores from `results/cv_results_<model>`.
Generate them first:

```bash
for m in rgcn gat gcn; do
  python src/training/train_cross_validation.py --model $m --outdir results/cv_results_$m
done
```

In the wrapper figures every curve, including the classical baselines, is a 50/50
blend with the CNV RandomForest, and the legend says so (`<model> + CNV-RF`).

## Figure regeneration helpers

These regenerate specific project figures and encode presentation choices
(fonts, sizes) rather than analysis logic:

- `recreate_three_figures_24pt.py`
