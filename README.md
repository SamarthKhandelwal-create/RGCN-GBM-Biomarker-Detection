# Glioblastoma-RGCN-v1

RGCN-based biomarker discovery for glioblastoma (GBM), integrating TCGA-derived
expression data through a heterogeneous ceRNA graph with gene-level copy number
variation (CNV) via three fusion architectures.

## Repository Description

This repository builds a GBM ceRNA graph, integrates CNV as a parallel data
stream, and trains graph and non-graph models to prioritize candidate
biomarkers as a node-level binary classification task. The pipeline supports
cross-validation, CNV fusion benchmarking, and survival-oriented downstream
analysis.

## Project Structure

```
data/                     # Reference inputs (HGNC set, biomarker labels); not committed
results/                  # Generated outputs, checkpoints, reports
scripts/                  # Utility scripts and plotting entry points
src/
  analysis/               # Biomarker ranking, external validation, reports
  graph/                  # ceRNA graph and CNV fusion graph construction
  preprocessing/          # Data acquisition and feature engineering
  training/               # Cross-validation, baselines, CNV fusion
  utils/                  # Shared ID normalization, metrics, ID mapping
run_pipeline.py           # End-to-end pipeline entry point
pyproject.toml            # Package metadata and dependencies
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e .                # core dependencies
pip install -e ".[preprocessing,baselines]"   # optional extras
```

Installing with `-e` puts `src` on the import path, so `from src.…` imports
resolve regardless of the working directory.

## Required Reference Data

Identifier mapping requires the HGNC complete set at `data/hgnc_complete_set.txt`
(override with the `HGNC_PATH` environment variable):

```bash
mkdir -p data
curl -o data/hgnc_complete_set.txt \
  https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt
```

Pipeline entry points that depend on symbol resolution fail with a clear error
if this file is missing, rather than silently producing near-empty output.

Node labels come from `data/known_gbm_biomarkers.json`, keyed by `ensembl_id`
(mRNA/lncRNA) and `id` (miRNA).

## Core Pipeline

```bash
# 1) Build node features (10-dim, z-scored)
python src/preprocessing/build_node_features.py

# 2) Build heterogeneous GBM ceRNA graph
python src/graph/build_graph.py

# 3) Run graph model cross-validation (node classification)
python src/training/train_cross_validation.py --graph-path results/hetero_graph_GBM.pt --outdir results/cv_results --folds 10 --epochs 100

# 4) Run baseline models
python src/training/train_baselines.py --graph-path results/hetero_graph_GBM.pt --outdir results/baseline_comparison

# 5) Discover biomarkers from CV outputs
python src/analysis/find_biomarkers.py --cv-dir results/cv_results
```

## CNV Fusion Pipeline

```bash
# 1) Fetch gene-level CNV (GISTIC2) from UCSC Xena and map to node IDs
python src/preprocessing/fetch_cnv_from_xena.py

# 2) Build the three CNV-integrated graph variants
python src/graph/build_cnv_fusion_graphs.py

# 3) Benchmark all fusion modes against a no-CNV baseline under one protocol
python src/training/train_cnv_fusion_models.py --folds 10 --epochs 80 --outdir results/cnv_fusion_results
```

Step 3 evaluates five arms — `baseline_no_cnv`, `cnv_only`, `early`,
`intermediate`, `late` — and writes `fusion_summary.csv` with per-mode means,
deltas versus baseline, and paired Wilcoxon signed-rank p-values across folds.

| Mode | CNV enters |
|---|---|
| `baseline_no_cnv` | not used (reference arm) |
| `cnv_only` | tabular CNV alone, no graph stream (ablation) |
| `early` | appended to node features before message passing |
| `intermediate` | separate gated MLP stream, concatenated pre-head |
| `late` | α-weighted blend of RGCN and RandomForest probabilities |

### Evaluation convention

Both `train_cross_validation.py` and `train_cnv_fusion_models.py` score
validation/test nodes on the **full graph** (transductive) by default: the ceRNA
graph is fixed prior knowledge independent of labels. Pass
`--eval-train-subgraph` to either script for the stricter inductive setting.
Use the same setting for every arm you intend to compare.

### CNV coverage caveat

`build_cnv_fusion_graphs.py` writes `cnv_coverage_report.json` with per-node-type
CNV coverage. Gene-level CNV matrices do not cover miRNA (and cover few lncRNA)
nodes; those are imputed to 0 and flagged by the `cnv_observed` mask, which is
carried on every fusion graph and included as a feature in early fusion. Because
GISTIC2 encodes copy-neutral as 0, this mask is what distinguishes "measured as
neutral" from "not measured".

## Utility Scripts

Utility and plotting scripts are grouped under `scripts/`.

## Graph Schema

- Node types:
  - `0`: mRNA
  - `1`: lncRNA
  - `2`: miRNA
- Edge types:
  - `0`: miRNA -> mRNA
  - `1`: lncRNA -> miRNA
  - `2`: inferred ceRNA relation (added symmetrically between mRNAs sharing a miRNA regulator)

Identifier normalization is defined once in `src/utils/ids.py`: Ensembl IDs drop
the version suffix, everything else is lowercased. All modules import it from
there — divergent copies silently corrupt node alignment.

## Reproducibility

All trainers seed numpy, `random`, and torch per fold before model construction,
so repeated runs with the same `--seed` produce identical metrics. Report the
result obtained at a fixed seed; do not search over seeds for a favourable
outcome.

## Data Sources

- TCGA-GBM expression and clinical metadata via UCSC Xena
- TCGA-GBM gene-level CNV (GISTIC2) via UCSC Xena
- TargetScan miRNA target predictions
- ENCORI interaction evidence
- HGNC complete set for symbol/Ensembl mapping

