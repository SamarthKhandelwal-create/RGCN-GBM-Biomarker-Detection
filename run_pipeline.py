#!/usr/bin/env python
"""Core pipeline: prerequisite checks, graph construction, cross-validation,
and (optionally) the CNV fusion benchmark."""

import argparse
import os
import sys
import subprocess
from pathlib import Path


def run_command(cmd, description):
    print(f"\n{'='*60}\n{description}\n{'='*60}")
    result = subprocess.run(cmd, shell=True, cwd=os.getcwd())
    if result.returncode != 0:
        print(f"FAILED: {description}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Run the GBM RGCN pipeline")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--with-cnv",
        action="store_true",
        help="Also build CNV fusion graphs and run the fusion benchmark.",
    )
    parser.add_argument(
        "--skip-cv",
        action="store_true",
        help="Skip the ceRNA-only cross-validation step.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).parent
    os.chdir(repo_root)
    py = f'"{sys.executable}"'

    required_files = [
        "results/DE_mRNA_logFC_abs_gt1.tsv",
        "results/DE_lncRNA_logFC_abs_gt1.tsv",
        "results/DE_miRNA_logFC_abs_gt1.tsv",
        "results/node_features_matrix.csv",
    ]

    missing = [f for f in required_files if not (repo_root / f).exists()]
    if missing:
        print(f"Missing required files: {missing}")
        print("Run preprocessing first.")
        return 1

    if not (repo_root / "data/known_gbm_biomarkers.json").exists():
        print("Missing node labels: data/known_gbm_biomarkers.json")
        return 1

    graph_path = repo_root / "results/hetero_graph_GBM.pt"
    if not graph_path.exists():
        if not run_command(f"{py} src/graph/build_graph.py", "Build graph"):
            return 1

    cv_dir = repo_root / "results/cv_results"
    if not args.skip_cv:
        cv_dir.mkdir(parents=True, exist_ok=True)
        if not run_command(
            f'{py} src/training/train_cross_validation.py --graph-path "{graph_path}" '
            f'--outdir "{cv_dir}" --folds {args.folds} --epochs {args.epochs} --seed {args.seed}',
            "Cross-validation (ceRNA only)",
        ):
            return 1

    if args.with_cnv:
        if not (repo_root / "results/cnv_gene_scores.csv").exists():
            if not run_command(
                f"{py} src/preprocessing/fetch_cnv_from_xena.py", "Fetch CNV data"
            ):
                return 1
        if not run_command(
            f"{py} src/graph/build_cnv_fusion_graphs.py", "Build CNV fusion graphs"
        ):
            return 1

        fusion_dir = repo_root / "results/cnv_fusion_results"
        if not run_command(
            f'{py} src/training/train_cnv_fusion_models.py --outdir "{fusion_dir}" '
            f"--folds {args.folds} --epochs {args.epochs} --seed {args.seed}",
            "CNV fusion benchmark",
        ):
            return 1
        print(f"\nFusion summary: {fusion_dir / 'fusion_summary.csv'}")

    print(f"\nPipeline complete. Results in: {cv_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
