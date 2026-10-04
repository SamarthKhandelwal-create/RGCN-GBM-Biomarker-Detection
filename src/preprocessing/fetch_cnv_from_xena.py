#!/usr/bin/env python3
"""Fetch TCGA GBM CNV (GISTIC2) from UCSC Xena and map to project node IDs.

Outputs:
- results/cnv_gene_scores.csv
- results/cnv_fetch_report.json
"""

import json
import gzip
import os
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.utils.id_mapping import get_mapper
from src.utils.ids import normalize_id

RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", "results"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CNV_OUT = RESULTS_DIR / "cnv_gene_scores.csv"
REPORT_OUT = RESULTS_DIR / "cnv_fetch_report.json"

# Known working GBM CNV matrix endpoints on Xena. Keep .gz form to avoid 403.
CNV_URLS = [
    "https://tcga.xenahubs.net/download/TCGA.GBM.sampleMap/Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz",
    "https://tcga.xenahubs.net/download/TCGA.GBM.sampleMap/Gistic2_CopyNumber_Gistic2_all_data_by_genes.gz",
]


def try_download_matrix() -> tuple[pd.DataFrame, str]:
    last_err = None
    for url in CNV_URLS:
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            with gzip.GzipFile(fileobj=BytesIO(r.content)) as gz:
                df = pd.read_csv(gz, sep="\t")
            if df.shape[1] < 3:
                raise ValueError(f"CNV table shape unexpected: {df.shape}")
            return df, url
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Failed to download CNV matrix from Xena candidates: {last_err}")


def main() -> int:
    print("Downloading GBM CNV matrix from Xena...")
    cnv_df, source_url = try_download_matrix()
    print(f"Loaded CNV matrix: {cnv_df.shape} from {source_url}")

    gene_col = cnv_df.columns[0]
    sample_cols = [c for c in cnv_df.columns[1:] if str(c).startswith("TCGA-")]
    if len(sample_cols) == 0:
        raise RuntimeError("No TCGA sample columns found in CNV matrix")

    work = cnv_df[[gene_col] + sample_cols].copy()
    work.rename(columns={gene_col: "gene_symbol"}, inplace=True)

    # Convert values to numeric and average across GBM samples.
    for c in sample_cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work["cnv_mean"] = work[sample_cols].mean(axis=1, skipna=True)

    mapper = get_mapper(strict=True)
    ensembl_ids = []
    normalized_ids = []

    for sym in work["gene_symbol"].astype(str):
        ens = mapper.resolve_gene_id(sym, target_type="ensembl")
        if ens is None:
            ens = ""
        ensembl_ids.append(ens)
        normalized_ids.append(normalize_id(ens) if ens else normalize_id(sym))

    out = pd.DataFrame(
        {
            "gene_symbol": work["gene_symbol"].astype(str),
            "ensembl_id": ensembl_ids,
            "normalized_id": normalized_ids,
            "cnv_mean": work["cnv_mean"].astype(float),
        }
    )

    # Keep best value per normalized ID when duplicates appear.
    out = out.dropna(subset=["cnv_mean"])
    out = out.sort_values("cnv_mean", ascending=False)
    out = out.drop_duplicates(subset=["normalized_id"], keep="first")
    out.to_csv(CNV_OUT, index=False)

    # The two candidate matrices have different value semantics: 'thresholded'
    # is discrete GISTIC2 calls in {-2,-1,0,1,2}; 'all_data_by_genes' is
    # continuous log2 ratio. The paper must state which was used, so record it.
    matrix_variant = (
        "gistic2_thresholded" if "thresholded" in source_url else "gistic2_continuous"
    )
    resolved = int((out["ensembl_id"].astype(str).str.len() > 0).sum())
    report = {
        "source_url": source_url,
        "matrix_variant": matrix_variant,
        "raw_rows": int(cnv_df.shape[0]),
        "raw_cols": int(cnv_df.shape[1]),
        "sample_count": int(len(sample_cols)),
        "mapped_rows": int(out.shape[0]),
        "symbol_to_ensembl_resolved": resolved,
        "symbol_to_ensembl_resolution_rate": (
            round(resolved / int(cnv_df.shape[0]), 4) if cnv_df.shape[0] else 0.0
        ),
        "output": str(CNV_OUT),
    }
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved CNV scores: {CNV_OUT}")
    print(f"Saved fetch report: {REPORT_OUT}")
    print(f"  Matrix variant: {matrix_variant}")
    print(f"  Symbol->Ensembl resolution: {resolved}/{cnv_df.shape[0]} "
          f"({report['symbol_to_ensembl_resolution_rate']:.1%})")
    if resolved < 0.5 * cnv_df.shape[0]:
        print("  WARNING: fewer than half of CNV rows resolved to Ensembl IDs. "
              "Check that the HGNC reference set is current.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
