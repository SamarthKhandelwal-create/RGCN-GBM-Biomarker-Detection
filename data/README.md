# data/

Inputs to the pipeline. Most files here are gitignored because they are large
or downloadable; the exceptions are small, hand-curated files that define the
experiment and cannot be regenerated from code.

## Tracked

- `known_gbm_biomarkers.json` — the positive-class label definitions for node
  classification. Every model in this repository is trained against these
  labels, so the file is version-controlled.

  ```json
  {
    "mRNA":   [{"ensembl_id": "ENSG00000141510", "symbol": "TP53"}],
    "lncRNA": [{"ensembl_id": "ENSG00000251562", "symbol": "MALAT1"}],
    "miRNA":  [{"id": "hsa-mir-21"}]
  }
  ```

  Entries carrying `ensembl_id` are matched directly. Entries with only
  `symbol` require the HGNC reference set below.

## Not tracked (download locally)

- `hgnc_complete_set.txt` — HGNC symbol ↔ Ensembl ↔ Entrez mapping, required by
  any step that resolves gene symbols.

  ```bash
  curl -o data/hgnc_complete_set.txt \
    https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt
  ```

  Override the location with the `HGNC_PATH` environment variable. Steps that
  depend on symbol resolution raise `MissingReferenceDataError` when this file
  is absent rather than silently emitting near-empty output.
