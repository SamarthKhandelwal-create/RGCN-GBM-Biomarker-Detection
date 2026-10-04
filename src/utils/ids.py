"""Canonical identifier normalization shared across the pipeline.

Every module that maps external identifiers onto graph nodes must use
``normalize_id`` from here. Divergent copies silently corrupt node alignment,
which is the hardest failure mode in this pipeline to detect.

Convention:
- Ensembl gene IDs keep their case and drop the version suffix (ENSG0001.5 -> ENSG0001).
- Everything else (miRNA IDs, gene symbols) is lowercased.
"""


def normalize_id(gene_id) -> str:
    """Normalize a gene/miRNA identifier to its canonical graph-node key."""
    s = str(gene_id).strip()
    if s.upper().startswith("ENSG"):
        return s.split(".")[0]
    return s.lower()
