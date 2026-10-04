#!/usr/bin/env python3
"""Utilities for loading direct biomarker labels on graph nodes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Set, Tuple

import numpy as np

from src.utils.id_mapping import get_mapper
from src.utils.ids import normalize_id


def _build_biomarker_set(biomarkers: dict) -> tuple[Set[str], Dict[str, int]]:
    known = set()
    # Symbol->Ensembl resolution needs real HGNC data, but entries that already
    # carry an ensembl_id do not. Require the reference set only when at least
    # one entry actually depends on it, so Ensembl-complete biomarker files
    # still work offline.
    needs_symbol_resolution = any(
        row.get("symbol") and not row.get("ensembl_id")
        for key in ("mRNA", "lncRNA")
        for row in biomarkers.get(key, [])
    )
    mapper = get_mapper(strict=needs_symbol_resolution)

    coverage = {
        "mRNA_total": 0,
        "mRNA_ensg_present": 0,
        "mRNA_symbol_mapped": 0,
        "lncRNA_total": 0,
        "lncRNA_ensg_present": 0,
        "lncRNA_symbol_mapped": 0,
        "miRNA_total": 0,
    }

    for row in biomarkers.get("mRNA", []):
        coverage["mRNA_total"] += 1
        ensg = row.get("ensembl_id")
        symbol = row.get("symbol")
        if ensg:
            known.add(normalize_id(ensg))
            coverage["mRNA_ensg_present"] += 1
        if symbol:
            mapped = mapper.resolve_gene_id(symbol, target_type="ensembl")
            if mapped:
                known.add(normalize_id(mapped))
                coverage["mRNA_symbol_mapped"] += 1
            else:
                # Keep the raw symbol as a fallback key for rare symbol-indexed mappings.
                known.add(normalize_id(symbol))

    for row in biomarkers.get("lncRNA", []):
        coverage["lncRNA_total"] += 1
        ensg = row.get("ensembl_id")
        symbol = row.get("symbol")
        if ensg:
            known.add(normalize_id(ensg))
            coverage["lncRNA_ensg_present"] += 1
        if symbol:
            mapped = mapper.resolve_gene_id(symbol, target_type="ensembl")
            if mapped:
                known.add(normalize_id(mapped))
                coverage["lncRNA_symbol_mapped"] += 1
            else:
                known.add(normalize_id(symbol))

    for row in biomarkers.get("miRNA", []):
        coverage["miRNA_total"] += 1
        mirna_id = row.get("id")
        if mirna_id:
            known.add(normalize_id(mirna_id))

    return known, coverage


def load_node_labels(
    node_mapping_path: str | Path = "results/node_mapping.json",
    biomarkers_path: str | Path = "data/known_gbm_biomarkers.json",
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Load binary biomarker labels aligned with node indices.

    Returns:
        labels: np.ndarray shape [num_nodes], values in {0,1}
        stats: basic bookkeeping counts
    """
    node_mapping_path = Path(node_mapping_path)
    biomarkers_path = Path(biomarkers_path)

    if not node_mapping_path.exists():
        raise FileNotFoundError(f"Node mapping not found: {node_mapping_path}")
    if not biomarkers_path.exists():
        raise FileNotFoundError(f"Biomarker file not found: {biomarkers_path}")

    with open(node_mapping_path, "r", encoding="utf-8") as f:
        node_mapping = json.load(f)
    with open(biomarkers_path, "r", encoding="utf-8") as f:
        biomarkers = json.load(f)

    known, coverage = _build_biomarker_set(biomarkers)

    num_nodes = max(int(v) for v in node_mapping.values()) + 1
    labels = np.zeros(num_nodes, dtype=np.int64)

    hit_count = 0
    for node_id, node_idx in node_mapping.items():
        if normalize_id(node_id) in known:
            labels[int(node_idx)] = 1
            hit_count += 1

    stats = {
        "num_nodes": int(num_nodes),
        "num_positive": int(labels.sum()),
        "num_negative": int((labels == 0).sum()),
        "mapping_hits": int(hit_count),
        "known_biomarkers": int(len(known)),
        **coverage,
    }
    return labels, stats
