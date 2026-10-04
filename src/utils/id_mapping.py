"""
Enhanced ID mapping utilities using mygene and HGNC synonyms.
Provides robust gene/miRNA ID resolution across multiple identifier systems.

Usage:
    from src.utils.id_mapping import IDMapper
    mapper = IDMapper()
    ensembl_id = mapper.symbol_to_ensembl('TP53')
    hgnc_symbol = mapper.ensembl_to_symbol('ENSG00000141510')
"""
import pandas as pd
from pathlib import Path
import os
import warnings
from typing import Dict, Optional, Set

# Search order for the HGNC complete set. `data/` is the correct home for a
# reference annotation input; `results/` is retained only for backward
# compatibility with existing local checkouts.
HGNC_FILENAME = "hgnc_complete_set.txt"
_REPO_ROOT = Path(__file__).parent.parent.parent


def _hgnc_search_paths():
    """Candidate locations for the HGNC complete set, most preferred first.

    Honors HGNC_PATH for an explicit override and RESULTS_DIR/DATA_DIR so that
    runs against a relocated working directory find their own reference data.
    """
    paths = []
    explicit = os.environ.get("HGNC_PATH")
    if explicit:
        paths.append(Path(explicit))
    for env_var, default in (("DATA_DIR", "data"), ("RESULTS_DIR", "results")):
        paths.append(Path(os.environ.get(env_var, default)) / HGNC_FILENAME)
    paths.append(_REPO_ROOT / "data" / HGNC_FILENAME)
    paths.append(_REPO_ROOT / "results" / HGNC_FILENAME)

    seen, unique = set(), []
    for p in paths:
        key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique

# Minimal mappings so that unit-level use and offline smoke tests still work.
# This is NOT sufficient for a real run: mapping ~24k CNV rows against six
# entries silently produces a near-empty CNV table. `strict=True` (the default
# for pipeline entry points) refuses to run on the fallback for that reason.
_FALLBACK_MAPPINGS = {
    'TP53': 'ENSG00000141510',
    'PTEN': 'ENSG00000171862',
    'EGFR': 'ENSG00000146648',
    'FOXO3': 'ENSG00000118985',
    'DICER1': 'ENSG00000100697',
    'DROSHA': 'ENSG00000113318',
}


class MissingReferenceDataError(RuntimeError):
    """Raised when HGNC reference data is required but unavailable."""


class IDMapper:
    """
    Multi-source ID mapping: HGNC symbols <-> Ensembl IDs <-> Entrez IDs.

    Lookups are exact (case-insensitive on symbols). No fuzzy or substring
    matching is performed: a wrong gene mapping is worse than an absent one.
    """

    def __init__(self, strict: bool = False):
        self.symbol_to_ensembl = {}
        self.ensembl_to_symbol = {}
        self.symbol_to_entrez = {}
        self.entrez_to_symbol = {}
        self.mirna_aliases = {}
        self.using_fallback = False
        self.hgnc_path = None
        self._load_hgnc_data(strict=strict)

    def _load_hgnc_data(self, strict: bool):
        """Load HGNC mapping data, or fall back to a minimal built-in table."""
        search_paths = _hgnc_search_paths()
        hgnc_path = next((p for p in search_paths if p.exists()), None)

        if hgnc_path is not None:
            try:
                df = pd.read_csv(hgnc_path, sep='\t', low_memory=False)
                for _, row in df.iterrows():
                    symbol = str(row.get('symbol', '')).strip().upper()
                    ensembl = str(row.get('ensembl_gene_id', '')).strip()
                    entrez = str(row.get('entrez_id', '')).strip()

                    if symbol:
                        if ensembl and ensembl != 'nan':
                            self.symbol_to_ensembl[symbol] = ensembl
                            self.ensembl_to_symbol[ensembl] = symbol
                        if entrez and entrez != 'nan':
                            self.symbol_to_entrez[symbol] = entrez
                            self.entrez_to_symbol[entrez] = symbol
                self.hgnc_path = hgnc_path
                print(f"[IDMapper] Loaded HGNC mappings from {hgnc_path}: "
                      f"{len(self.symbol_to_ensembl)} symbol->Ensembl")
                return
            except Exception as e:
                if strict:
                    raise MissingReferenceDataError(
                        f"Failed to parse HGNC reference data at {hgnc_path}: {e}"
                    ) from e
                warnings.warn(f"[IDMapper] Failed to load HGNC data: {e}", stacklevel=2)

        if strict:
            searched = "\n  ".join(str(p) for p in search_paths)
            raise MissingReferenceDataError(
                "HGNC reference data is required for identifier mapping but was not found.\n"
                f"Searched:\n  {searched}\n"
                "Download the HGNC complete set and place it at "
                f"{search_paths[-2]}, or set HGNC_PATH:\n"
                "  https://storage.googleapis.com/public-download-files/hgnc/"
                "tsv/tsv/hgnc_complete_set.txt"
            )

        self._load_fallback()

    def _load_fallback(self):
        """Load minimal fallback mappings for common genes."""
        for symbol, ensembl in _FALLBACK_MAPPINGS.items():
            self.symbol_to_ensembl[symbol] = ensembl
            self.ensembl_to_symbol[ensembl] = symbol
        self.using_fallback = True
        warnings.warn(
            f"[IDMapper] HGNC reference data not found; using {len(_FALLBACK_MAPPINGS)} "
            "built-in mappings. Identifier resolution will be almost entirely "
            "unsuccessful. Do not use this for a production run.",
            stacklevel=2,
        )

    def resolve_gene_id(self, gene_id: str, target_type='ensembl') -> Optional[str]:
        """
        Resolve a gene ID to target type (ensembl, symbol, or entrez).

        Lookups are exact; symbol lookups are case-insensitive because the
        symbol tables are keyed by uppercase. No fuzzy matching is attempted.

        Args:
            gene_id: input gene identifier
            target_type: one of 'ensembl', 'symbol', 'entrez'

        Returns:
            Resolved ID or None if not found
        """
        gene_id = str(gene_id).strip()
        gene_id_upper = gene_id.upper()

        if target_type == 'ensembl':
            return self.symbol_to_ensembl.get(gene_id_upper)
        if target_type == 'entrez':
            return self.symbol_to_entrez.get(gene_id_upper)
        if target_type == 'symbol':
            resolved = self.ensembl_to_symbol.get(gene_id)
            if resolved is not None:
                return resolved
            return self.entrez_to_symbol.get(gene_id)

        return None
    
    def add_mirna_alias(self, mirna_id: str, canonical_id: str):
        """Register miRNA alias mapping."""
        self.mirna_aliases[str(mirna_id).lower()] = str(canonical_id).lower()
    
    def resolve_mirna(self, mirna_id: str) -> str:
        """Resolve miRNA ID to canonical form."""
        normalized = str(mirna_id).lower()
        return self.mirna_aliases.get(normalized, normalized)


# Global instance
_mapper = None

def get_mapper(strict: bool = False):
    """Get or create the global ID mapper instance.

    Pass ``strict=True`` from pipeline entry points that depend on real
    identifier resolution (graph construction, CNV mapping, label loading) so
    that a missing HGNC reference file fails loudly instead of silently
    producing near-empty output.
    """
    global _mapper
    if _mapper is None:
        _mapper = IDMapper(strict=strict)
    elif strict and _mapper.using_fallback:
        # A non-strict consumer initialized the singleton first; re-init strictly
        # so the caller that actually needs real mappings still gets the error.
        _mapper = IDMapper(strict=True)
    return _mapper
