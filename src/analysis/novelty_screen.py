#!/usr/bin/env python3
"""Alias-expanded PubMed novelty screen for the candidate miRNA loci.

The screen reported in the first version of the manuscript matched each locus
by its miRBase precursor identifier alone (`hsa-mir-203b`). Papers that discuss
a locus only by its mature-strand name (`hsa-miR-203b-3p`), by a bare numeric
form (`miR-203b`), or by a historical alias were therefore not counted, so the
reported prior-report counts were lower bounds.

This rescreen expands each precursor to its conventional naming variants and
queries PubMed E-utilities for each, taking the union of PMIDs. miRNA naming is
regular enough that the variants can be generated from the precursor without a
full miRBase alias table:

    hsa-mir-203b  ->  hsa-mir-203b, hsa-miR-203b, miR-203b, microRNA-203b,
                      hsa-miR-203b-3p, hsa-miR-203b-5p, miR-203b-3p, miR-203b-5p

Numbered-copy suffixes (`-1`, `-2`) denote distinct genomic loci that produce
the same mature sequence, so `hsa-mir-450a-2` is additionally searched under the
copy-independent stem `hsa-mir-450a`, which is how the mature product is named.

Counts are restricted to title/abstract co-mention with glioma, glioblastoma,
or GBM, matching the original screen's scope.

Run:
    python -m src.analysis.novelty_screen
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "novelty_screen"

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
DISEASE = '("glioma"[Title/Abstract] OR "glioblastoma"[Title/Abstract] OR "GBM"[Title/Abstract])'

CANDIDATES = [
    "hsa-mir-1258",
    "hsa-mir-203b",
    "hsa-mir-450a-2",
    "hsa-mir-888",
    "hsa-mir-5683",
]

# Loci reported in the manuscript as already well represented in the glioma
# literature; rescreened too, so the comparison stays like-for-like.
REFERENCE = ["hsa-mir-196a", "hsa-mir-224", "hsa-mir-135b"]

PAUSE = 0.4  # stay under the unauthenticated E-utilities rate limit


def aliases(precursor: str) -> list[str]:
    """Conventional naming variants for a miRBase precursor identifier."""
    m = re.fullmatch(r"(hsa)-mir-([0-9a-z\-]+)", precursor)
    if not m:
        return [precursor]
    stem = m.group(2)

    stems = {stem}
    # A trailing numbered copy (-1, -2) marks a distinct locus giving the same
    # mature product, which is named without the copy number.
    copy = re.fullmatch(r"(.+?)-(\d+)", stem)
    if copy:
        stems.add(copy.group(1))

    out: list[str] = []
    for s in sorted(stems):
        out += [
            f"hsa-mir-{s}",
            f"hsa-miR-{s}",
            f"miR-{s}",
            f"microRNA-{s}",
            f"hsa-miR-{s}-3p",
            f"hsa-miR-{s}-5p",
            f"miR-{s}-3p",
            f"miR-{s}-5p",
        ]
    # PubMed matching is case-insensitive, so mir/miR pairs are redundant;
    # keep them for transparency but de-duplicate case-insensitively.
    seen, uniq = set(), []
    for a in out:
        if a.lower() not in seen:
            seen.add(a.lower())
            uniq.append(a)
    return uniq


def pubmed_pmids(term: str) -> list[str]:
    q = urllib.parse.urlencode(
        {"db": "pubmed", "term": term, "retmode": "json", "retmax": "200"}
    )
    with urllib.request.urlopen(f"{EUTILS}?{q}", timeout=30) as r:
        data = json.load(r)
    return data.get("esearchresult", {}).get("idlist", [])


def screen(locus: str) -> dict:
    variants = aliases(locus)
    per_variant, union = {}, set()
    for v in variants:
        term = f'"{v}"[Title/Abstract] AND {DISEASE}'
        try:
            pmids = pubmed_pmids(term)
        except Exception as exc:  # network hiccup: record, do not silently zero
            per_variant[v] = {"error": str(exc)}
            continue
        per_variant[v] = {"n": len(pmids), "pmids": pmids}
        union |= set(pmids)
        time.sleep(PAUSE)

    # the original screen: precursor identifier only
    try:
        baseline = pubmed_pmids(f'"{locus}"[Title/Abstract] AND {DISEASE}')
    except Exception:
        baseline = []
    time.sleep(PAUSE)

    return {
        "locus": locus,
        "aliases_searched": variants,
        "per_variant": per_variant,
        "precursor_only_count": len(baseline),
        "alias_expanded_count": len(union),
        "alias_expanded_pmids": sorted(union),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "query_scope": "title/abstract co-mention with glioma, glioblastoma, or GBM",
        "disease_clause": DISEASE,
        "source": "NCBI PubMed E-utilities esearch",
        "candidates": {},
        "reference_loci": {},
    }

    print(f"{'locus':<16} {'precursor-only':>15} {'alias-expanded':>16}")
    print("-" * 50)
    for locus in CANDIDATES:
        r = screen(locus)
        report["candidates"][locus] = r
        print(f"{locus:<16} {r['precursor_only_count']:>15} {r['alias_expanded_count']:>16}")

    print()
    for locus in REFERENCE:
        r = screen(locus)
        report["reference_loci"][locus] = r
        print(f"{locus:<16} {r['precursor_only_count']:>15} {r['alias_expanded_count']:>16}"
              "   (reported as well-characterised)")

    path = OUT / "novelty_screen.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
