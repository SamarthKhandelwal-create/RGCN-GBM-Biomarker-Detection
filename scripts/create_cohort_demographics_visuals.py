"""
create_cohort_demographics_visuals.py

Generates cohort demographics for the TCGA-GBM + GTEx normal-brain samples
used in the ceRNA-RGCN pipeline.  Data is fetched live from UCSC Xena hubs:
  * TCGA-GBM clinical: tcga.xenahubs.net  (GBM_clinicalMatrix)
  * GTEx phenotype:    toil.xenahubs.net   (TcgaTargetGTEX_phenotype.txt)

Outputs (results/publication_figures/cohort_demographics/):
  - cohort_demographics_summary.csv
  - tcga_gbm_clinical.csv
  - gtex_brain_samples.csv
  - cohort_demographics_panel.png / .pdf
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xenaPython as xp
import xenaPython.xenaQuery as xq

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "publication_figures" / "cohort_demographics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Xena hub config ──────────────────────────────────────────────────────────
LEGACY_HOST = "https://tcga.xenahubs.net"
CLINICAL_DATASET = "TCGA.GBM.sampleMap/GBM_clinicalMatrix"

TOIL_HOST = "https://toil.xenahubs.net"
TOIL_PHENO = "TcgaTargetGTEX_phenotype.txt"

# TCGA-GBM clinical fields we care about
TCGA_FIELDS = [
    "age_at_initial_pathologic_diagnosis",
    "gender",
    "vital_status",
    "days_to_death",
    "G_CIMP_STATUS",
    "GeneExp_Subtype",
    "radiation_therapy",
    "karnofsky_performance_score",
    "chemo_therapy",
]


# ── Xena helpers ─────────────────────────────────────────────────────────────
def _field_code_map(host: str, dataset: str, field: str) -> list:
    rows = xp.field_codes(host, dataset, [field])
    for row in rows:
        if row.get("name") == field:
            return str(row.get("code", "")).split("\t")
    return []


def _fetch_field(host: str, dataset: str, samples: list, field: str) -> pd.Series:
    raw = xp.dataset_probe_values(host, dataset, samples, [field])
    data_list = None
    if raw and isinstance(raw, list):
        for item in raw:
            if isinstance(item, list):
                if len(item) == len(samples) and not isinstance(item[0], list):
                    data_list = item
                    break
                if len(item) == 1 and isinstance(item[0], list) and len(item[0]) == len(samples):
                    data_list = item[0]
                    break
        if data_list is None and len(raw) > 1 and isinstance(raw[1], list) and len(raw[1]) > 0:
            data_list = raw[1][0] if isinstance(raw[1][0], list) else raw[1]
        if data_list is None and isinstance(raw[0], list):
            data_list = raw[0]
    if data_list is None:
        return pd.Series([np.nan] * len(samples), index=samples)
    s = pd.Series(data_list, index=samples).replace("NaN", np.nan)
    code_map = _field_code_map(host, dataset, field)
    if code_map:
        def decode(x):
            try:
                i = int(float(x))
                if 0 <= i < len(code_map):
                    return code_map[i]
            except (ValueError, TypeError):
                pass
            return x
        s = s.apply(decode)
    return s


# ── Fetch TCGA-GBM clinical ─────────────────────────────────────────────────
def fetch_tcga_gbm_clinical() -> pd.DataFrame:
    print("Fetching TCGA-GBM clinical data from Xena …")
    samples = xq.dataset_samples(LEGACY_HOST, CLINICAL_DATASET)
    print(f"  Total TCGA-GBM clinical samples: {len(samples)}")

    df = pd.DataFrame(index=samples)
    for field in TCGA_FIELDS:
        print(f"  Fetching {field} …")
        df[field] = _fetch_field(LEGACY_HOST, CLINICAL_DATASET, samples, field)

    # Keep only primary tumor samples (barcode segment 4 starts with '01')
    def _is_tumor(sid):
        parts = sid.split("-")
        return len(parts) >= 4 and parts[3].startswith("01")
    df = df[df.index.map(_is_tumor)]
    print(f"  Primary tumor samples: {len(df)}")

    # Clean numeric columns
    df["age_at_initial_pathologic_diagnosis"] = pd.to_numeric(
        df["age_at_initial_pathologic_diagnosis"], errors="coerce"
    )
    df["days_to_death"] = pd.to_numeric(df["days_to_death"], errors="coerce")
    df["karnofsky_performance_score"] = pd.to_numeric(
        df["karnofsky_performance_score"], errors="coerce"
    )
    return df


# ── Fetch GTEx brain normals ─────────────────────────────────────────────────
def fetch_gtex_brain_normals() -> pd.DataFrame:
    print("Fetching GTEx brain-normal sample info from Toil hub …")
    pheno_samples = xq.dataset_samples(TOIL_HOST, TOIL_PHENO)
    pheno_fields = ["_study", "_primary_site", "_sample_type", "detailed_category", "_gender"]

    # Fetch phenotype matrix (samples × fields)
    frames = []
    for fld in pheno_fields:
        vals = xq.dataset_probe_values(TOIL_HOST, TOIL_PHENO, pheno_samples, [fld])
        if vals and isinstance(vals, list):
            data = None
            for item in vals:
                if isinstance(item, list) and len(item) == len(pheno_samples):
                    data = item
                    break
                if isinstance(item, list) and len(item) == 1 and isinstance(item[0], list):
                    data = item[0]
                    break
            if data is None and len(vals) > 1 and isinstance(vals[1], list):
                data = vals[1][0] if isinstance(vals[1][0], list) else vals[1]
            if data is None and isinstance(vals[0], list):
                data = vals[0]
            if data is not None:
                frames.append(pd.Series(data, index=pheno_samples, name=fld))
    pheno = pd.concat(frames, axis=1).replace("NaN", np.nan)
    pheno = pheno.apply(pd.to_numeric, errors="coerce")

    # Decode code lists
    code_maps = {}
    for fld in pheno_fields:
        cm = _field_code_map(TOIL_HOST, TOIL_PHENO, fld)
        if cm:
            code_maps[fld] = cm

    def _decode_col(col_name, val):
        try:
            i = int(float(val))
            cm = code_maps.get(col_name, [])
            if 0 <= i < len(cm):
                return cm[i]
        except (ValueError, TypeError):
            pass
        return val

    for fld in pheno_fields:
        if fld in code_maps:
            pheno[fld] = pheno[fld].apply(lambda v, f=fld: _decode_col(f, v))

    # Filter: GTEX + Brain
    mask = (pheno["_study"] == "GTEX") & (pheno["_primary_site"] == "Brain")
    gtex = pheno.loc[mask].copy()
    print(f"  GTEx brain samples: {len(gtex)}")
    return gtex


# ── Summary table ────────────────────────────────────────────────────────────
def build_summary(tcga: pd.DataFrame, gtex: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_tcga = len(tcga)
    n_gtex = len(gtex)

    rows.append({"Metric": "TCGA-GBM primary tumor samples", "Value": n_tcga})
    rows.append({"Metric": "GTEx normal brain samples", "Value": n_gtex})

    # ── TCGA-GBM demographics ──
    age = tcga["age_at_initial_pathologic_diagnosis"].dropna()
    if len(age):
        rows.extend([
            {"Metric": "TCGA-GBM Age mean", "Value": f"{age.mean():.1f}"},
            {"Metric": "TCGA-GBM Age median", "Value": f"{age.median():.1f}"},
            {"Metric": "TCGA-GBM Age IQR",
             "Value": f"{age.quantile(0.25):.1f}-{age.quantile(0.75):.1f}"},
            {"Metric": "TCGA-GBM Age range",
             "Value": f"{age.min():.0f}-{age.max():.0f}"},
        ])

    for col, label in [
        ("gender", "Gender"),
        ("vital_status", "Vital Status"),
        ("G_CIMP_STATUS", "G-CIMP / IDH"),
        ("GeneExp_Subtype", "Molecular Subtype"),
        ("radiation_therapy", "Radiation"),
        ("chemo_therapy", "Chemotherapy"),
    ]:
        if col in tcga.columns:
            vc = tcga[col].value_counts(dropna=False)
            for k, v in vc.items():
                lbl = "Missing" if pd.isna(k) else str(k)
                rows.append({
                    "Metric": f"TCGA-GBM {label}: {lbl}",
                    "Value": f"{v} ({100.0 * v / n_tcga:.1f}%)",
                })

    # ── GTEx demographics ──
    if "_gender" in gtex.columns:
        vc = gtex["_gender"].value_counts(dropna=False)
        for k, v in vc.items():
            lbl = "Missing" if pd.isna(k) else str(k)
            rows.append({
                "Metric": f"GTEx Gender: {lbl}",
                "Value": f"{v} ({100.0 * v / n_gtex:.1f}%)",
            })

    if "detailed_category" in gtex.columns:
        vc = gtex["detailed_category"].value_counts(dropna=False)
        for k, v in vc.items():
            lbl = "Missing" if pd.isna(k) else str(k)
            rows.append({
                "Metric": f"GTEx Brain Region: {lbl}",
                "Value": f"{v} ({100.0 * v / n_gtex:.1f}%)",
            })

    return pd.DataFrame(rows)


# ── Visualisation ────────────────────────────────────────────────────────────
def _bar(ax, s: pd.Series, title: str, xlabel: str = "Count"):
    s = s.copy()
    s.index = ["Missing" if pd.isna(x) else str(x) for x in s.index]
    # Separate missing count, then drop it from the bars
    n_missing = int(s.get("Missing", 0))
    s = s.drop("Missing", errors="ignore")
    s = s.sort_values(ascending=False)
    colors = sns.color_palette("Set2", n_colors=max(len(s), 1))
    ax.barh(range(len(s)), s.values, color=colors)
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels(s.index, fontsize=10)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=13, weight="bold")
    ax.set_xlabel(xlabel, fontsize=11)
    ax.tick_params(labelsize=10)
    for i, v in enumerate(s.values):
        ax.text(v + max(s.values) * 0.01, i, str(v), va="center", fontsize=9)
    if n_missing > 0:
        ax.text(1.0, 1.01, f"Missing: {n_missing}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color="grey", style="italic",
                clip_on=False)


def plot_demographics(tcga: pd.DataFrame, gtex: pd.DataFrame):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(18, 8), facecolor="white")
    axes = axes.flatten()

    # 1) TCGA-GBM age distribution
    age = tcga["age_at_initial_pathologic_diagnosis"].dropna()
    sns.histplot(age, bins=15, kde=True, ax=axes[0], color="#2A9D8F")
    axes[0].set_title("TCGA-GBM Age Distribution", fontsize=13, weight="bold")
    axes[0].set_xlabel("Age (years)", fontsize=11)
    axes[0].set_ylabel("Patients", fontsize=11)

    # 2) TCGA-GBM sex
    _bar(axes[1], tcga["gender"].value_counts(dropna=False), "TCGA-GBM Sex")

    # 3) TCGA-GBM vital status
    _bar(axes[2], tcga["vital_status"].value_counts(dropna=False), "TCGA-GBM Vital Status")

    # 4) TCGA-GBM molecular subtype
    _bar(axes[3], tcga["GeneExp_Subtype"].value_counts(dropna=False),
         "TCGA-GBM Molecular Subtype")

    # 5) TCGA-GBM G-CIMP / IDH
    _bar(axes[4], tcga["G_CIMP_STATUS"].value_counts(dropna=False),
         "TCGA-GBM G-CIMP (IDH proxy)")

    # 6) GTEx brain regions
    if "detailed_category" in gtex.columns:
        regions = gtex["detailed_category"].value_counts(dropna=False)
        _bar(axes[5], regions, "GTEx Normal Brain Regions")
    else:
        axes[5].text(0.5, 0.5, f"GTEx brain normals\nN = {len(gtex)}",
                     ha="center", va="center", fontsize=14, transform=axes[5].transAxes)
        axes[5].set_title("GTEx Normal Brain", fontsize=13, weight="bold")

    fig.suptitle(
        f"Cohort Demographics — TCGA-GBM (N={len(tcga)}) + GTEx Normal Brain (N={len(gtex)})",
        fontsize=16, weight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_png = OUT_DIR / "cohort_demographics_panel.png"
    out_pdf = OUT_DIR / "cohort_demographics_panel.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_png, out_pdf


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    tcga = fetch_tcga_gbm_clinical()
    gtex = fetch_gtex_brain_normals()

    summary = build_summary(tcga, gtex)
    summary_path = OUT_DIR / "cohort_demographics_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))

    tcga.to_csv(OUT_DIR / "tcga_gbm_clinical.csv")
    gtex.to_csv(OUT_DIR / "gtex_brain_samples.csv")

    png, pdf = plot_demographics(tcga, gtex)

    print(f"\nTCGA-GBM N = {len(tcga)}, GTEx Brain N = {len(gtex)}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {png}")
    print(f"Saved: {pdf}")


if __name__ == "__main__":
    main()
