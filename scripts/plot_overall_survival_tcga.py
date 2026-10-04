"""
plot_overall_survival_tcga.py

Kaplan-Meier overall survival curve for the TCGA-GBM cohort.
Uses cached clinical data (results/publication_figures/cohort_demographics/tcga_gbm_clinical.csv)
and fetches days_to_last_followup from Xena for censored (LIVING) patients.

Output: results/publication_figures/cohort_demographics/overall_survival_tcga.png/.pdf
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import xenaPython as xp
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

ROOT = Path(__file__).resolve().parents[1]
CLIN_CSV = ROOT / "results" / "publication_figures" / "cohort_demographics" / "tcga_gbm_clinical.csv"
OUT_DIR = ROOT / "results" / "publication_figures" / "cohort_demographics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LEGACY_HOST = "https://tcga.xenahubs.net"
CLINICAL_DATASET = "TCGA.GBM.sampleMap/GBM_clinicalMatrix"


def _fetch_field(samples: list, field: str) -> pd.Series:
    raw = xp.dataset_probe_values(LEGACY_HOST, CLINICAL_DATASET, samples, [field])
    data = None
    if raw and isinstance(raw, list):
        for item in raw:
            if isinstance(item, list):
                if len(item) == len(samples) and not isinstance(item[0], list):
                    data = item; break
                if len(item) == 1 and isinstance(item[0], list) and len(item[0]) == len(samples):
                    data = item[0]; break
        if data is None and len(raw) > 1 and isinstance(raw[1], list):
            data = raw[1][0] if isinstance(raw[1][0], list) else raw[1]
        if data is None and isinstance(raw[0], list):
            data = raw[0]
    if data is None:
        return pd.Series([np.nan] * len(samples), index=samples)
    s = pd.Series(data, index=samples).replace("NaN", np.nan)
    # decode codes if present
    codes_res = xp.field_codes(LEGACY_HOST, CLINICAL_DATASET, [field])
    if codes_res and codes_res[0].get("code"):
        code_map = codes_res[0]["code"].split("\t")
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


def build_survival_df() -> pd.DataFrame:
    df = pd.read_csv(CLIN_CSV, index_col=0)
    df["vital_status"] = df["vital_status"].astype(str).str.strip()
    df["days_to_death"] = pd.to_numeric(df["days_to_death"], errors="coerce")

    # Fetch follow-up time for censored patients
    print("Fetching days_to_last_followup from Xena …")
    samples = df.index.tolist()
    df["days_to_last_followup"] = pd.to_numeric(
        _fetch_field(samples, "days_to_last_followup"), errors="coerce"
    )

    # Build event / duration
    df["event"] = (df["vital_status"] == "DECEASED").astype(int)
    df["duration"] = np.where(
        df["event"] == 1,
        df["days_to_death"],
        df["days_to_last_followup"],
    )
    # Convert days → months
    df["duration_months"] = df["duration"] / 30.44

    # Drop rows with no duration info
    df = df.dropna(subset=["duration_months"])
    df = df[df["duration_months"] > 0]
    print(f"Analysable patients: {len(df)}  (events: {df['event'].sum()}, censored: {(df['event']==0).sum()})")
    return df


def plot_km(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5), facecolor="white")

    kmf = KaplanMeierFitter()
    kmf.fit(df["duration_months"], event_observed=df["event"], label="TCGA-GBM")
    kmf.plot_survival_function(
        ax=ax,
        ci_show=True,
        color="#2A9D8F",
        linewidth=2,
        ci_alpha=0.15,
    )

    # Median survival line
    median_os = kmf.median_survival_time_
    ax.axvline(median_os, color="#E76F51", linestyle="--", linewidth=1.4, label=f"Median OS = {median_os:.1f} mo")
    ax.axhline(0.5, color="#E76F51", linestyle=":", linewidth=1.0, alpha=0.6)

    # Annotate median
    ax.text(median_os + 1, 0.53, f"{median_os:.1f} mo", color="#E76F51", fontsize=10)

    # At-risk table below x-axis
    time_points = [0, 6, 12, 18, 24, 36, 48, 60]
    at_risk = [int((df["duration_months"] >= t).sum()) for t in time_points]
    table_y = -0.18
    ax.text(-5, table_y, "At risk:", transform=ax.get_xaxis_transform(),
            ha="right", va="top", fontsize=9, fontweight="bold")
    for t, n in zip(time_points, at_risk):
        ax.text(t, table_y, str(n), transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9)

    n_total = len(df)
    n_events = int(df["event"].sum())
    ax.set_title(
        f"Overall Survival — TCGA-GBM (N={n_total}, events={n_events})",
        fontsize=13, weight="bold", pad=10,
    )
    ax.set_xlabel("Time (months)", fontsize=12)
    ax.set_ylabel("Survival Probability", fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.legend(fontsize=10, framealpha=0.8)
    ax.tick_params(labelsize=10)

    fig.tight_layout()

    out_png = OUT_DIR / "overall_survival_tcga.png"
    out_pdf = OUT_DIR / "overall_survival_tcga.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")
    return out_png


def main():
    df = build_survival_df()
    plot_km(df)

    print(f"\nMedian OS: {df['duration_months'].median():.1f} months (all)")
    deceased = df[df["event"] == 1]
    print(f"Median time-to-death (events only): {deceased['duration_months'].median():.1f} months")


if __name__ == "__main__":
    main()
