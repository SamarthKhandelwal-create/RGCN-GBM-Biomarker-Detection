"""
action_benchmark_leaderboard.py  –  VIDEO ACTION SHOT #2

Loads benchmark fold results and reveals an animated model leaderboard,
complete with colour-coded AUC bars and medal icons.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from rich import box
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

ROOT = Path(__file__).resolve().parents[1]
console = Console()

MEDAL = {0: "🥇", 1: "🥈", 2: "🥉"}
MODEL_STYLES = {
    "RGCN-CM":        "bold cyan",
    "RGCN-EW":        "bold cyan",
    "GCBRGCN":        "bold magenta",
    "GCN-EW":         "bright_blue",
    "GCN":            "bright_blue",
    "GAT":            "bold yellow",
    "hierarchical_nn":"bright_green",
    "KNN":            "white",
    "Random Forest":  "white",
    "Logistic Regression": "dim white",
}


def _extract_mean(val: str) -> float:
    try:
        return float(str(val).split("±")[0].strip())
    except Exception:
        return 0.0


def _auc_bar(auc: float, width: int = 20) -> Text:
    filled = int(round(auc * width))
    bar = "█" * filled + "░" * (width - filled)
    if auc >= 0.88:
        color = "bold green"
    elif auc >= 0.82:
        color = "yellow"
    else:
        color = "dim white"
    return Text(bar, style=color)


def build_table(rows: list[dict], title_suffix: str = "") -> Table:
    t = Table(
        title=f"[bold white]Model Benchmark Leaderboard{title_suffix}",
        box=box.ROUNDED, show_header=True, header_style="bold bright_blue",
        border_style="bright_blue", padding=(0, 1),
    )
    t.add_column("Rank", width=5, justify="center")
    t.add_column("Model", width=22)
    t.add_column("ROC-AUC", width=14, justify="right")
    t.add_column("Balanced Acc", width=14, justify="right")
    t.add_column("MCC", width=12, justify="right")
    t.add_column("AUC Visual", width=22)

    for i, row in enumerate(rows):
        medal = MEDAL.get(i, f"  {i+1}.")
        model = row["Model"]
        auc_str = row.get("roc_auc", "—")
        bacc_str = row.get("balanced_accuracy", "—")
        mcc_str = row.get("mcc", "—")
        auc_val = _extract_mean(auc_str)
        style = MODEL_STYLES.get(model, "white")
        t.add_row(
            medal,
            Text(model, style=style),
            Text(auc_str, style="bold" if i == 0 else ""),
            bacc_str,
            mcc_str,
            _auc_bar(auc_val),
        )
    return t


def main():
    console.clear()

    console.print(Panel.fit(
        "[bold white]Model Benchmark — GBM Biomarker Link Prediction[/bold white]\n"
        "[dim]10-fold stratified CV  ·  RGCN vs GCN vs GAT vs Baselines[/dim]",
        border_style="bright_blue", padding=(1, 4),
    ))
    time.sleep(1.0)

    # Load data
    bench_path = ROOT / "results" / "benchmark" / "benchmark_results.csv"
    df = pd.read_csv(bench_path)

    # Sort by mean ROC-AUC descending
    df["_auc_mean"] = df["roc_auc"].apply(_extract_mean)
    df = df.sort_values("_auc_mean", ascending=False).reset_index(drop=True)

    col_map = {c: c for c in df.columns}
    rows = df.to_dict("records")

    # Animated reveal: add one model at a time
    console.print("\n[dim]Evaluating models …[/dim]\n")
    time.sleep(0.5)

    revealed = []
    with Live(console=console, refresh_per_second=4) as live:
        for i, row in enumerate(rows):
            time.sleep(0.7)
            revealed.append(row)
            # Sort revealed list by AUC
            revealed_sorted = sorted(revealed, key=lambda r: _extract_mean(r.get("roc_auc", "0")), reverse=True)
            live.update(build_table(revealed_sorted, f"  [{i+1}/{len(rows)} models]"))

    time.sleep(0.8)

    # Final champion callout
    best = rows[0]
    best_auc = _extract_mean(best["roc_auc"])
    console.print()
    console.print(Panel(
        f"[bold green]🏆  Top model:[/bold green]  [bold cyan]{best['Model']}[/bold cyan]\n\n"
        f"  ROC-AUC : [bold green]{best['roc_auc']}[/bold green]\n"
        f"  Balanced Acc : {best['balanced_accuracy']}\n"
        f"  MCC      : {best['mcc']}\n\n"
        f"  [dim]10-fold CV · inductive edge masking · ceRNA heterogeneous graph[/dim]",
        title="[bold bright_blue]Champion",
        border_style="green", padding=(1, 3),
    ))


if __name__ == "__main__":
    main()
