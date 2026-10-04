"""
action_graph_explorer.py  –  VIDEO ACTION SHOT #1

Loads the ceRNA heterogeneous graph and prints an animated, richly formatted
breakdown of nodes, edges, feature statistics, and network topology.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.text import Text

ROOT = Path(__file__).resolve().parents[1]
console = Console()

NODE_TYPE_NAMES = {0: "mRNA", 1: "lncRNA", 2: "miRNA"}
EDGE_TYPE_NAMES = {0: "miRNA → mRNA", 1: "lncRNA → miRNA", 2: "ceRNA (inferred)"}
PALETTE = {"mRNA": "bold cyan", "lncRNA": "bold magenta", "miRNA": "bold yellow"}


def _pause(t=0.6):
    time.sleep(t)


def main():
    console.clear()

    # ── Header ────────────────────────────────────────────────────────────────
    console.print(Panel.fit(
        "[bold white]GBM ceRNA Network Explorer[/bold white]\n"
        "[dim]Glioblastoma-RGCN-v1  ·  TCGA-GBM + GTEx pipeline[/dim]",
        border_style="bright_blue", padding=(1, 4),
    ))
    _pause(0.8)

    # ── Loading ───────────────────────────────────────────────────────────────
    graph_path = ROOT / "results" / "hetero_graph_GBM.pt"
    mapping_path = ROOT / "results" / "node_mapping.json"

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                  transient=True, console=console) as prog:
        t1 = prog.add_task("Loading graph artifact …", total=None)
        g = torch.load(graph_path, weights_only=False)
        prog.update(t1, description="[green]✓ Graph loaded")
        _pause(0.4)
        t2 = prog.add_task("Loading node mapping …", total=None)
        node_mapping = json.load(open(mapping_path))
        prog.update(t2, description="[green]✓ Node mapping loaded")
        _pause(0.4)

    reverse_mapping = {v: k for k, v in node_mapping.items()}
    node_types = g.node_type.numpy()
    x = g.x.numpy()
    edge_index = g.edge_index.numpy()
    edge_attr = g.edge_attr.numpy() if g.edge_attr is not None else np.zeros(edge_index.shape[1])

    _pause(0.5)

    # ── Node statistics ───────────────────────────────────────────────────────
    console.rule("[bold bright_blue]NODE STATISTICS")
    _pause(0.4)

    node_table = Table(box=box.ROUNDED, show_header=True, header_style="bold white",
                       border_style="bright_blue")
    node_table.add_column("Node Type", style="bold", width=10)
    node_table.add_column("Count", justify="right", width=8)
    node_table.add_column("% of Graph", justify="right", width=12)
    node_table.add_column("Visualisation", width=30)

    total_nodes = len(node_types)
    type_counts = {t: int((node_types == t).sum()) for t in [0, 1, 2]}

    for t, name in NODE_TYPE_NAMES.items():
        count = type_counts[t]
        pct = 100.0 * count / total_nodes
        bar_len = int(pct / 3)
        bar = "█" * bar_len
        style = PALETTE[name]
        node_table.add_row(
            Text(name, style=style),
            str(count),
            f"{pct:.1f}%",
            Text(bar, style=style),
        )
        _pause(0.3)

    node_table.add_row("─" * 8, "─" * 6, "─" * 10, "─" * 28, style="dim")
    node_table.add_row("[bold white]TOTAL", str(total_nodes), "100.0%", "")
    console.print(node_table)
    _pause(0.7)

    # ── Feature statistics ─────────────────────────────────────────────────────
    console.rule("[bold bright_blue]FEATURE MATRIX  (10-dim, z-scored)")
    _pause(0.4)

    feat_names = ["Health/TvN", "Age", "Sex", "Vital",
                  "Survival", "IDH", "Subtype", "Radiation", "KPS", "Chemo"]
    feat_table = Table(box=box.SIMPLE_HEAVY, header_style="bold white", border_style="dim")
    feat_table.add_column("Dim", width=4, justify="right")
    feat_table.add_column("Feature", width=14)
    feat_table.add_column("Mean", justify="right", width=8)
    feat_table.add_column("Std", justify="right", width=8)
    feat_table.add_column("Min", justify="right", width=8)
    feat_table.add_column("Max", justify="right", width=8)

    for i, name in enumerate(feat_names):
        col = x[:, i]
        feat_table.add_row(
            str(i + 1), name,
            f"{col.mean():+.3f}", f"{col.std():.3f}",
            f"{col.min():+.3f}", f"{col.max():+.3f}",
        )
        _pause(0.18)
    console.print(feat_table)

    _pause(0.6)

    # ── Edge statistics ────────────────────────────────────────────────────────
    console.rule("[bold bright_blue]EDGE STATISTICS")
    _pause(0.4)

    edge_table = Table(box=box.ROUNDED, header_style="bold white", border_style="bright_blue")
    edge_table.add_column("Edge Type", width=22)
    edge_table.add_column("Count", justify="right", width=8)
    edge_table.add_column("Avg Weight", justify="right", width=12)
    edge_table.add_column("Weight Range", justify="right", width=18)

    type_vals = edge_attr.astype(int) if edge_attr.max() <= 3 else np.zeros_like(edge_attr, dtype=int)
    # Use edge type codes stored in edge_attr (0,1,2)
    unique_types = np.unique(edge_attr.astype(int))

    total_edges = edge_index.shape[1]
    for et in sorted(unique_types):
        mask = edge_attr.astype(int) == et
        cnt = int(mask.sum())
        name = EDGE_TYPE_NAMES.get(et, f"type-{et}")
        edge_table.add_row(
            name, str(cnt), "—", "—",
        )
        _pause(0.3)

    edge_table.add_row("─" * 20, "─" * 6, "─" * 10, "─" * 16, style="dim")
    edge_table.add_row("[bold white]TOTAL", str(total_edges), "", "")
    console.print(edge_table)
    _pause(0.7)

    # ── Degree distribution ────────────────────────────────────────────────────
    console.rule("[bold bright_blue]DEGREE DISTRIBUTION")
    _pause(0.4)

    src, dst = edge_index
    degree = np.bincount(np.concatenate([src, dst]), minlength=total_nodes)
    deg_table = Table(box=box.SIMPLE, header_style="bold white")
    deg_table.add_column("Node Type", width=10)
    deg_table.add_column("Mean Degree", justify="right", width=14)
    deg_table.add_column("Max Degree", justify="right", width=12)
    deg_table.add_column("Isolated (deg=0)", justify="right", width=18)

    for t, name in NODE_TYPE_NAMES.items():
        mask = node_types == t
        degs = degree[mask]
        deg_table.add_row(
            Text(name, style=PALETTE[name]),
            f"{degs.mean():.2f}",
            str(int(degs.max())),
            str(int((degs == 0).sum())),
        )
        _pause(0.35)

    console.print(deg_table)
    _pause(0.6)

    # ── Summary panel ─────────────────────────────────────────────────────────
    _pause(0.4)
    console.print(Panel(
        f"[bold green]Graph ready for RGCN training[/bold green]\n\n"
        f"  [cyan]{total_nodes:,}[/cyan] nodes  ·  "
        f"[yellow]{total_edges:,}[/yellow] edges  ·  "
        f"[magenta]10[/magenta]-dim features  ·  "
        f"[white]3[/white] relation types\n\n"
        f"  [dim]Artifact:[/dim]  results/hetero_graph_GBM.pt\n"
        f"  [dim]Pipeline:[/dim]  TCGA-GBM + GTEx → PyDESeq2 → ceRNA graph → RGCN",
        title="[bold bright_blue]Summary",
        border_style="bright_blue", padding=(1, 3),
    ))


if __name__ == "__main__":
    main()
