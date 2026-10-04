"""
action_live_training.py  –  VIDEO ACTION SHOT #3

Loads the pre-built ceRNA graph and runs a compact 30-epoch RGCN training
demo with a live rich progress display showing loss and AUC per epoch.
Designed purely as a visual action shot — uses the real model and data.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rich import box
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import RGCN_LinkPredictor

console = Console()

EPOCHS = 40
LR = 1e-3
HIDDEN = 64
OUT = 32
SEED = 42


def _neg_sample(pos_edges: torch.Tensor, num_nodes: int, n: int) -> torch.Tensor:
    rng = np.random.default_rng(SEED)
    rows = rng.integers(0, num_nodes, n)
    cols = rng.integers(0, num_nodes, n)
    return torch.tensor(np.stack([rows, cols], axis=0), dtype=torch.long)


def _auc_bar(auc: float, width: int = 18) -> Text:
    filled = int(round(auc * width))
    bar = "█" * filled + "░" * (width - filled)
    if auc >= 0.85:
        c = "bold green"
    elif auc >= 0.70:
        c = "yellow"
    else:
        c = "dim red"
    return Text(f"[{bar}] {auc:.4f}", style=c)


def _loss_bar(loss: float, max_loss: float = 1.5, width: int = 14) -> Text:
    ratio = min(loss / max_loss, 1.0)
    filled = int(round(ratio * width))
    bar = "█" * filled + "░" * (width - filled)
    c = "bold red" if ratio > 0.6 else ("yellow" if ratio > 0.3 else "green")
    return Text(f"[{bar}] {loss:.4f}", style=c)


def build_history_table(history: list[dict]) -> Table:
    t = Table(box=box.SIMPLE_HEAVY, header_style="bold bright_blue",
              border_style="dim", show_header=True, padding=(0, 1))
    t.add_column("Epoch", width=7, justify="right")
    t.add_column("Train Loss", width=24)
    t.add_column("Val AUC", width=26)
    t.add_column("Status", width=10)

    # Show last 12 rows to fit screen
    for row in history[-12:]:
        status = "[bold green]★ BEST[/bold green]" if row.get("best") else ""
        t.add_row(
            str(row["epoch"]),
            _loss_bar(row["train_loss"]),
            _auc_bar(row["val_auc"]),
            status,
        )
    return t


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    console.clear()
    time.sleep(0.6)
    console.print(Panel.fit(
        "[bold white]RGCN Training — GBM ceRNA Link Prediction[/bold white]\n"
        "[dim]2-layer RGCN · 3 relation types · 10-dim features · SGD + BCE loss[/dim]",
        border_style="bright_blue", padding=(1, 4),
    ))
    time.sleep(1.5)

    # ── Load graph ────────────────────────────────────────────────────────────
    with console.status("[bold cyan]Loading ceRNA graph …[/bold cyan]"):
        g = torch.load(ROOT / "results" / "hetero_graph_GBM.pt", weights_only=False)
        time.sleep(1.2)

    x = g.x.float()
    edge_index = g.edge_index
    edge_attr = g.edge_attr.long() if g.edge_attr is not None else torch.zeros(edge_index.shape[1], dtype=torch.long)
    num_nodes = x.shape[0]
    num_edges = edge_index.shape[1]

    # Train/val split on edges
    edge_np = edge_index.T.numpy()
    idx = np.arange(num_edges)
    tr_idx, val_idx = train_test_split(idx, test_size=0.2, random_state=SEED)

    train_pos = edge_index[:, tr_idx]
    val_pos = edge_index[:, val_idx]
    train_ea = edge_attr[tr_idx]

    train_neg = _neg_sample(train_pos, num_nodes, len(tr_idx))
    val_neg = _neg_sample(val_pos, num_nodes, len(val_idx))

    console.print(f"  [dim]Nodes:[/dim] [cyan]{num_nodes:,}[/cyan]  "
                  f"[dim]Train edges:[/dim] [yellow]{len(tr_idx):,}[/yellow]  "
                  f"[dim]Val edges:[/dim] [magenta]{len(val_idx):,}[/magenta]")
    time.sleep(1.2)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = RGCN_LinkPredictor(
        num_nodes=num_nodes, in_channels=x.shape[1],
        hidden_channels=HIDDEN, out_channels=OUT, num_relations=3,
    )
    optimiser = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    total_params = sum(p.numel() for p in model.parameters())
    console.print(f"  [dim]Model:[/dim] RGCN_LinkPredictor  "
                  f"[dim]Params:[/dim] [magenta]{total_params:,}[/magenta]  "
                  f"[dim]Hidden:[/dim] {HIDDEN}  [dim]Out:[/dim] {OUT}")
    time.sleep(1.5)
    console.print()

    # ── Training loop ─────────────────────────────────────────────────────────
    history: list[dict] = []
    best_auc = 0.0
    best_epoch = 0

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]Training[/bold cyan]"),
        BarColumn(bar_width=30),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("[dim]AUC:[/dim] [bold green]{task.fields[auc]:.4f}[/bold green]"),
        console=console,
        transient=False,
    )
    task = progress.add_task("train", total=EPOCHS, auc=0.0)

    with Live(console=console, refresh_per_second=8) as live:
        for epoch in range(1, EPOCHS + 1):
            # ── Train ──────────────────────────────────────────────────────
            model.train()
            optimiser.zero_grad()

            pos_scores = model(x, train_pos, train_ea, train_pos)
            neg_scores = model(x, train_pos, train_ea, train_neg)
            labels = torch.cat([torch.ones(pos_scores.shape[0]),
                                 torch.zeros(neg_scores.shape[0])])
            scores = torch.cat([pos_scores, neg_scores])
            loss = F.binary_cross_entropy_with_logits(scores, labels)
            loss.backward()
            optimiser.step()

            # ── Val ────────────────────────────────────────────────────────
            model.eval()
            with torch.no_grad():
                vp = model(x, train_pos, train_ea, val_pos).sigmoid().numpy()
                vn = model(x, train_pos, train_ea, val_neg).sigmoid().numpy()
            y_true = np.concatenate([np.ones(len(vp)), np.zeros(len(vn))])
            y_score = np.concatenate([vp, vn])
            try:
                val_auc = roc_auc_score(y_true, y_score)
            except Exception:
                val_auc = 0.0

            is_best = val_auc > best_auc
            if is_best:
                best_auc = val_auc
                best_epoch = epoch

            history.append({
                "epoch": epoch,
                "train_loss": float(loss.item()),
                "val_auc": val_auc,
                "best": is_best,
            })

            progress.update(task, advance=1, auc=val_auc)

            # Update live display
            panel = Panel(
                build_history_table(history),
                title=f"[bold bright_blue]Epoch {epoch}/{EPOCHS}  •  Best AUC: [bold green]{best_auc:.4f}[/bold green] (epoch {best_epoch})",
                border_style="bright_blue",
                padding=(0, 1),
            )
            prog_panel = Panel(progress, border_style="dim", padding=(0, 1))

            layout = Layout()
            layout.split_column(
                Layout(prog_panel, name="prog", size=3),
                Layout(panel, name="history"),
            )
            live.update(layout)
            # Deliberate per-epoch delay so rows appear one at a time
            time.sleep(0.45)

    time.sleep(0.8)
    console.print()
    console.print(Panel(
        f"[bold green]Training complete![/bold green]\n\n"
        f"  Epochs    : {EPOCHS}\n"
        f"  Best AUC  : [bold green]{best_auc:.4f}[/bold green]  (epoch {best_epoch})\n"
        f"  Final Loss: {history[-1]['train_loss']:.4f}\n\n"
        f"  [dim]Model: RGCN_LinkPredictor  ·  ceRNA graph  ·  TCGA-GBM features[/dim]",
        title="[bold bright_blue]Results",
        border_style="green", padding=(1, 3),
    ))


if __name__ == "__main__":
    main()
