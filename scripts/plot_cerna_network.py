"""
plot_cerna_network.py

Publication-quality NetworkX visualisation of the GBM ceRNA graph.
- Nodes coloured and shaped by type (mRNA / lncRNA / miRNA)
- Node size proportional to degree
- Known GBM biomarkers highlighted with a star glyph + label
- Edges coloured by relation type (miRNA→mRNA / lncRNA→miRNA / ceRNA)
- Dark background for visual impact
- Saves PNG (300 dpi) and PDF

Output: results/publication_figures/cerna_network_graph.png / .pdf
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import networkx as nx
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "publication_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Colours ───────────────────────────────────────────────────────────────────
BG_COLOR    = "#0d1117"
MRNA_COLOR   = "#4CC9F0"   # bright cyan
LNCRNA_COLOR = "#F72585"   # hot pink
MIRNA_COLOR  = "#FFB703"   # amber
BIOMARKER_COLOR = "#FFFFFF" # white star
EDGE_COLORS  = {
    0: "#4CC9F0",   # miRNA → mRNA  (cyan, dim)
    1: "#F72585",   # lncRNA → miRNA (pink, dim)
    2: "#7BFF8A",   # ceRNA inferred (green)
}
EDGE_ALPHA = {0: 0.25, 1: 0.25, 2: 0.30}

NODE_TYPE_COLORS  = {0: MRNA_COLOR, 1: LNCRNA_COLOR, 2: MIRNA_COLOR}
NODE_TYPE_LABELS  = {0: "mRNA", 1: "lncRNA", 2: "miRNA"}
NODE_TYPE_MARKERS = {0: "o", 1: "s", 2: "^"}


def load_data():
    g = torch.load(ROOT / "results" / "hetero_graph_GBM.pt", weights_only=False)
    node_mapping = json.load(open(ROOT / "results" / "node_mapping.json"))
    biomarkers   = json.load(open(ROOT / "data" / "known_gbm_biomarkers.json"))
    return g, node_mapping, biomarkers


def build_networkx(g, node_mapping):
    rev = {v: k for k, v in node_mapping.items()}
    node_types = g.node_type.numpy()
    edge_index  = g.edge_index.numpy()
    edge_attr   = g.edge_attr.numpy().astype(int)

    G = nx.DiGraph()

    for idx in range(len(node_types)):
        G.add_node(idx, ntype=int(node_types[idx]), name=rev.get(idx, str(idx)))

    for i in range(edge_index.shape[1]):
        src, dst = int(edge_index[0, i]), int(edge_index[1, i])
        G.add_edge(src, dst, etype=int(edge_attr[i]))

    return G, rev


def collect_biomarker_ids(biomarkers, node_mapping):
    """Return set of node indices that are known GBM biomarkers."""
    bm_ids = set()
    for entry in biomarkers.get("mRNA", []):
        eid = (entry.get("ensembl_id") or "").lower()
        if eid in node_mapping:
            bm_ids.add(node_mapping[eid])
    for entry in biomarkers.get("lncRNA", []):
        eid = (entry.get("ensembl_id") or "").lower()
        if eid in node_mapping:
            bm_ids.add(node_mapping[eid])
    for entry in biomarkers.get("miRNA", []):
        mid = (entry.get("id") or "").lower()
        if mid in node_mapping:
            bm_ids.add(node_mapping[mid])
    return bm_ids


def biomarker_labels(biomarkers, node_mapping):
    """Return {node_idx: display_name} for annotated biomarkers."""
    labels = {}
    for entry in biomarkers.get("mRNA", []):
        eid = (entry.get("ensembl_id") or "").lower()
        if eid in node_mapping:
            labels[node_mapping[eid]] = entry.get("symbol", eid)
    for entry in biomarkers.get("lncRNA", []):
        eid = (entry.get("ensembl_id") or "").lower()
        if eid in node_mapping:
            labels[node_mapping[eid]] = entry.get("symbol", eid)
    for entry in biomarkers.get("miRNA", []):
        mid = (entry.get("id") or "").lower()
        if mid in node_mapping:
            labels[node_mapping[mid]] = mid
    return labels


def filter_to_connected(G):
    """Keep only nodes with at least one edge (undirected sense)."""
    undirected = G.to_undirected()
    connected = {n for n, d in undirected.degree() if d > 0}
    return G.subgraph(connected).copy()


def main():
    print("Loading graph …")
    g, node_mapping, biomarkers = load_data()
    G_full, rev = build_networkx(g, node_mapping)

    bm_ids    = collect_biomarker_ids(biomarkers, node_mapping)
    bm_labels = biomarker_labels(biomarkers, node_mapping)

    print(f"Full graph: {G_full.number_of_nodes()} nodes, {G_full.number_of_edges()} edges")
    print(f"Known biomarkers in graph: {len(bm_ids)}")

    # ── Subgraph: connected nodes only ───────────────────────────────────────
    G = filter_to_connected(G_full)
    print(f"Connected subgraph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    nodes = list(G.nodes())
    node_data = dict(G.nodes(data=True))

    # ── Layout ─────────────────────────────────────────────────────────────────
    print("Computing layout (spring) …")
    np.random.seed(42)
    # Seed with degree-weighted positions for nicer spread
    pos = nx.spring_layout(G, seed=42, k=0.35, iterations=60, weight=None)

    # ── Node visuals ───────────────────────────────────────────────────────────
    degree = dict(G.degree())
    max_deg = max(degree.values()) if degree else 1

    # Separate nodes by type for vectorised scatter
    type_groups = {0: [], 1: [], 2: []}
    for n in nodes:
        nt = node_data[n]["ntype"]
        type_groups[nt].append(n)

    # ── Figure ─────────────────────────────────────────────────────────────────
    print("Rendering …")
    fig, ax = plt.subplots(figsize=(16, 14), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.axis("off")

    # ── Draw edges by type ─────────────────────────────────────────────────────
    for etype, color in EDGE_COLORS.items():
        edge_list = [(u, v) for u, v, d in G.edges(data=True) if d["etype"] == etype]
        if not edge_list:
            continue
        nx.draw_networkx_edges(
            G, pos, edgelist=edge_list, ax=ax,
            edge_color=color, alpha=EDGE_ALPHA[etype],
            width=0.6, arrows=True,
            arrowstyle="-|>", arrowsize=6,
            connectionstyle="arc3,rad=0.05",
            min_source_margin=4, min_target_margin=4,
        )

    # ── Draw nodes by type ─────────────────────────────────────────────────────
    for ntype, nlist in type_groups.items():
        if not nlist:
            continue
        color  = NODE_TYPE_COLORS[ntype]
        marker = NODE_TYPE_MARKERS[ntype]
        xy     = np.array([pos[n] for n in nlist])
        sizes  = np.array([20 + 120 * (degree[n] / max_deg) for n in nlist])

        # Dim non-biomarker nodes slightly
        is_bm  = np.array([n in bm_ids for n in nlist])
        alpha_arr = np.where(is_bm, 1.0, 0.65)

        # Draw all at once (single alpha since scatter doesn't take per-point)
        ax.scatter(xy[:, 0], xy[:, 1], s=sizes, c=color,
                   marker=marker, alpha=0.7, linewidths=0.3,
                   edgecolors="white", zorder=3, label=NODE_TYPE_LABELS[ntype])

    # ── Highlight biomarkers with star overlay ─────────────────────────────────
    bm_in_subgraph = [n for n in bm_ids if n in G]
    if bm_in_subgraph:
        bm_xy = np.array([pos[n] for n in bm_in_subgraph])
        bm_sizes = np.array([180 + 300 * (degree[n] / max_deg) for n in bm_in_subgraph])
        ax.scatter(bm_xy[:, 0], bm_xy[:, 1], s=bm_sizes, c=BIOMARKER_COLOR,
                   marker="*", zorder=5, linewidths=0, alpha=0.95)

        # Labels for biomarkers
        label_map = {n: bm_labels.get(n, "") for n in bm_in_subgraph}
        for n, lbl in label_map.items():
            if not lbl:
                continue
            x, y = pos[n]
            ax.text(x, y + 0.022, lbl, fontsize=7.5, color="white",
                    ha="center", va="bottom", fontweight="bold",
                    zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc=BG_COLOR,
                              ec="none", alpha=0.6))

    # ── Legend ─────────────────────────────────────────────────────────────────
    legend_elements = [
        mpatches.Patch(facecolor=MRNA_COLOR,   label=f"mRNA  ({len(type_groups[0])})"),
        mpatches.Patch(facecolor=LNCRNA_COLOR, label=f"lncRNA ({len(type_groups[1])})"),
        mpatches.Patch(facecolor=MIRNA_COLOR,  label=f"miRNA  ({len(type_groups[2])})"),
        mlines.Line2D([], [], color="white", marker="*", linestyle="None",
                      markersize=10, label="Known GBM biomarker"),
        mlines.Line2D([], [], color=EDGE_COLORS[0], lw=1.5, alpha=0.7,
                      label="miRNA → mRNA"),
        mlines.Line2D([], [], color=EDGE_COLORS[1], lw=1.5, alpha=0.7,
                      label="lncRNA → miRNA"),
        mlines.Line2D([], [], color=EDGE_COLORS[2], lw=1.5, alpha=0.7,
                      label="ceRNA (inferred)"),
    ]
    leg = ax.legend(handles=legend_elements, loc="lower left", framealpha=0.25,
                    facecolor="#1a1a2e", edgecolor="grey",
                    fontsize=10, labelcolor="white", title_fontsize=11)
    leg.set_title("Node & Edge Types")
    leg.get_title().set_color("white")

    # ── Title ──────────────────────────────────────────────────────────────────
    ax.set_title(
        f"GBM ceRNA Regulatory Network  —  {G.number_of_nodes():,} nodes · {G.number_of_edges():,} edges",
        color="white", fontsize=15, fontweight="bold", pad=12,
    )

    fig.tight_layout(pad=1.5)

    out_png = OUT_DIR / "cerna_network_graph.png"
    out_pdf = OUT_DIR / "cerna_network_graph.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor=BG_COLOR)
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)

    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
