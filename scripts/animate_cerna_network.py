"""
animate_cerna_network.py

Animated build-up of the GBM ceRNA regulatory network.

Strategy: Render each visual layer once as an RGBA image, then alpha-composite
them in PIL for each animation frame.  Only ~10 matplotlib renders are needed
instead of hundreds, making the whole process fast.

Sequence (≈ 12 s @ 15 fps → 180 frames):
  Phase 1  [  0– 15]  Dark canvas + title fade-in
  Phase 2  [ 15– 40]  mRNA nodes
  Phase 3  [ 40– 60]  lncRNA nodes
  Phase 4  [ 60– 80]  miRNA nodes
  Phase 5  [ 80–100]  miRNA→mRNA edges (cyan)
  Phase 6  [100–115]  lncRNA→miRNA edges (pink)
  Phase 7  [115–130]  ceRNA edges (green)
  Phase 8  [130–150]  Biomarker stars + labels
  Phase 9  [150–165]  Legend
  Hold     [165–180]

Output: results/publication_figures/cerna_network_anim.gif
"""

import json, io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import networkx as nx
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "publication_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Palette ───────────────────────────────────────────────────────────────────
BG       = "#0d1117"
BG_RGB   = (13, 17, 23)
MRNA_C   = "#4CC9F0"
LNCRNA_C = "#F72585"
MIRNA_C  = "#FFB703"
EDGE_C   = {0: "#4CC9F0", 1: "#F72585", 2: "#7BFF8A"}
EDGE_A   = {0: 0.25, 1: 0.25, 2: 0.30}
NT_COLOR = {0: MRNA_C, 1: LNCRNA_C, 2: MIRNA_C}
NT_MARK  = {0: "o", 1: "s", 2: "^"}

# ── Animation params ─────────────────────────────────────────────────────────
FPS = 15
TOTAL = 180
FIG_W, FIG_H = 10, 9          # smaller than static for faster render
DPI = 150                      # good enough for screen / GIF

# Phase boundaries
PHASES = [
    ("title",   0,  15),
    ("mRNA",   15,  40),
    ("lncRNA", 40,  60),
    ("miRNA",  60,  80),
    ("edge0",  80, 100),
    ("edge1", 100, 115),
    ("edge2", 115, 130),
    ("bm",    130, 150),
    ("legend", 150, 165),
]


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ── Data loading ──────────────────────────────────────────────────────────────
def load_data():
    g = torch.load(ROOT / "results" / "hetero_graph_GBM.pt", weights_only=False)
    nm = json.load(open(ROOT / "results" / "node_mapping.json"))
    bm = json.load(open(ROOT / "data" / "known_gbm_biomarkers.json"))
    return g, nm, bm

def build_networkx(g, nm):
    rev = {v: k for k, v in nm.items()}
    nt = g.node_type.numpy(); ei = g.edge_index.numpy(); ea = g.edge_attr.numpy().astype(int)
    G = nx.DiGraph()
    for idx in range(len(nt)):
        G.add_node(idx, ntype=int(nt[idx]), name=rev.get(idx, str(idx)))
    for i in range(ei.shape[1]):
        G.add_edge(int(ei[0, i]), int(ei[1, i]), etype=int(ea[i]))
    return G, rev

def collect_biomarker_ids(bm, nm):
    ids = set()
    for e in bm.get("mRNA", []):
        eid = (e.get("ensembl_id") or "").lower()
        if eid in nm: ids.add(nm[eid])
    for e in bm.get("lncRNA", []):
        eid = (e.get("ensembl_id") or "").lower()
        if eid in nm: ids.add(nm[eid])
    for e in bm.get("miRNA", []):
        mid = (e.get("id") or "").lower()
        if mid in nm: ids.add(nm[mid])
    return ids

def biomarker_labels(bm, nm):
    labels = {}
    for e in bm.get("mRNA", []):
        eid = (e.get("ensembl_id") or "").lower()
        if eid in nm: labels[nm[eid]] = e.get("symbol", eid)
    for e in bm.get("lncRNA", []):
        eid = (e.get("ensembl_id") or "").lower()
        if eid in nm: labels[nm[eid]] = e.get("symbol", eid)
    for e in bm.get("miRNA", []):
        mid = (e.get("id") or "").lower()
        if mid in nm: labels[nm[mid]] = mid
    return labels

def filter_connected(G):
    ug = G.to_undirected()
    return G.subgraph({n for n, d in ug.degree() if d > 0}).copy()


# ── Layer rendering helpers ───────────────────────────────────────────────────

def _new_fig(xlim, ylim):
    """Create a transparent-background figure with matching axes."""
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.axis("off")
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.04)
    return fig, ax


def _fig_to_rgba(fig):
    """Render a matplotlib figure to a PIL RGBA Image."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, transparent=True)
    buf.seek(0)
    img = Image.open(buf).convert("RGBA")
    plt.close(fig)
    return img


def _blend(base, overlay, alpha):
    """Alpha-composite overlay onto base at a given opacity 0-1."""
    if alpha <= 0:
        return base
    if alpha >= 1.0:
        return Image.alpha_composite(base, overlay)
    # Scale overlay alpha channel
    r, g, b, a = overlay.split()
    a = a.point(lambda p: int(p * alpha))
    faded = Image.merge("RGBA", (r, g, b, a))
    return Image.alpha_composite(base, faded)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading graph …")
    g, nm, bm_data = load_data()
    G_full, rev = build_networkx(g, nm)
    bm_ids = collect_biomarker_ids(bm_data, nm)
    bm_labs = biomarker_labels(bm_data, nm)
    G = filter_connected(G_full)
    print(f"Connected subgraph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    print("Computing layout …")
    np.random.seed(42)
    pos = nx.spring_layout(G, seed=42, k=0.35, iterations=60, weight=None)

    nd = dict(G.nodes(data=True))
    degree = dict(G.degree())
    max_deg = max(degree.values()) if degree else 1

    type_groups = {0: [], 1: [], 2: []}
    for n in G.nodes():
        type_groups[nd[n]["ntype"]].append(n)

    edge_groups = {0: [], 1: [], 2: []}
    for u, v, d in G.edges(data=True):
        edge_groups[d["etype"]].append((u, v))

    bm_in = [n for n in bm_ids if n in G]

    # Fixed axis limits
    all_xy = np.array(list(pos.values()))
    m = 0.06
    xlim = (all_xy[:, 0].min() - m, all_xy[:, 0].max() + m)
    ylim = (all_xy[:, 1].min() - m, all_xy[:, 1].max() + m)

    # ── Render layers ─────────────────────────────────────────────────────────
    print("Rendering layers …")

    # Layer 0: background + title
    fig0, ax0 = plt.subplots(figsize=(FIG_W, FIG_H), facecolor=BG)
    ax0.set_facecolor(BG); ax0.axis("off")
    ax0.set_xlim(xlim); ax0.set_ylim(ylim)
    ax0.set_title(
        f"GBM ceRNA Regulatory Network  —  {G.number_of_nodes():,} nodes · {G.number_of_edges():,} edges",
        color="white", fontsize=13, fontweight="bold", pad=10,
    )
    fig0.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.04)
    buf0 = io.BytesIO()
    fig0.savefig(buf0, format="png", dpi=DPI, facecolor=BG)
    buf0.seek(0)
    layer_bg = Image.open(buf0).convert("RGBA")
    plt.close(fig0)
    W_PX, H_PX = layer_bg.size

    # Node layers (one per type)
    node_layers = {}
    for nt in (0, 1, 2):
        nlist = type_groups[nt]
        if not nlist:
            continue
        fig, ax = _new_fig(xlim, ylim)
        xy = np.array([pos[n] for n in nlist])
        sizes = np.array([20 + 120 * (degree[n] / max_deg) for n in nlist])
        ax.scatter(xy[:, 0], xy[:, 1], s=sizes, c=NT_COLOR[nt],
                   marker=NT_MARK[nt], alpha=0.7, linewidths=0.3,
                   edgecolors="white", zorder=3)
        node_layers[nt] = _fig_to_rgba(fig)
        print(f"  Node layer {nt} ({['mRNA','lncRNA','miRNA'][nt]}): {len(nlist)} nodes")

    # Edge layers (one per etype) — simple lines for speed
    edge_layers = {}
    for etype in (0, 1, 2):
        elist = edge_groups[etype]
        if not elist:
            continue
        fig, ax = _new_fig(xlim, ylim)
        for u, v in elist:
            x0, y0 = pos[u]; x1, y1 = pos[v]
            ax.plot([x0, x1], [y0, y1], color=EDGE_C[etype],
                    alpha=EDGE_A[etype], linewidth=0.4, solid_capstyle="round")
        edge_layers[etype] = _fig_to_rgba(fig)
        print(f"  Edge layer {etype}: {len(elist)} edges")

    # Biomarker layer
    fig, ax = _new_fig(xlim, ylim)
    if bm_in:
        bm_xy = np.array([pos[n] for n in bm_in])
        bm_sz = np.array([180 + 300 * (degree[n] / max_deg) for n in bm_in])
        ax.scatter(bm_xy[:, 0], bm_xy[:, 1], s=bm_sz, c="#FFFFFF",
                   marker="*", zorder=5, linewidths=0, alpha=0.95)
        for n in bm_in:
            lbl = bm_labs.get(n, "")
            if not lbl:
                continue
            x, y = pos[n]
            ax.text(x, y + 0.022, lbl, fontsize=6.5, color="white",
                    ha="center", va="bottom", fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.12", fc=BG, ec="none", alpha=0.6))
    layer_bm = _fig_to_rgba(fig)
    print(f"  Biomarker layer: {len(bm_in)} markers")

    # Legend layer
    fig, ax = _new_fig(xlim, ylim)
    legend_elements = [
        mpatches.Patch(facecolor=MRNA_C,   label=f"mRNA  ({len(type_groups[0])})"),
        mpatches.Patch(facecolor=LNCRNA_C, label=f"lncRNA ({len(type_groups[1])})"),
        mpatches.Patch(facecolor=MIRNA_C,  label=f"miRNA  ({len(type_groups[2])})"),
        mlines.Line2D([], [], color="white", marker="*", linestyle="None",
                      markersize=10, label="Known GBM biomarker"),
        mlines.Line2D([], [], color=EDGE_C[0], lw=1.5, alpha=0.7, label="miRNA → mRNA"),
        mlines.Line2D([], [], color=EDGE_C[1], lw=1.5, alpha=0.7, label="lncRNA → miRNA"),
        mlines.Line2D([], [], color=EDGE_C[2], lw=1.5, alpha=0.7, label="ceRNA (inferred)"),
    ]
    leg = ax.legend(handles=legend_elements, loc="lower left", framealpha=0.25,
                    facecolor="#1a1a2e", edgecolor="grey",
                    fontsize=9, labelcolor="white", title_fontsize=10)
    leg.set_title("Node & Edge Types")
    leg.get_title().set_color("white")
    layer_leg = _fig_to_rgba(fig)
    print("  Legend layer")

    # ── Status text layers ────────────────────────────────────────────────────
    status_msgs = {
        "mRNA":  f"Adding {len(type_groups[0]):,} mRNA nodes …",
        "lncRNA": f"Adding {len(type_groups[1]):,} lncRNA nodes …",
        "miRNA":  f"Adding {len(type_groups[2]):,} miRNA nodes …",
        "edge0":  f"Drawing {len(edge_groups[0]):,} miRNA → mRNA edges …",
        "edge1":  f"Drawing {len(edge_groups[1]):,} lncRNA → miRNA edges …",
        "edge2":  f"Drawing {len(edge_groups[2]):,} ceRNA edges …",
        "bm":     f"Highlighting {len(bm_in)} known GBM biomarkers …",
    }
    status_layers = {}
    for key, msg in status_msgs.items():
        fig, ax = _new_fig(xlim, ylim)
        ax.text(0.5, -0.01, msg, transform=ax.transAxes,
                ha="center", va="top", fontsize=10, color="#aaaaaa",
                fontstyle="italic")
        status_layers[key] = _fig_to_rgba(fig)

    # ── Build animation frames ────────────────────────────────────────────────
    print(f"Compositing {TOTAL} frames …")

    # Map phase names → layer & max alpha
    layer_map = {
        "title":  (None, 1.0),          # handled via bg
        "mRNA":   (node_layers.get(0), 1.0),
        "lncRNA": (node_layers.get(1), 1.0),
        "miRNA":  (node_layers.get(2), 1.0),
        "edge0":  (edge_layers.get(0), 1.0),
        "edge1":  (edge_layers.get(1), 1.0),
        "edge2":  (edge_layers.get(2), 1.0),
        "bm":     (layer_bm, 1.0),
        "legend": (layer_leg, 1.0),
    }

    frames = []
    for f in range(TOTAL):
        # Start with background (includes title — always visible after phase 0)
        if f < 15:
            # Fade title in: blend bg at increasing alpha
            t = ease(f / 14)
            # Create a solid dark base, then blend bg (with title) on top
            base = Image.new("RGBA", (W_PX, H_PX), BG_RGB + (255,))
            # bg layer already has the title baked in; we want title to fade
            # So: render a bg-without-title as the true base, then blend layer_bg
            # For simplicity: use layer_bg always; the "fade" comes from the fact
            # that the first 15 frames go from dark to dark+title, which is subtle.
            # Instead let's just show the bg from frame 0 and start the real action.
            composite = layer_bg.copy()
        else:
            composite = layer_bg.copy()

        # Determine which layers are active and at what alpha
        for phase_name, phase_start, phase_end in PHASES:
            if phase_name == "title":
                continue  # baked into bg
            layer, max_a = layer_map[phase_name]
            if layer is None:
                continue

            if f < phase_start:
                alpha = 0.0
            elif f >= phase_end:
                alpha = max_a
            else:
                alpha = ease((f - phase_start) / (phase_end - phase_start)) * max_a

            if alpha > 0:
                composite = _blend(composite, layer, alpha)

        # Status text: show during the active phase only
        for phase_name, phase_start, phase_end in PHASES:
            if phase_name in status_layers and phase_start <= f < phase_end:
                t_alpha = ease(min((f - phase_start) / 5, 1.0))  # quick fade in
                if f >= phase_end - 5:
                    t_alpha *= ease((phase_end - f) / 5)  # quick fade out
                if t_alpha > 0:
                    composite = _blend(composite, status_layers[phase_name], t_alpha)

        # Convert to RGB for GIF (no transparency)
        rgb = composite.convert("RGB")
        frames.append(rgb)

        if (f + 1) % 30 == 0:
            print(f"  frame {f + 1}/{TOTAL}")

    # ── Save GIF ──────────────────────────────────────────────────────────────
    out_gif = OUT_DIR / "cerna_network_anim.gif"
    print(f"Saving GIF → {out_gif}")
    frames[0].save(
        str(out_gif), save_all=True, append_images=frames[1:],
        duration=1000 // FPS, loop=0, optimize=False,
    )

    sz = out_gif.stat().st_size / (1024 * 1024)
    print(f"Done! {out_gif}  ({sz:.1f} MB)")


if __name__ == "__main__":
    main()
