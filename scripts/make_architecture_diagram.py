"""Draw the architecture diagram: docs/images/architecture.png and architecture.svg (no external icon files needed).

  python scripts/make_architecture_diagram.py
"""
from __future__ import annotations

import math
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge

plt.rcParams["svg.fonttype"] = "path"          # text becomes outlines: the SVG looks the same on every computer
W, H = 194, 104
LANES = [  # (name, y0, y1, tint, accent)
    ("PEOPLE", 83, 99, "#FFF3C9", "#D49A00"),
    ("SERVING", 60, 80, "#FFE3D0", "#E4700F"),
    ("SEARCH\nAND MODELS", 37, 57, "#DCEAF9", "#2B6CB0"),
    ("DATA AND\nTRAINING", 14, 34, "#DDF1E0", "#2F8A44"),
    ("OPS AND\nSECURITY", 0.5, 11, "#EBE0F6", "#7440A6"),
]
ACCENT = {name.replace("\n", " "): acc for name, _, _, _, acc in LANES}
INK, MUTED, LINE = "#1B1F24", "#58626D", "#3C4650"
ICON_Z = 7


def icon(ax, kind, x, y, c):
    """Simple 6x6 icon with its lower-left corner at (x, y); drawn above the node box."""
    before = set(ax.get_children())
    if kind == "person":
        ax.add_patch(Circle((x + 3, y + 4.4), 1.3, color=c))
        ax.add_patch(Wedge((x + 3, y + 0.6), 2.6, 0, 180, color=c))
    elif kind == "notebook":
        ax.add_patch(Rectangle((x + 0.8, y), 4.4, 6, fc="white", ec=c, lw=1.2))
        for k in range(4):
            ax.plot([x + 1.6, x + 4.4], [y + 1 + k * 1.2] * 2, color=c, lw=0.9)
    elif kind == "web":
        ax.add_patch(Rectangle((x, y + 0.5), 6, 5, fc="white", ec=c, lw=1.2))
        ax.add_patch(Rectangle((x, y + 4.5), 6, 1, color=c))
        ax.add_patch(Rectangle((x + 1, y + 1.3), 4, 2.4, fc=c, alpha=0.35, ec="none"))
    elif kind == "gateway":
        ax.add_patch(FancyBboxPatch((x + 0.3, y + 0.3), 5.4, 5.4, boxstyle="round,pad=0,rounding_size=1", fc="white", ec=c, lw=1.2))
        ax.annotate("", xy=(x + 4.6, y + 3), xytext=(x + 1.2, y + 3), arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.3})
    elif kind == "lambda":
        ax.add_patch(Circle((x + 3, y + 3), 2.9, fc=c, ec="none"))
        ax.text(x + 3, y + 3, "λ", color="white", ha="center", va="center", fontsize=13, fontweight="bold")
    elif kind == "agent":
        ax.add_patch(FancyBboxPatch((x + 0.4, y + 0.4), 5.2, 4.2, boxstyle="round,pad=0,rounding_size=1", fc="white", ec=c, lw=1.2))
        ax.add_patch(Circle((x + 2.1, y + 2.6), 0.6, color=c))
        ax.add_patch(Circle((x + 3.9, y + 2.6), 0.6, color=c))
        ax.plot([x + 3, x + 3], [y + 4.6, y + 5.5], color=c, lw=1.2)
        ax.add_patch(Circle((x + 3, y + 5.6), 0.4, color=c))
    elif kind == "search":
        ax.add_patch(Circle((x + 2.4, y + 3.6), 2, fc="white", ec=c, lw=1.4))
        ax.plot([x + 3.9, x + 5.6], [y + 2.1, y + 0.4], color=c, lw=2)
    elif kind == "db":
        ax.add_patch(Rectangle((x + 0.6, y + 1.2), 4.8, 3.6, fc="white", ec="none"))
        ax.add_patch(Ellipse((x + 3, y + 1.2), 4.8, 1.6, fc="white", ec=c, lw=1.2))
        ax.add_patch(Rectangle((x + 0.6, y + 1.3), 4.8, 3.5, fc="white", ec="none"))
        ax.plot([x + 0.6, x + 0.6], [y + 1.2, y + 4.8], color=c, lw=1.2)
        ax.plot([x + 5.4, x + 5.4], [y + 1.2, y + 4.8], color=c, lw=1.2)
        ax.add_patch(Ellipse((x + 3, y + 4.8), 4.8, 1.6, fc="white", ec=c, lw=1.2))
    elif kind == "model":
        pts = [(x + 1, y + 1), (x + 1, y + 5), (x + 3, y + 3), (x + 5, y + 1), (x + 5, y + 5)]
        for a, b in [(0, 2), (1, 2), (2, 3), (2, 4)]:
            ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=c, lw=1)
        for px, py in pts:
            ax.add_patch(Circle((px, py), 0.85, fc=c, ec="none"))
    elif kind == "gear":
        ax.add_patch(Circle((x + 3, y + 3), 2.0, fc="white", ec=c, lw=2.2))
        ax.add_patch(Circle((x + 3, y + 3), 0.8, fc=c, ec="none"))
        for ang in range(0, 360, 45):
            ax.plot([x + 3 + 2.0 * math.cos(math.radians(ang)), x + 3 + 2.9 * math.cos(math.radians(ang))],
                    [y + 3 + 2.0 * math.sin(math.radians(ang)), y + 3 + 2.9 * math.sin(math.radians(ang))], color=c, lw=2.2)
    elif kind == "chart":
        for k, hgt in enumerate([2, 4, 3, 5.4]):
            ax.add_patch(Rectangle((x + 0.3 + k * 1.4, y), 1.1, hgt, fc=c, ec="none"))
    elif kind == "shield":
        ax.add_patch(Polygon([(x + 0.6, y + 5.4), (x + 5.4, y + 5.4), (x + 5.4, y + 2.6), (x + 3, y), (x + 0.6, y + 2.6)], fc="white", ec=c, lw=1.4))
        ax.plot([x + 1.7, x + 2.8, x + 4.4], [y + 3, y + 2, y + 4], color=c, lw=1.4)
    elif kind == "layers":
        for k in range(3):
            ax.add_patch(Polygon([(x + 0.3, y + 1.2 + k * 1.5), (x + 3, y + 2.5 + k * 1.5), (x + 5.7, y + 1.2 + k * 1.5), (x + 3, y - 0.1 + k * 1.5)],
                                 fc="white", ec=c, lw=1.1))
    elif kind == "dataset":
        ax.add_patch(Rectangle((x + 0.3, y + 0.3), 5.4, 5.4, fc="white", ec=c, lw=1.2))
        for k in (1, 2):
            ax.plot([x + 0.3, x + 5.7], [y + 0.3 + k * 1.8] * 2, color=c, lw=0.9)
            ax.plot([x + 0.3 + k * 1.8] * 2, [y + 0.3, y + 5.7], color=c, lw=0.9)
    for artist in set(ax.get_children()) - before:
        artist.set_zorder(ICON_Z)


# id: (x centre, y centre, width, icon, title, subtitle, lane)
NODES = {
    "res": (34, 90, 40, "person", "Researcher", "reads the notebook and the results", "PEOPLE"),
    "aud": (104, 90, 46, "person", "Audience or user", "asks questions on a web page or the API", "PEOPLE"),
    "nb": (24, 70, 28, "notebook", "Notebook and scripts", "run on a laptop with a GPU", "SERVING"),
    "show": (60, 70, 28, "web", "Showcase page", "reader and Nova Lite side by side", "SERVING"),
    "api": (94, 70, 24, "gateway", "API Gateway", "API key and rate limit", "SERVING"),
    "lam": (128, 70, 28, "lambda", "Lambda /ask", "plain RAG: retrieve, then answer", "SERVING"),
    "agent": (165, 70, 30, "agent", "Agent on AgentCore", "tools: search, read, check", "SERVING"),
    "bm25": (28, 47, 38, "search", "BM25 + DistilBERT reader", "non-generative: picks a span", "SEARCH AND MODELS"),
    "kb": (95, 47, 38, "search", "Bedrock Knowledge Base", "Titan embeddings, top 5 chunks", "SEARCH AND MODELS"),
    "llm": (152, 47, 36, "model", "Amazon Nova Lite", "generative: writes the answer", "SEARCH AND MODELS"),
    "data": (24, 24, 30, "dataset", "SQuAD and COVID-QA", "two public question sets", "DATA AND TRAINING"),
    "glue": (62, 24, 30, "gear", "Glue ETL job", "cuts text into 200-word chunks", "DATA AND TRAINING"),
    "s3": (100, 24, 30, "db", "S3 bucket", "raw data and chunk files", "DATA AND TRAINING"),
    "vec": (138, 24, 30, "db", "S3 Vectors", "one embedding per chunk", "DATA AND TRAINING"),
    "cdk": (26, 5.8, 38, "layers", "AWS CDK", "defines every AWS resource", "OPS AND SECURITY"),
    "iam": (70, 5.8, 38, "shield", "Least-privilege IAM", "private S3; tests enforce the rules", "OPS AND SECURITY"),
    "op": (112, 5.8, 30, "person", "Operator", "watches cost and speed", "OPS AND SECURITY"),
    "cw": (156, 5.8, 38, "chart", "CloudWatch + Budget", "latency, tokens, cost", "OPS AND SECURITY"),
}
NH = 9.0   # node height


def box(ax, key):
    x, y, w, ic, title, sub, lane = NODES[key]
    acc = ACCENT[lane]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - NH / 2), w, NH, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=acc, lw=1.4, zorder=3))
    ax.add_patch(Rectangle((x - w / 2 + 0.6, y - NH / 2 + 1.2), 0.7, NH - 2.4, fc=acc, ec="none", zorder=4))
    icon(ax, ic, x - w / 2 + 2.4, y - 3, acc)
    ax.text(x - w / 2 + 9.2, y + 1.6, title, fontsize=7.2, fontweight="bold", color=INK, va="center", zorder=5)
    ax.text(x - w / 2 + 9.2, y - 1.8, sub, fontsize=5.6, color=MUTED, va="center", zorder=5)


def arrow(ax, pts, label=None, at=None, fs=5.8):
    """Polyline with an arrow head on the last segment; `at` = (x, y) of the label (white box on the line)."""
    for a, b in pairwise(pts[:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=LINE, lw=1.2, zorder=2, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=9, color=LINE, lw=1.2, zorder=2, shrinkA=0, shrinkB=0))
    if label:
        ax.text(*at, label, fontsize=fs, color=INK, ha="center", va="center", zorder=6,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#C9CFD6", "lw": 0.6})


def main() -> None:
    fig, ax = plt.subplots(figsize=(19.4, 10.4))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.text(2, 102.2, "RAG Under Domain Shift: architecture", fontsize=17, fontweight="bold", color=INK, va="center")
    ax.text(W - 2, 102.2, "Author: Jyothsna Anne", fontsize=8.5, color=MUTED, va="center", ha="right")
    for name, y0, y1, tint, acc in LANES:
        ax.add_patch(FancyBboxPatch((0.8, y0), W - 1.6, y1 - y0, boxstyle="round,pad=0,rounding_size=1.6", fc=tint, ec="none", zorder=0))
        ax.text(3.6, (y0 + y1) / 2, name, fontsize=7, fontweight="bold", color=acc, va="center", ha="center", rotation=90, zorder=1, linespacing=1.15)
    for key in NODES:
        box(ax, key)

    # people -> serving
    arrow(ax, [(34, 85.5), (34, 81.7), (24, 81.7), (24, 74.5)], "runs and reads", (29, 81.7))
    arrow(ax, [(92, 85.5), (62, 74.5)], "asks live (laptop)", (78, 80.4))
    arrow(ax, [(100, 85.5), (95, 74.5)], "question + API key", (101.5, 79.2))
    # serving flow
    arrow(ax, [(106, 70), (114, 70)], "POST /ask", (110, 73.4), fs=5.4)
    arrow(ax, [(142, 70), (150, 70)], "agent mode", (146, 73.4), fs=5.4)
    # serving -> search and models
    arrow(ax, [(24, 65.5), (24, 51.5)], "evaluates", (24, 58.5))
    arrow(ax, [(56, 65.5), (40, 51.5)], "reader", (48, 58.5))
    arrow(ax, [(122, 65.5), (108, 51.5)], "top 5 chunks", (115, 59.2))
    arrow(ax, [(134, 65.5), (146, 51.5)], "answer from chunks", (140.5, 59.6))
    arrow(ax, [(172, 65.5), (160, 51.5)], "reason + answer", (167.6, 59.2))
    arrow(ax, [(156, 65.5), (156, 62.5), (96, 62.5), (96, 51.5)], "search tool", (126, 62.5))
    # data and indexing
    arrow(ax, [(24, 28.5), (24, 42.5)], "train and test sets", (24, 35.5))
    arrow(ax, [(39, 24), (47, 24)], "raw JSON", (43, 27.4), fs=5.4)
    arrow(ax, [(77, 24), (85, 24)], "chunks", (81, 27.4), fs=5.4)
    arrow(ax, [(98, 28.5), (98, 42.5)], "index chunks", (98, 35.5))
    arrow(ax, [(108, 42.5), (130, 28.5)], "store vectors", (119, 35.5))
    # operations
    arrow(ax, [(127, 5.8), (137, 5.8)], "watches", (132, 9.1), fs=5.4)
    arrow(ax, [(180, 70), (186, 70), (186, 5.8), (175, 5.8)], "metrics from\nLambda and agent:\nlatency, tokens,\ncost", (186, 36), fs=5.6)
    ax.set_aspect("equal")
    out = Path("docs/images")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "architecture.png", dpi=150, bbox_inches="tight", facecolor="white")
    fig.savefig(out / "architecture.svg", bbox_inches="tight", facecolor="white")
    print("wrote docs/images/architecture.png and architecture.svg")


if __name__ == "__main__":
    main()
