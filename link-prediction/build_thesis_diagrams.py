"""
build_thesis_diagrams.py — 论文第三章、第四章的示意图（矢量 PDF）
══════════════════════════════════════════════════════════════════════
输出:
    ../JI-thesis/Chapter3/Figs/PDF/pipeline.pdf   整体流程：划分 → 加权游走 → Skip-gram → 边表示 → 分类 → 指标
    ../JI-thesis/Chapter3/Figs/PDF/transition.pdf 加权转移概率示意（一个节点与它的邻居）

全部为矢量输出，字体嵌入（pdf.fonttype=42），字号按 A4 正文宽度可读设置。
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT3 = os.path.join("..", "JI-thesis", "Chapter3", "Figs", "PDF")

INK = "#1f2937"
BLUE = "#1d4ed8"
SLATE = "#64748b"
FILL = "#eef2f7"
AMBER = "#b45309"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})


def box(ax, x, y, w, h, title, detail, edge=SLATE, fill=FILL, tcolor=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=0.9, edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h - 0.032, title, ha="center", va="top", fontsize=8,
            color=tcolor, weight="bold")
    ax.text(x + w / 2, y + h - 0.105, detail, ha="center", va="top", fontsize=7,
            color=INK, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color=SLATE):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                                 linewidth=0.9, color=color, shrinkA=1, shrinkB=1))


def pipeline():
    fig, ax = plt.subplots(figsize=(6.4, 2.5), constrained_layout=True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    w, h = 0.175, 0.30
    y = 0.52
    xs = [0.015, 0.215, 0.415, 0.615, 0.815]
    stages = [
        ("Split", "20% of edges held out\nas positives;\ncandidates from\nnon-edges only"),
        ("Weighted walk", r"$P(u\mid v)\propto(s(v,u)+\beta)^{\gamma}$" "\n" "uniform when " r"$\beta\to\infty$"),
        ("Skip-gram", "walks as sentences,\nwindow 5, dim 64,\n10 walks/node, len 40"),
        ("Edge feature", r"$z_{uv}=x_u\odot x_v$" "\nHadamard product\nof the two vectors"),
        ("Score & rank", "logistic regression;\nAUC, AP, Hits@10/50,\nMRR, runtime"),
    ]
    for x, (t, d) in zip(xs, stages):
        box(ax, x, y, w, h, t, d, edge=BLUE if t in ("Weighted walk", "Skip-gram") else SLATE)
    for i in range(4):
        arrow(ax, xs[i] + w, y + h / 2, xs[i + 1], y + h / 2)

    # 审计框
    box(ax, 0.015, 0.10, 0.36, 0.28,
        "Isolation audit (before any score)",
        "held-out positives in negatives\nand train/test negative overlap\nmust both be zero",
        edge=AMBER, fill="#fdf6ec")
    arrow(ax, 0.11, 0.38, 0.11, 0.50, color=AMBER)

    # 反馈：两套候选协议
    box(ax, 0.44, 0.10, 0.54, 0.28,
        "Two candidate protocols, same splits",
        "A: uniformly drawn non-edges\nB: degree-matched, 60 degree buckets",
        edge=SLATE, fill=FILL)
    ax.text(0.5, 0.02, "every method sees the same splits and the same candidates; only the walk generator changes",
            ha="center", fontsize=7, color=SLATE, style="italic")

    os.makedirs(OUT3, exist_ok=True)
    path = os.path.join(OUT3, "pipeline.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def transition():
    """一个节点及其邻居：边长体现相似度权重。"""
    fig, ax = plt.subplots(figsize=(2.9, 2.4), constrained_layout=True)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.15, 1.15)
    ax.axis("off")

    import math
    center = (0.0, 0.0)
    nbrs = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in (35, 100, 160, 225, 300)]
    weights = [0.55, 0.12, 0.30, 0.05, 0.20]
    total = sum(weights)
    for (x, y), w in zip(nbrs, weights):
        ax.plot([center[0] * 0.92, x * 0.82], [center[1] * 0.92, y * 0.82],
                color=BLUE, linewidth=0.6 + 5.0 * w, alpha=0.85, solid_capstyle="round")
    ax.scatter([center[0]], [center[1]], s=240, color=INK, zorder=3)
    ax.text(0, 0, r"$v$", color="white", ha="center", va="center", fontsize=9, zorder=4)
    for (x, y), w in zip(nbrs, weights):
        ax.scatter([x], [y], s=90, color=SLATE, zorder=3)
        ax.text(x * 1.16, y * 1.16, f"{w / total:.2f}", ha="center", va="center",
                fontsize=7, color=BLUE)
    ax.text(0, -1.10, "edge width and label: " + r"$P(u\mid v)$", ha="center", fontsize=7, color=SLATE)
    os.makedirs(OUT3, exist_ok=True)
    path = os.path.join(OUT3, "transition.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    pipeline()
    transition()
