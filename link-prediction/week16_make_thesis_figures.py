"""
week16_make_thesis_figures.py — 论文第五章插图（矢量 PDF）
══════════════════════════════════════════════════════════════════════
数据源：results/clean/<ds>_clean.json（修正协议）、results/repeated/<ds>_module4_ab.json（原采样器）
输出：../JI-thesis/Chapter5/Figs/PDF/*.pdf

图 5.1  protocol_shift  原采样器 vs 修正协议下启发式 AUC 的位移（三张图）
图 5.2  gap_ab          表示学习最佳法 vs 最强启发式，两套负样本协议下的差距
图 5.3  auc_b           Protocol B 下各方法 AUC 对比（三张图并排）

用法: ./.venv/bin/python week16_make_thesis_figures.py [--min-seeds 10]
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATASETS = [("cora", "Cora"), ("citeseer", "Citeseer"), ("facebook", "Facebook")]
EMB = ["DeepWalk", "Node2Vec DFS", "Ours Jaccard"]
HEUR = ["CN", "Jaccard", "AA"]
SLATE, AMBER, INDIGO, GREEN = "#64748b", "#d97706", "#4338ca", "#0f766e"
OUT = os.path.join("..", "JI-thesis", "Chapter5", "Figs", "PDF")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def load(min_seeds):
    states = {}
    for key, label in DATASETS:
        path = os.path.join("results", "clean", f"{key}_clean.json")
        if not os.path.exists(path):
            continue
        state = json.load(open(path))
        if len(state["seeds"]) < min_seeds:
            print(f"  {label}: {len(state['seeds'])} splits < {min_seeds}, skipped")
            continue
        states[key] = state
    return states


def emb(state, method, proto="B"):
    return np.array([s["methods"][method][proto]["auc"] for s in state["seeds"].values()])


def heur(state, method, proto="B"):
    return np.array([s["heur"][method][proto]["auc"] for s in state["seeds"].values()])


def legacy(key, method):
    path = os.path.join("results", "repeated", f"{key}_module4_ab.json")
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    entry = d.get(f"{method}|B")
    return np.array(entry["auc"]) if entry else None


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def fig_protocol_shift(states):
    """原采样器与修正协议下，同一启发式的 AUC 位移。"""
    usable = [k for k, _ in DATASETS if k in states and legacy(k, "Jaccard") is not None]
    if not usable:
        return
    methods = ["degree-product", "CN", "Jaccard", "AA"]
    fig, axes = plt.subplots(1, len(usable), figsize=(2.4 * len(usable), 2.35), sharey=False,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, usable):
        old = [legacy(key, m).mean() if legacy(key, m) is not None else np.nan for m in methods]
        new = [heur(states[key], m).mean() for m in methods]
        x = np.arange(len(methods))
        ax.bar(x - 0.19, old, 0.36, color=SLATE, label="Original sampler")
        ax.bar(x + 0.19, new, 0.36, color=INDIGO, label="Corrected protocol")
        ax.set_xticks(x)
        ax.set_xticklabels(["deg. prod.", "CN", "Jaccard", "AA"], rotation=20, ha="right")
        ax.set_title(dict(DATASETS)[key], fontsize=8)
        vals = [v for v in old if v is not None] + list(new)
        lo, hi = min(vals), max(vals)
        pad = 0.04 * max(0.01, hi - lo)
        ax.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))
        if key == usable[0]:
            ax.set_ylabel("AUC")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, ncol=2,
               loc="lower center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "fig5_1_protocol_shift.pdf")


def fig_gap_ab(states):
    """最佳嵌入方法 vs 最强启发式，在协议 A / B 下的差距。"""
    usable = list(states)
    fig, ax = plt.subplots(figsize=(3.5, 2.2), constrained_layout=True)
    width = 0.8 / max(1, len(usable))
    for i, key in enumerate(usable):
        gaps = []
        for proto in ("A", "B"):
            best_emb = max(emb(states[key], m, proto).mean() for m in
                           [m for m in states[key]["seeds"][next(iter(states[key]["seeds"]))]["methods"]])
            best_heur = max(heur(states[key], m, proto).mean() for m in HEUR)
            gaps.append(best_emb - best_heur)
        x = np.arange(2) + i * width - (len(usable) - 1) * width / 2
        ax.bar(x, gaps, width * 0.9, label=dict(DATASETS)[key],
               color=[SLATE, AMBER, INDIGO][i % 3])
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(["Protocol A", "Protocol B"])
    ax.axhline(0, color="#111", lw=0.8)
    ax.set_ylabel("$\\Delta$AUC (best embedding $-$ best heuristic)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig5_2_gap_ab.pdf")


def fig_auc_bars(states):
    """每个数据集一个面板：嵌入方法（靛蓝）与局部启发式（琥珀）的 AUC 对比。"""
    usable = list(states)
    methods = EMB + HEUR
    labels = ["DeepWalk", "N2V-DFS", "Ours-J", "CN", "Jaccard", "AA"]
    fig, axes = plt.subplots(1, len(usable), figsize=(2.5 * len(usable), 2.4),
                             sharey=False, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, usable):
        vals = [emb(states[key], m).mean() for m in EMB] + [heur(states[key], m).mean() for m in HEUR]
        errs = [emb(states[key], m).std(ddof=1) for m in EMB] + [heur(states[key], m).std(ddof=1) for m in HEUR]
        colors = [INDIGO] * len(EMB) + [AMBER] * len(HEUR)
        ax.bar(np.arange(len(methods)), vals, yerr=errs, color=colors, width=0.72,
               error_kw={"lw": 0.6, "capsize": 1.5})
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
        ax.set_title(dict(DATASETS)[key], fontsize=8)
        lo, hi = min(v - e for v, e in zip(vals, errs)), max(v + e for v, e in zip(vals, errs))
        pad = 0.05 * max(0.01, hi - lo)
        ax.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))
    axes[0].set_ylabel("AUC (Protocol B)")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=INDIGO, label="Embedding methods"),
                        Patch(color=AMBER, label="Local heuristics")],
               frameon=False, fontsize=7, ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, -0.1))
    save(fig, "fig5_3_auc_b.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-seeds", type=int, default=10)
    args = ap.parse_args()
    states = load(args.min_seeds)
    if not states:
        print("没有完整结果，插图未生成。")
        return
    fig_protocol_shift(states)
    fig_gap_ab(states)
    fig_auc_bars(states)


if __name__ == "__main__":
    main()
