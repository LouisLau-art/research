"""
week15_make_thesis_tables.py — 从 results/clean/*.json 生成论文第五章的 LaTeX 表格
══════════════════════════════════════════════════════════════════════
唯一数据源是 results/clean/<数据集>_clean.json（week14_clean_protocol.py 写的），
本脚本只做汇总，不再手工抄数字。生成结果直接落在论文工程里：

    ../JI-thesis/Chapter5/tables/tab_auc.tex        AUC（协议 A / B）
    ../JI-thesis/Chapter5/tables/tab_ap.tex         AP（协议 B）
    ../JI-thesis/Chapter5/tables/tab_rank.tex       Hits@10 / Hits@50 / MRR（协议 B）
    ../JI-thesis/Chapter5/tables/tab_paired.tex     配对 t 检验
    ../JI-thesis/Chapter5/tables/tab_runtime.tex    每划分耗时

用法: ./.venv/bin/python week15_make_thesis_tables.py [--min-seeds 10]
"""

import argparse
import json
import os
from itertools import combinations

import numpy as np
from scipy.stats import ttest_rel

DATASETS = [("cora", "Cora"), ("citeseer", "Citeseer"), ("facebook", "Facebook")]
EMB_ORDER = ["DeepWalk", "Node2Vec BFS", "Node2Vec DFS",
             "Ours Jaccard", "Ours RA", "Ours AA", "Ours Jaccard+Node2Vec"]
HEUR_ORDER = ["degree-product", "CN", "Jaccard", "AA", "RA"]
OUT = os.path.join("..", "JI-thesis", "Chapter5", "tables")


def load_state(min_seeds):
    states = {}
    for key, label in DATASETS:
        path = os.path.join("results", "clean", f"{key}_clean.json")
        if not os.path.exists(path):
            continue
        state = json.load(open(path))
        seeds = state["seeds"]
        if len(seeds) < min_seeds:
            print(f"  {label}: 只有 {len(seeds)} 个划分，跳过（要求 {min_seeds}）")
            continue
        states[key] = state
    return states


def series(state, method, proto, metric):
    return np.array([s["methods"][method][proto][metric] for s in state["seeds"].values()])


def heur_series(state, method, proto, metric):
    vals = []
    for s in state["seeds"].values():
        if method in s["heur"]:
            vals.append(s["heur"][method][proto][metric])
    return np.array(vals)


def fmt(values, decimals=4):
    if len(values) == 0:
        return "--"
    if len(values) == 1:
        return f"{values[0]:.{decimals}f}"
    return f"{values.mean():.{decimals}f}{{\\scriptsize$\\pm${values.std(ddof=1):.{decimals}f}}}"


def write_table(name, body):
    path = os.path.join(OUT, name)
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w") as fh:
        fh.write(body)
    print(f"  wrote {path}")


def legacy_vs_clean(states):
    """原采样器 vs 修正协议下的启发式 AUC（数据源 results/repeated 与 results/clean）。"""
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Scorer & Original sampler & Corrected & $\Delta$ & Rel.\ change \\",
             r"\midrule"]
    name_map = {"CN": "CN|B", "Jaccard": "Jaccard|B", "AA": "AA|B", "degree-product": "degree-product|B"}
    for key, label in DATASETS:
        if key not in states:
            continue
        legacy_path = os.path.join("results", "repeated", f"{key}_module4_ab.json")
        if not os.path.exists(legacy_path):
            continue
        legacy = json.load(open(legacy_path))
        for method, lkey in name_map.items():
            if lkey not in legacy:
                continue
            old = np.array(legacy[lkey]["auc"])
            new = heur_series(states[key], method, "B", "auc")
            if len(new) == 0:
                continue
            d = new.mean() - old.mean()
            lbl = method.replace("-", " ")
            lines.append(f"{label} {lbl} & {old.mean():.4f} & {new.mean():.4f} & "
                         f"{d:+.4f} & {100 * d / old.mean():+.2f}" + r"\%" + r" \\")
        lines.append(r"\midrule")
    lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}"]
    write_table("tab_legacy_vs_clean.tex", "\\resizebox{\\textwidth}{!}{%\n" + "\n".join(lines) + "%\n}\n")


def per_split_table(states):
    """附录 A：逐划分 AUC（协议 B），便于读者自行复算均值与标准差。"""
    methods = EMB_ORDER
    header = "Split & " + " & ".join(m.replace("Jaccard+Node2Vec", "J+ N2V")
                                     .replace("Node2Vec", "N2V") for m in methods)
    lines = [r"\begin{tabular}{l" + "r" * len(methods) + "}", r"\toprule", header + r" \\", r"\midrule"]
    for key, label in DATASETS:
        if key not in states:
            continue
        seeds = states[key]["seeds"]
        lines.append(r"\multicolumn{%d}{l}{\emph{%s}} \\" % (1 + len(methods), label))
        for seed in sorted(seeds, key=int):
            rec = seeds[seed]
            row = str(seed)
            for m in methods:
                row += f" & {rec['methods'][m]['B']['auc']:.4f}"
            lines.append(row + r" \\")
        lines.append(r"\midrule")
    lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}"]
    write_table("tab_persplit.tex", "\\resizebox{\\textwidth}{!}{%\n" + "\n".join(lines) + "%\n}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-seeds", type=int, default=10)
    args = ap.parse_args()
    states = load_state(args.min_seeds)
    if not states:
        print("没有可用的完整结果，表格未生成。")
        return

    # ---------- AUC ----------
    lines = [r"\begin{tabular}{l" + "r" * (2 * len(states)) + "}", r"\toprule"]
    head = "Method"
    for key, label in DATASETS:
        if key in states:
            head += f" & \\multicolumn{{2}}{{c}}{{{label}}}"
    lines.append(head + r" \\")
    sub = ""
    for key, _ in DATASETS:
        if key in states:
            sub += " & A & B"
    lines.append(sub + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{%d}{l}{\emph{Local heuristics}} \\" % (1 + 2 * len(states)))
    for m in HEUR_ORDER:
        row = m.replace("-", " ")
        for key, _ in DATASETS:
            if key not in states:
                continue
            row += " & " + fmt(heur_series(states[key], m, "A", "auc")) + \
                   " & " + fmt(heur_series(states[key], m, "B", "auc"))
        lines.append(row + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{%d}{l}{\emph{Embedding methods (Hadamard + logistic regression)}} \\" % (1 + 2 * len(states)))
    for m in EMB_ORDER:
        row = m.replace("Jaccard+Node2Vec", "Jaccard + Node2Vec")
        for key, _ in DATASETS:
            if key not in states:
                continue
            row += " & " + fmt(series(states[key], m, "A", "auc")) + \
                   " & " + fmt(series(states[key], m, "B", "auc"))
        lines.append(row + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_table("tab_auc.tex", "\\resizebox{\\textwidth}{!}{%\n" + "\n".join(lines) + "%\n}\n")

    # ---------- AP ----------
    lines = [r"\begin{tabular}{l" + "r" * len(states) + "}", r"\toprule",
             "Method" + "".join(f" & {label}" for key, label in DATASETS if key in states) + r" \\",
             r"\midrule",
             r"\multicolumn{%d}{l}{\emph{Local heuristics (Protocol B)}} \\" % (1 + len(states))]
    for m in HEUR_ORDER:
        row = m.replace("-", " ")
        for key, _ in DATASETS:
            if key in states:
                row += " & " + fmt(heur_series(states[key], m, "B", "ap"))
        lines.append(row + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{%d}{l}{\emph{Embedding methods (Protocol B)}} \\" % (1 + len(states)))
    for m in EMB_ORDER:
        row = m.replace("Jaccard+Node2Vec", "Jaccard + Node2Vec")
        for key, _ in DATASETS:
            if key in states:
                row += " & " + fmt(series(states[key], m, "B", "ap"))
        lines.append(row + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_table("tab_ap.tex", "\\resizebox{\\textwidth}{!}{%\n" + "\n".join(lines) + "%\n}\n")

    # ---------- ranking (Protocol B) ----------
    lines = [r"\begin{tabular}{l" + "rrr" * len(states) + "}", r"\toprule",
             "Method" + "".join(
                 f" & \\multicolumn{{3}}{{c}}{{{label}}}" for key, label in DATASETS if key in states) + r" \\"]
    lines.append("".join(" & Hits@10 & Hits@50 & MRR" for key, _ in DATASETS if key in states) + r" \\")
    lines.append(r"\midrule")
    for m in EMB_ORDER:
        row = m.replace("Jaccard+Node2Vec", "Jaccard + Node2Vec")
        for key, _ in DATASETS:
            if key in states:
                row += (" & " + fmt(series(states[key], m, "B", "hits10"), 3)
                        + " & " + fmt(series(states[key], m, "B", "hits50"), 3)
                        + " & " + fmt(series(states[key], m, "B", "mrr"), 3))
        lines.append(row + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_table("tab_rank.tex", "\\resizebox{\\textwidth}{!}{%\n" + "\n".join(lines) + "%\n}\n")

    # ---------- paired tests (Protocol B, AUC) ----------
    pairs = [("Ours Jaccard", "DeepWalk"), ("Ours Jaccard+Node2Vec", "DeepWalk"),
             ("Ours RA", "DeepWalk"), ("DeepWalk", "CN"), ("Ours Jaccard", "CN")]
    lines = [r"\begin{tabular}{llrrr}", r"\toprule",
             r"Comparison & Graph & $\Delta$AUC & $t$ & $p$ \\", r"\midrule"]
    for a, b in pairs:
        for key, label in DATASETS:
            if key not in states:
                continue
            if b in HEUR_ORDER:
                x, y = series(states[key], a, "B", "auc"), heur_series(states[key], b, "B", "auc")
            else:
                x, y = series(states[key], a, "B", "auc"), series(states[key], b, "B", "auc")
            n = min(len(x), len(y))
            if n < 3:
                continue
            d = x[:n] - y[:n]
            t, p = ttest_rel(x[:n], y[:n])
            wins = int((d > 0).sum())
            lines.append(f"{a.replace('Jaccard+Node2Vec','Jaccard + Node2Vec')} vs {b} & {label} & "
                         f"{d.mean():+.4f} & {t:.2f} & {p:.3f} ({wins}/{n}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("tab_paired.tex", "\\resizebox{\\textwidth}{!}{%\n" + "\n".join(lines) + "%\n}\n")

    # ---------- runtime ----------
    lines = [r"\begin{tabular}{l" + "r" * len(states) + "}", r"\toprule",
             "Method" + "".join(f" & {label}" for key, label in DATASETS if key in states) + r" \\",
             r"\midrule"]
    for m in EMB_ORDER:
        row = m.replace("Jaccard+Node2Vec", "Jaccard + Node2Vec")
        for key, _ in DATASETS:
            if key in states:
                secs = np.array([s["methods"][m]["sec"] for s in states[key]["seeds"].values()])
                row += f" & {secs.mean():.0f}"
        lines.append(row + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("tab_runtime.tex", "\\resizebox{\\textwidth}{!}{%\n" + "\n".join(lines) + "%\n}\n")

    legacy_vs_clean(states)
    per_split_table(states)
    hyperparam_table()

    # ---------- console summary ----------
    for key, label in DATASETS:
        if key not in states:
            continue
        st = states[key]
        print(f"\n{label}: {len(st['seeds'])} splits")
        for m in EMB_ORDER:
            a, b = series(st, m, "A", "auc"), series(st, m, "B", "auc")
            print(f"  {m:24s} A {a.mean():.4f}±{a.std(ddof=1):.4f}  B {b.mean():.4f}±{b.std(ddof=1):.4f}")
        for m in HEUR_ORDER:
            b = heur_series(st, m, "B", "auc")
            print(f"  {m:24s} B {b.mean():.4f}±{b.std(ddof=1):.4f}")


def hyperparam_table():
    """超参数敏感性表（干净协议）。数据源 results/clean/hyper_<ds>_<axis>.json。"""
    axes = [("gamma", "Sharpening exponent $\\gamma$", [0.5, 1.0, 2.0, 4.0]),
            ("beta", "Smoothing term $\\beta$", [0.05, 0.2, 1.0, 5.0]),
            ("dims", "Embedding dimension $d$", [32, 64, 128]),
            ("walk_len", "Walk length $l$", [20, 40, 80])]
    datasets = [k for k, _ in DATASETS
                if os.path.exists(os.path.join("results", "clean", f"hyper_{k}_gamma.json"))]
    if not datasets:
        print("  没有超参数结果，跳过")
        return
    lines = [r"\begin{tabular}{ll" + "r" * len(datasets) + "}", r"\toprule",
             "Parameter & Value" + "".join(f" & {dict(DATASETS)[d]}" for d in datasets) + r" \\",
             r"\midrule"]
    for axis, label, values in axes:
        first = True
        for v in values:
            row = (label if first else "") + f" & {v}"
            first = False
            for d in datasets:
                path = os.path.join("results", "clean", f"hyper_{d}_{axis}.json")
                if not os.path.exists(path):
                    row += " & --"
                    continue
                runs = json.load(open(path))["runs"].get(f"{axis}={v}")
                if not runs:
                    row += " & --"
                    continue
                arr = np.array(runs)
                row += f" & {arr.mean():.4f}{{\\scriptsize$\\pm${arr.std(ddof=1):.4f}}}"
            lines.append(row + r" \\")
        lines.append(r"\midrule")
    lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}"]
    write_table("tab_hyper.tex", "\\resizebox{\\textwidth}{!}{%\n" + "\n".join(lines) + "%\n}\n")


if __name__ == "__main__":
    main()
