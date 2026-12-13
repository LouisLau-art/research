"""
week17_hyperparam_clean.py — 干净协议下的超参数敏感性实验（论文第五章 5.4.2）
══════════════════════════════════════════════════════════════════════
之前 week9c/week10 的消融与 γ 扫描是在旧采样器上跑的（负样本有泄漏），
不能直接写进论文。本脚本在修正协议下重跑同一组设置，与 week14 共用
protocol_clean 与评估函数，因此数字与主表可比。

扫描维度（每个维度只改一个参数，其余取主实验默认值）:
    gamma    0.5 / 1.0 / 2.0 / 4.0      锐化指数
    beta     0.05 / 0.2 / 1.0 / 5.0     平滑项（β 越大越接近均匀游走）
    dims     32 / 64 / 128              嵌入维度
    walk_len 20 / 40 / 80               游走长度
默认值：gamma=1.0, beta=0.2, dims=64, walk_len=40（即 week14 的 Ours Jaccard）

用法:
    ./.venv/bin/python week17_hyperparam_clean.py cora --axis gamma
    ./.venv/bin/python week17_hyperparam_clean.py cora --axis all --seeds 1-10
输出: results/clean/hyper_<ds>_<axis>.json
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from src.advanced_walk import WeightedWalkEmbedding
from src.evaluation import normalize_embeddings
from src.protocol_clean import audit_split, clean_split
from week14_clean_protocol import (DIMS, WALK_LEN, NUM_WALKS, WINDOW, WORKERS,
                                  BETA, evaluate, load_graph, train_graph)

AXES = {
    "gamma":    ("gamma",    [0.5, 1.0, 2.0, 4.0]),
    "beta":     ("beta",     [0.05, 0.2, 1.0, 5.0]),
    "dims":     ("dims",     [32, 64, 128]),
    "walk_len": ("walk_len", [20, 40, 80]),
}
DEFAULTS = {"gamma": 1.0, "beta": BETA, "dims": DIMS, "walk_len": WALK_LEN}


def parse_seeds(text):
    if "-" in text:
        lo, hi = text.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(s) for s in text.split(",") if s.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["cora", "citeseer", "facebook"])
    ap.add_argument("--axis", default="all", choices=list(AXES) + ["all"])
    ap.add_argument("--seeds", default="1-10")
    args = ap.parse_args()

    ds, seeds = args.dataset, parse_seeds(args.seeds)
    axes = list(AXES) if args.axis == "all" else [args.axis]
    G = load_graph(ds)
    print(f"🔬 [clean hyper] {ds.upper()}  seeds={seeds}  axes={axes}", flush=True)

    for axis in axes:
        key, values = AXES[axis]
        path = f"results/clean/hyper_{ds}_{axis}.json"
        state = json.load(open(path)) if os.path.exists(path) else {"dataset": ds, "axis": axis, "runs": {}}
        for value in values:
            tag = f"{key}={value}"
            if tag in state["runs"] and len(state["runs"][tag]) >= len(seeds):
                print(f"  {tag} 已有记录，跳过", flush=True)
                continue
            params = dict(DEFAULTS)
            params[key] = value
            aucs = []
            t0 = time.time()
            for seed in seeds:
                split = clean_split(G, test_ratio=0.2, seed=seed)
                audit = audit_split(split)
                assert all(v == 0 for v in audit.values()), f"泄漏 seed={seed}: {audit}"
                G_train = train_graph(split)
                emb = WeightedWalkEmbedding(
                    dimensions=params["dims"], walk_length=params["walk_len"],
                    num_walks=NUM_WALKS, window_size=WINDOW, workers=WORKERS,
                    seed=seed, beta=params["beta"], sim_kind="jaccard",
                    gamma=params["gamma"],
                ).fit(G_train)
                res = evaluate(normalize_embeddings(emb), split["train_pos"],
                               split["train_neg_deg"], split["test_pos"],
                               split["test_neg_deg"], seed)
                aucs.append(res["auc"])
            state["runs"][tag] = aucs
            json.dump(state, open(path, "w"), ensure_ascii=False, indent=2)
            print(f"  {tag:14s} AUC {np.mean(aucs):.4f}±{np.std(aucs, ddof=1):.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

        print(f"  -- {axis} 汇总 --", flush=True)
        for value in values:
            tag = f"{key}={value}"
            v = np.array(state["runs"].get(tag, []))
            if len(v):
                print(f"    {tag:14s} {v.mean():.4f}±{v.std(ddof=1):.4f}", flush=True)


if __name__ == "__main__":
    main()
