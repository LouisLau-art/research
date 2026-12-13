"""
week14_clean_protocol.py — 干净协议下的论文正式实验（第五、六章主结果）
══════════════════════════════════════════════════════════════════════
用法:
    ./.venv/bin/python week14_clean_protocol.py cora
    ./.venv/bin/python week14_clean_protocol.py citeseer --seeds 1-10
    ./.venv/bin/python week14_clean_protocol.py facebook --heur-only
    ./.venv/bin/python week14_clean_protocol.py cora --seeds 1

相对 week13 的变化（对应 src/protocol_clean.py 的三处修正）:
  1. 负样本从完整原图的非边里抽，测试正边不会再混进负样本；
  2. 训练负样本与测试负样本互斥；
  3. 自环清除、采样全部确定性（跨进程逐位一致）。

指标: AUC / AP / Hits@10 / Hits@50 / MRR，外加每个方法耗时（供复杂度分析用）。
每个划分单独落盘到 results/clean/<数据集>_clean.json，跑一半中断可以直接续跑。
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import networkx as nx
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.advanced_walk import WeightedWalkEmbedding
from src.embedding import DeepWalk, Node2Vec
from src.evaluation import normalize_embeddings
from src.graph_utils import load_cora, load_citeseer, load_facebook
from src.link_predictor import get_edge_features
from src.protocol_clean import audit_split, clean_split, edge_key
from src.similarity import compute_scores

DIMS, WALK_LEN, NUM_WALKS, WINDOW = 64, 40, 10, 5
WORKERS = 1          # 多线程 gensim 会引入不可复现的抖动
BETA = 0.2
N_RANK_POOL = 1000   # 排序指标用的候选负样本池（每划分固定抽样，保证可复现）
OUT_DIR = "results/clean"

EMB_METHODS = {
    "DeepWalk":              dict(kind="dw"),
    "Node2Vec BFS":          dict(kind="n2v", p=0.5, q=2.0),
    "Node2Vec DFS":          dict(kind="n2v", p=2.0, q=0.5),
    "Ours Jaccard":          dict(kind="ww", sim_kind="jaccard", gamma=1.0),
    "Ours RA":               dict(kind="ww", sim_kind="ra", gamma=1.0),
    "Ours AA":               dict(kind="ww", sim_kind="aa", gamma=1.0),
    "Ours Jaccard+Node2Vec": dict(kind="ww", sim_kind="jaccard", gamma=1.0, p=2.0, q=0.5),
}
HEUR_METHODS = {"degree-product": None, "CN": "cn", "Jaccard": "jaccard",
                "AA": "aa", "RA": "ra"}


def parse_seeds(text):
    if "-" in text:
        lo, hi = text.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(s) for s in text.split(",") if s.strip()]


def load_graph(dataset):
    loader = {"cora": load_cora, "citeseer": load_citeseer, "facebook": load_facebook}[dataset]
    obj = loader()
    return obj[0] if isinstance(obj, tuple) else obj


def train_graph(split):
    G = nx.Graph()
    G.add_nodes_from(split["nodes"])
    G.add_edges_from(split["train_pos"])
    return G


def build_emb(cfg, G_train, seed):
    if cfg["kind"] == "dw":
        return DeepWalk(dimensions=DIMS, walk_length=WALK_LEN, num_walks=NUM_WALKS,
                        window_size=WINDOW, workers=WORKERS, seed=seed).fit(G_train)
    if cfg["kind"] == "n2v":
        return Node2Vec(dimensions=DIMS, walk_length=WALK_LEN, num_walks=NUM_WALKS,
                        p=cfg["p"], q=cfg["q"], window_size=WINDOW,
                        workers=WORKERS, seed=seed).fit(G_train)
    return WeightedWalkEmbedding(dimensions=DIMS, walk_length=WALK_LEN,
                                 num_walks=NUM_WALKS, window_size=WINDOW,
                                 workers=WORKERS, seed=seed, beta=BETA,
                                 sim_kind=cfg["sim_kind"], gamma=cfg["gamma"],
                                 p=cfg.get("p"), q=cfg.get("q")).fit(G_train)


def edge_matrix(emb, pairs):
    return get_edge_features(emb, pairs, DIMS, "hadamard")


def evaluate(emb, train_pos, train_neg, test_pos, test_neg, seed):
    """Hadamard 边特征 + 逻辑回归；返回 AUC/AP/Hits@10/Hits@50/MRR。"""
    clf = LogisticRegression(max_iter=1000, random_state=42)
    x_tr = np.vstack([edge_matrix(emb, train_pos), edge_matrix(emb, train_neg)])
    y_tr = np.array([1] * len(train_pos) + [0] * len(train_neg))
    clf.fit(x_tr, y_tr)
    pos_scores = clf.predict_proba(edge_matrix(emb, test_pos))[:, 1]
    neg_scores = clf.predict_proba(edge_matrix(emb, test_neg))[:, 1]
    y_te = np.array([1] * len(pos_scores) + [0] * len(neg_scores))
    scores = np.concatenate([pos_scores, neg_scores])

    # 排序指标：每条测试正样本在「固定抽样的候选负样本池」里的名次（并列按最差名次算）。
    rng = np.random.RandomState(seed + 777)
    pool = np.arange(len(neg_scores))
    if len(pool) > N_RANK_POOL:
        pool = np.sort(rng.choice(pool, N_RANK_POOL, replace=False))
    ranks = 1 + (neg_scores[pool][None, :] >= pos_scores[:, None]).sum(axis=1)
    return {
        "auc": float(roc_auc_score(y_te, scores)),
        "ap": float(average_precision_score(y_te, scores)),
        "hits10": float((ranks <= 10).mean()),
        "hits50": float((ranks <= 50).mean()),
        "mrr": float((1.0 / ranks).mean()),
    }


def heuristic_scores(G_train, pairs, name):
    if name == "degree-product":
        deg = dict(G_train.degree())
        return np.array([deg[u] * deg[v] for u, v in pairs], float)
    return compute_scores(G_train, pairs, method=HEUR_METHODS[name])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["cora", "citeseer", "facebook"])
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--heur-only", action="store_true")
    args = ap.parse_args()

    ds, seeds = args.dataset, parse_seeds(args.seeds)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{ds}_clean.json")
    state = json.load(open(path)) if os.path.exists(path) else {
        "dataset": ds, "protocol": "clean-2026-12-13",
        "params": {"dims": DIMS, "walk_len": WALK_LEN, "num_walks": NUM_WALKS,
                   "window": WINDOW, "beta": BETA, "n_rank_pool": N_RANK_POOL,
                   "test_ratio": 0.2, "n_buckets": 60},
        "seeds": {},
    }

    G = load_graph(ds)
    print(f"🔬 [clean] {ds.upper()}  节点 {G.number_of_nodes()}  边 {G.number_of_edges()}  "
          f"seeds={seeds}  heur_only={args.heur_only}", flush=True)

    for seed in seeds:
        done = state["seeds"].get(str(seed))
        if done and (args.heur_only or done.get("methods")):
            print(f"  seed={seed} 已有记录，跳过", flush=True)
            continue
        t0 = time.time()
        split = clean_split(G, test_ratio=0.2, seed=seed)
        audit = audit_split(split)
        assert all(v == 0 for v in audit.values()), f"泄漏审计失败 seed={seed}: {audit}"
        G_train = train_graph(split)
        rec = {"n_edges": split["n_edges"], "n_test_pos": len(split["test_pos"]),
               "audit": audit, "methods": {}, "heur": {}}

        for mname, cfg in ({} if args.heur_only else EMB_METHODS).items():
            t1 = time.time()
            emb_raw = build_emb(cfg, G_train, seed)
            emb_norm = normalize_embeddings(emb_raw)
            rec["methods"][mname] = {
                "A": evaluate(emb_raw, split["train_pos"], split["train_neg_rand"],
                              split["test_pos"], split["test_neg_rand"], seed),
                "B": evaluate(emb_norm, split["train_pos"], split["train_neg_deg"],
                              split["test_pos"], split["test_neg_deg"], seed),
                "sec": round(time.time() - t1, 1),
            }
            print(f"  seed={seed:2d} {mname:22s} A {rec['methods'][mname]['A']['auc']:.4f}  "
                  f"B {rec['methods'][mname]['B']['auc']:.4f}  ({rec['methods'][mname]['sec']:.0f}s)",
                  flush=True)

        for hname in HEUR_METHODS:
            rec["heur"][hname] = {}
            for proto, neg in (("A", split["test_neg_rand"]), ("B", split["test_neg_deg"])):
                pairs = split["test_pos"] + neg
                s = heuristic_scores(G_train, pairs, hname)
                n = len(split["test_pos"])
                y = np.array([1] * n + [0] * (len(pairs) - n))
                rec["heur"][hname][proto] = {
                    "auc": float(roc_auc_score(y, s)),
                    "ap": float(average_precision_score(y, s)),
                }
        state["seeds"][str(seed)] = rec
        json.dump(state, open(path, "w"), ensure_ascii=False, indent=2)
        print(f"  seed={seed:2d} 完成，耗时 {time.time() - t0:.0f}s → {path}", flush=True)

    # 汇总
    print(f"\n📊 {ds.upper()} 干净协议汇总（mean ± std, n={len(state['seeds'])}）", flush=True)
    names = list(next(iter(state["seeds"].values()))["methods"]) if state["seeds"] else []
    print(f"  {'方法':22s} {'A-AUC':>16s} {'B-AUC':>16s} {'B-AP':>16s} {'B-MRR':>16s}", flush=True)
    for mname in names:
        row = []
        for proto, key in (("A", "auc"), ("B", "auc"), ("B", "ap"), ("B", "mrr")):
            vals = [s["methods"][mname][proto][key] for s in state["seeds"].values()]
            row.append(f"{np.mean(vals):.4f}±{np.std(vals, ddof=1):.4f}" if len(vals) > 1 else f"{vals[0]:.4f}")
        print(f"  {mname:22s} {row[0]:>16s} {row[1]:>16s} {row[2]:>16s} {row[3]:>16s}", flush=True)
    for hname in HEUR_METHODS:
        vals = [s["heur"][hname]["B"]["auc"] for s in state["seeds"].values()]
        print(f"  {hname:22s} {'':>16s} {np.mean(vals):.4f}±{np.std(vals, ddof=1):.4f}", flush=True)


if __name__ == "__main__":
    main()
