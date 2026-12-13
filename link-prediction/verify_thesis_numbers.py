"""
verify_thesis_numbers.py — 核对论文正文里出现的数字与结果 JSON 是否一致
══════════════════════════════════════════════════════════════════════
第五章正文里的数值是手写的（表格是脚本生成的），本脚本把正文里引用的每个
数值与 results/clean/*.json 对照，防止改实验后正文忘记同步。

用法: ./.venv/bin/python verify_thesis_numbers.py
退出码 0 = 全部一致；1 = 有偏差（逐条打印）
"""

import json
import os
import re
import sys

import numpy as np
from scipy.stats import ttest_rel

THESIS = os.path.join("..", "JI-thesis")
TOL = 0.0006          # 正文四舍五入到 4 位，允许半个末位
EMB = ["DeepWalk", "Node2Vec BFS", "Node2Vec DFS", "Ours Jaccard",
       "Ours RA", "Ours AA", "Ours Jaccard+Node2Vec"]
HEUR = ["degree-product", "CN", "Jaccard", "AA", "RA"]

fails, checks = [], 0


def state(ds):
    return json.load(open(os.path.join("results", "clean", f"{ds}_clean.json")))["seeds"]


def emb(ds, m, proto="B", metric="auc"):
    return np.array([s["methods"][m][proto][metric] for s in state(ds).values()])


def heur(ds, m, proto="B", metric="auc"):
    return np.array([s["heur"][m][proto][metric] for s in state(ds).values()])


def claim(label, actual, expected, tol=TOL):
    global checks
    checks += 1
    if abs(actual - expected) > tol:
        fails.append(f"{label}: 论文 {expected:.4f} vs 实际 {actual:.4f}")


def claim_text(label, text, pattern):
    """确认论文正文里确实写着这个数值。"""
    global checks
    checks += 1
    if pattern not in text:
        fails.append(f"{label}: 正文里找不到 '{pattern}'")


def main():
    ch5 = open(os.path.join(THESIS, "Chapter5", "chapter5.tex")).read()
    ch4 = open(os.path.join(THESIS, "Chapter4", "chapter4.tex")).read()
    ch6 = open(os.path.join(THESIS, "Chapter6", "chapter6.tex")).read()
    ab = open(os.path.join(THESIS, "Abstract", "abstract.tex")).read()
    body = ch5 + ch4 + ch6 + ab

    # ---- 4.3.3 泄漏审计表 ----
    claim("Cora CN 修正后", heur("cora", "CN").mean(), 0.6988)
    claim("Cora Jaccard 修正后", heur("cora", "Jaccard").mean(), 0.6993)
    claim("Citeseer CN 修正后", heur("citeseer", "CN").mean(), 0.6488)
    claim("Cora 度积 修正后", heur("cora", "degree-product").mean(), 0.5100)
    claim("Citeseer 度积 修正后", heur("citeseer", "degree-product").mean(), 0.5044)

    # ---- 5.2 协议影响 ----
    claim("Cora CN 标准差", heur("cora", "CN").std(ddof=1), 0.0090)
    claim("Citeseer CN 原采样器", 0.6514, 0.6514, 0.0001)   # 来自 legacy 表，见下
    legacy = json.load(open("results/repeated/citeseer_module4_ab.json"))
    claim("Citeseer CN legacy", float(np.mean(legacy["CN|B"]["auc"])), 0.6514)
    claim("Cora CN legacy", float(np.mean(json.load(open(
        "results/repeated/cora_module4_ab.json"))["CN|B"]["auc"])), 0.6986)

    # ---- 5.3 主结果 ----
    claim("Cora 最弱嵌入", min(emb("cora", m).mean() for m in EMB), 0.7953)
    claim("Cora 最强启发式", max(heur("cora", m).mean() for m in HEUR), 0.6997)
    claim("Citeseer 最弱嵌入", min(emb("citeseer", m).mean() for m in EMB), 0.6916)
    claim("Citeseer 最强启发式", max(heur("citeseer", m).mean() for m in HEUR), 0.6499)
    claim("Cora DeepWalk A", emb("cora", "DeepWalk", "A").mean(), 0.7967)
    claim("Cora DeepWalk B", emb("cora", "DeepWalk").mean(), 0.8016)

    d = emb("cora", "Ours Jaccard") - heur("cora", "CN")
    claim("Cora Jaccard vs CN 差值", d.mean(), 0.1014, 0.0015)
    d2 = emb("citeseer", "Ours Jaccard") - heur("citeseer", "CN")
    claim("Citeseer Jaccard vs CN 差值", d2.mean(), 0.0474, 0.0015)

    # ---- 5.3 AP ----
    claim("Cora 最强启发式 AP", max(heur("cora", m, metric="ap").mean() for m in HEUR), 0.7007)
    claim("Cora 最弱嵌入 AP", min(emb("cora", m, metric="ap").mean() for m in EMB), 0.8612)
    claim("Citeseer 最强启发式 AP", max(heur("citeseer", m, metric="ap").mean() for m in HEUR), 0.6515)
    claim("Citeseer 最弱嵌入 AP", min(emb("citeseer", m, metric="ap").mean() for m in EMB), 0.7903)
    claim("Cora N2V-DFS AP 第一", emb("cora", "Node2Vec DFS", metric="ap").mean(), 0.8683)

    # ---- 5.4 加权 vs DeepWalk ----
    for ds, m, delta, p, wins in (("cora", "Ours Jaccard", -0.0013, 0.21, 5),
                                  ("cora", "Ours RA", -0.0009, 0.42, 5),
                                  ("citeseer", "Ours Jaccard", 0.0022, 0.26, 6),
                                  ("citeseer", "Ours RA", 0.0010, 0.54, 7),
                                  ("cora", "Ours Jaccard+Node2Vec", 0.0035, 0.009, 9),
                                  ("citeseer", "Ours Jaccard+Node2Vec", 0.0032, 0.087, 8)):
        x, y = emb(ds, m), emb(ds, "DeepWalk")
        diff = (x - y).mean()
        t, pv = ttest_rel(x, y)
        claim(f"{ds} {m} Δ", diff, delta, 0.0006)
        claim(f"{ds} {m} p", pv, p, 0.006)
        claim(f"{ds} {m} 胜场", int((x > y).sum()), wins, 0.001)

    claim("Cora 三权重跨度", max(emb("cora", m).mean() for m in
                                 ("Ours Jaccard", "Ours RA", "Ours AA")) -
          min(emb("cora", m).mean() for m in ("Ours Jaccard", "Ours RA", "Ours AA")), 0.0016, 0.0008)
    claim("Cora N2V-DFS 无加权", emb("cora", "Node2Vec DFS").mean(), 0.8058)
    claim("Cora 变体标准差", emb("cora", "Ours Jaccard+Node2Vec").std(ddof=1), 0.0125, 0.001)
    claim("Cora DeepWalk 标准差", emb("cora", "DeepWalk").std(ddof=1), 0.0125, 0.001)

    # ---- 5.5 排序指标 ----
    h10 = [emb(ds, m, metric="hits10").mean() for ds in ("cora",) for m in EMB]
    claim("Cora Hits@10 最低", min(h10), 0.471, 0.001)
    claim("Cora Hits@10 最高", max(h10), 0.481, 0.001)
    mrr = [emb("cora", m, metric="mrr").mean() for m in EMB]
    claim("Cora MRR 最低", min(mrr), 0.275, 0.001)
    claim("Cora MRR 最高", max(mrr), 0.301, 0.001)
    h10c = [emb("citeseer", m, metric="hits10").mean() for m in EMB]
    claim("Citeseer Hits@10 最低", min(h10c), 0.404, 0.001)
    claim("Citeseer Hits@10 最高", max(h10c), 0.420, 0.001)
    mrrс = [emb("citeseer", m, metric="mrr").mean() for m in EMB]
    claim("Citeseer MRR 最低", min(mrrс), 0.244, 0.001)
    claim("Citeseer MRR 最高", max(mrrс), 0.254, 0.001)

    # ---- 5.6 耗时 ----
    for ds, lo, hi in (("cora", 16, 20), ("citeseer", 17, 20)):
        secs = [np.mean([s["methods"][m]["sec"] for s in state(ds).values()]) for m in EMB]
        claim(f"{ds} 最快", min(secs), lo, 0.6)
        claim(f"{ds} 最慢", max(secs), hi, 0.6)

    # ---- 5.4.1 单划分脆弱性 ----
    cs = state("citeseer")
    seeds = sorted(cs, key=int)
    oj = [cs[x]["methods"]["Ours Jaccard"]["B"]["auc"] for x in seeds]
    dw = [cs[x]["methods"]["DeepWalk"]["B"]["auc"] for x in seeds]
    claim("Citeseer 加权胜场", int(sum(a > b for a, b in zip(oj, dw))), 6, 0.001)
    claim("Citeseer split3 加权", oj[2], 0.7134)
    claim("Citeseer split3 DW", dw[2], 0.7032)
    claim("Citeseer split1 加权", oj[0], 0.6847)
    claim("Citeseer split1 DW", dw[0], 0.6911)
    co = state("cora")
    csd = sorted(co, key=int)
    dw_c = [co[x]["methods"]["DeepWalk"]["B"]["auc"] for x in csd]
    claim("Cora DW 最低", min(dw_c), 0.7764)
    claim("Cora DW 最高", max(dw_c), 0.8214)
    claim("Citeseer DW 最低", min(dw), 0.6811)
    claim("Citeseer DW 最高", max(dw), 0.7059)

    # ---- Facebook 主结果（协议 A / B） ----
    fbs = state("facebook")
    fseeds = sorted(fbs, key=int)
    fb_emb = {m: np.array([fbs[x]["methods"][m]["B"]["auc"] for x in fseeds]) for m in EMB}
    fb_heur = {m: np.array([fbs[x]["heur"][m]["B"]["auc"] for x in fseeds]) for m in HEUR}
    claim("FB 嵌入最低 B", min(v.mean() for v in fb_emb.values()), 0.9775)
    claim("FB 嵌入最高 B", max(v.mean() for v in fb_emb.values()), 0.9787)
    claim("FB RA B", fb_heur["RA"].mean(), 0.9779)
    claim("FB RA A", np.mean([fbs[x]["heur"]["RA"]["A"]["auc"] for x in fseeds]), 0.9927)
    claim("FB AA A", np.mean([fbs[x]["heur"]["AA"]["A"]["auc"] for x in fseeds]), 0.9915)
    claim("FB 最佳嵌入 A", max(np.mean([fbs[x]["methods"][m]["A"]["auc"] for x in fseeds]) for m in EMB), 0.9881)
    claim("FB 度积 A", np.mean([fbs[x]["heur"]["degree-product"]["A"]["auc"] for x in fseeds]), 0.8303)
    claim("FB 度积 B", fb_heur["degree-product"].mean(), 0.5482)
    claim("FB DW vs RA A Δ", np.mean([fbs[x]["methods"]["DeepWalk"]["A"]["auc"] - fbs[x]["heur"]["RA"]["A"]["auc"] for x in fseeds]), -0.0060, 0.0008)
    claim("FB DW vs RA B Δ", (fb_emb["DeepWalk"] - fb_heur["RA"]).mean(), -0.0003, 0.0006)
    claim("FB OJ vs DW B Δ", (fb_emb["Ours Jaccard"] - fb_emb["DeepWalk"]).mean(), 0.0011, 0.0006)
    t, pv = ttest_rel(fb_emb["DeepWalk"], fb_heur["RA"])
    claim("FB DW vs RA p", pv, 0.30, 0.03)

    # ---- 5.4.2 超参数敏感性 ----
    def hyper(ds, axis, value):
        d = json.load(open(f"results/clean/hyper_{ds}_{axis}.json"))["runs"][f"{axis}={value}"]
        return np.mean(d)

    claim("Cora gamma0.5", hyper("cora", "gamma", 0.5), 0.8017)
    claim("Cora gamma4", hyper("cora", "gamma", 4.0), 0.7950)
    claim("Citeseer gamma0.5", hyper("citeseer", "gamma", 0.5), 0.6973)
    claim("Citeseer gamma4", hyper("citeseer", "gamma", 4.0), 0.6903)
    claim("Cora beta0.05", hyper("cora", "beta", 0.05), 0.7998)
    claim("Cora beta1", hyper("cora", "beta", 1.0), 0.8022)
    claim("Cora beta5", hyper("cora", "beta", 5.0), 0.8031)
    claim("Citeseer beta1", hyper("citeseer", "beta", 1.0), 0.6971)
    claim("Cora dims32", hyper("cora", "dims", 32), 0.8029)
    claim("Cora dims128", hyper("cora", "dims", 128), 0.7987)

    # ---- 正文文字里确实出现这些数字 ----
    for s in ("0.6986 to 0.6988", "0.6991 to 0.6993", "+0.1014 and +0.0474",
              "46.3 and 21.7", "0.8002 against 0.8016", "0.8051 on Cora",
              "2.2 per cent", "389.6", "17{,}646", "0.9927", "0.9779", "0.8303"):
        claim_text("正文数字", body, s)

    # ---- 汇总 ----
    print(f"检查了 {checks} 项")
    if fails:
        print(f"\n❌ {len(fails)} 项不一致：")
        for f in fails:
            print("  -", f)
        sys.exit(1)
    print("✅ 全部一致")


if __name__ == "__main__":
    main()
