"""
protocol_clean.py — 论文正式实验使用的「干净」评估协议
══════════════════════════════════════════════════════════════════════
2026-12-13 复核发现 week13 及更早的评估实现有三个缺陷，都会让 AUC 偏高：

  缺陷 1（最严重）负样本从「训练图的非边」里抽，看不见被藏起的测试正边。
      稠密图上很严重：Facebook 每次划分 17,646 个测试负样本里有 389.6 个
      其实是被藏起来的真边（2.21%）。
  缺陷 2  训练负样本与测试负样本各自独立采样，同一批负样本可能同时出现在
      两边，让分类器在测试时「见过」这些配对。
  缺陷 3  原图自环未清理（Citeseer 有 124 条），会进入训练图与候选边。

本模块的约定（论文第四章写的就是这套约定）：

  · 负样本一律从完整原图的非边里抽：full_keys（含被藏起的测试正边）全部排除；
  · 先抽测试负样本，再抽训练负样本并显式排除前者，两者互斥；
  · 节点、边、度数分桶一律按字符串排序，采样只用 numpy RandomState，
    不依赖 PYTHONHASHSEED，跨进程逐位可复现；
  · 自环在构图阶段直接丢弃；
  · 节点对象原样保留（Cora/Citeseer 是字符串，Facebook 是整数），只在
    排序与建键时按 str 比较。

协议 A = 均匀随机负样本；协议 B = 60 等频度数桶匹配负样本。
两套负样本共用同一批训练/测试正边划分，便于配对比较。

实现与 2026-12-12 审计包 protocol_b.py 对齐：同样的排序、同样的抽样顺序，
因此两边的启发式基线数值可以逐位核对（week14_clean_protocol.py --heur-only）。
"""

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

Edge = Tuple[object, object]
EdgeKey = Tuple[str, str]


# ══════════════════════════════════════════════════════════════════════
# 1. 排序与键
# ══════════════════════════════════════════════════════════════════════

def edge_key(u: object, v: object) -> EdgeKey:
    """无向边的规范键：按字符串排序，不受节点原始类型与哈希顺序影响。"""
    su, sv = str(u), str(v)
    return (su, sv) if su <= sv else (sv, su)


def ordered_pair(u: object, v: object) -> Edge:
    """返回按 edge_key 排好序的节点对象对。"""
    return (u, v) if str(u) <= str(v) else (v, u)


def canonical_edges(G) -> Tuple[List[EdgeKey], Dict[EdgeKey, Edge]]:
    """把图转成 {键: 节点对}，丢弃自环与重复边。返回 (排序键列表, 映射)。"""
    pairs: Dict[EdgeKey, Edge] = {}
    for u, v in G.edges():
        if u == v:
            continue
        k = edge_key(u, v)
        if k not in pairs:
            pairs[k] = ordered_pair(u, v)
    return sorted(pairs), pairs


# ══════════════════════════════════════════════════════════════════════
# 2. 度数分桶
# ══════════════════════════════════════════════════════════════════════

def degrees_from_edges(nodes: Sequence[object], edges: Sequence[Edge]) -> Dict[object, int]:
    deg = {n: 0 for n in nodes}
    for u, v in edges:
        deg[u] = deg.get(u, 0) + 1
        deg[v] = deg.get(v, 0) + 1
    return deg


def degree_buckets(degrees: Dict[object, int], n_buckets: int = 60):
    """按 (度数, 字符串) 排序后切等频桶。返回 (桶列表, 节点→桶号)。"""
    ordered = sorted(degrees, key=lambda n: (degrees[n], str(n)))
    k = min(n_buckets, max(1, len(ordered)))
    chunks = np.array_split(np.array(ordered, dtype=object), k)
    buckets = [b for b in chunks if len(b) > 0]
    bucket_of = {n: i for i, b in enumerate(buckets) for n in b}
    return buckets, bucket_of


# ══════════════════════════════════════════════════════════════════════
# 3. 负样本采样
# ══════════════════════════════════════════════════════════════════════

def sample_random_negatives(
    nodes: Sequence[object],
    full_keys: Set[EdgeKey],
    n_samples: int,
    seed: int,
    exclude: Optional[Set[EdgeKey]] = None,
    max_tries_per_sample: int = 200,
) -> List[Edge]:
    """从完整原图的非边中均匀抽负样本（严格排除 full_keys 中的任何边）。"""
    blocked = set(full_keys) | set(exclude or ())
    ordered = list(nodes)
    n_nodes = len(ordered)
    rng = np.random.RandomState(seed)
    out: List[Edge] = []
    seen: Set[EdgeKey] = set()
    max_tries = max(2000, n_samples * max_tries_per_sample)
    tries = 0
    while len(out) < n_samples and tries < max_tries:
        tries += 1
        i = int(rng.randint(0, n_nodes))
        j = int(rng.randint(0, n_nodes))
        if i == j:
            continue
        u, v = ordered[i], ordered[j]
        k = edge_key(u, v)
        if k in blocked or k in seen:
            continue
        seen.add(k)
        out.append(ordered_pair(u, v))
    return out


def sample_degree_matched(
    nodes: Sequence[object],
    train_edges: Sequence[Edge],
    positives: Sequence[Edge],
    full_keys: Set[EdgeKey],
    n_samples: Optional[int] = None,
    seed: int = 42,
    n_buckets: int = 60,
    exclude: Optional[Set[EdgeKey]] = None,
    max_tries_per_sample: int = 200,
) -> List[Edge]:
    """度数匹配负样本：正样本两端各自从同度数桶取候选节点，再排除已知边。"""
    if n_samples is None:
        n_samples = len(positives)
    ordered = list(nodes)
    deg = degrees_from_edges(ordered, train_edges)
    buckets, bucket_of = degree_buckets(deg, n_buckets=n_buckets)
    blocked = set(full_keys) | set(exclude or ())
    rng = np.random.RandomState(seed)
    out: List[Edge] = []
    seen: Set[EdgeKey] = set()
    src = [ordered_pair(u, v) for u, v in positives]
    if not src:
        return []
    idx = 0
    tries = 0
    max_tries = max(2000, n_samples * max_tries_per_sample)
    all_nodes = np.array(ordered, dtype=object)
    while len(out) < n_samples and tries < max_tries:
        u, v = src[idx % len(src)]
        idx += 1
        tries += 1
        bu = buckets[bucket_of[u]]
        bv = buckets[bucket_of[v]]
        cu = rng.choice(bu) if len(bu) > 1 else rng.choice(all_nodes)
        cv = rng.choice(bv) if len(bv) > 1 else rng.choice(all_nodes)
        if str(cu) == str(cv):
            continue
        k = edge_key(cu, cv)
        if k in blocked or k in seen:
            continue
        seen.add(k)
        out.append(ordered_pair(cu, cv))
    return out


# ══════════════════════════════════════════════════════════════════════
# 4. 划分 + 审计
# ══════════════════════════════════════════════════════════════════════

def clean_split(G, test_ratio: float = 0.2, seed: int = 42, n_buckets: int = 60) -> dict:
    """一次划分出 A/B 两套负样本；A/B 共用同一批训练/测试正边。"""
    keys, pairs = canonical_edges(G)
    nodes = sorted(G.nodes(), key=str)

    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(keys))
    n_test = int(len(keys) * test_ratio)
    test_keys = [keys[i] for i in perm[:n_test]]
    train_keys = [keys[i] for i in perm[n_test:]]
    test_pos = [pairs[k] for k in test_keys]
    train_pos = [pairs[k] for k in train_keys]

    full_keys = set(keys)
    test_neg_rand = sample_random_negatives(
        nodes, full_keys, len(test_pos), seed=seed + 10_000
    )
    train_neg_rand = sample_random_negatives(
        nodes, full_keys, len(train_pos), seed=seed + 20_000,
        exclude={edge_key(u, v) for u, v in test_neg_rand},
    )
    test_neg_deg = sample_degree_matched(
        nodes, train_pos, test_pos, full_keys,
        n_samples=len(test_pos), seed=seed + 30_000, n_buckets=n_buckets,
    )
    train_neg_deg = sample_degree_matched(
        nodes, train_pos, train_pos, full_keys,
        n_samples=len(train_pos), seed=seed + 40_000, n_buckets=n_buckets,
        exclude={edge_key(u, v) for u, v in test_neg_deg},
    )
    return {
        "seed": seed,
        "nodes": nodes,
        "train_pos": train_pos,
        "test_pos": test_pos,
        "train_neg_rand": train_neg_rand,
        "test_neg_rand": test_neg_rand,
        "train_neg_deg": train_neg_deg,
        "test_neg_deg": test_neg_deg,
        "n_edges": len(keys),
    }


def audit_split(split: dict) -> Dict[str, int]:
    """数泄漏：被藏起的测试正边出现在负样本里、训练/测试负样本重叠。"""
    tp = {edge_key(u, v) for u, v in split["test_pos"]}
    trp = {edge_key(u, v) for u, v in split["train_pos"]}
    out: Dict[str, int] = {}
    for tag in ("rand", "deg"):
        te = {edge_key(u, v) for u, v in split[f"test_neg_{tag}"]}
        trn = {edge_key(u, v) for u, v in split[f"train_neg_{tag}"]}
        out[f"test_pos_in_test_neg_{tag}"] = len(tp & te)
        out[f"test_pos_in_train_neg_{tag}"] = len(tp & trn)
        out[f"train_neg_in_test_neg_{tag}"] = len(trn & te)
        out[f"test_pos_in_train_pos_{tag}"] = len(tp & trp)
    return out
