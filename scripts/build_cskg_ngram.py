#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import ast
import gc
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

TID_RE = re.compile(r"T\d{4}(?:\.\d+)?", re.I)


def clean_tid(tok):
    if tok is None: return ""
    s = str(tok).strip().upper().strip("[](){}',\" \t")
    m = TID_RE.search(s)
    return m.group(0) if m else s


def parse_hist_any(x):
    if x is None: return []
    if isinstance(x, (list, tuple)):
        out = [clean_tid(t) for t in x]
        return [t for t in out if TID_RE.fullmatch(t)]
    s = str(x).strip()
    if " " in s and not (s.startswith("[") and s.endswith("]")):
        out = [clean_tid(t) for t in s.split()]
        return [t for t in out if TID_RE.fullmatch(t)]
    if s.startswith("[") and s.endswith("]"):
        for loader in (json.loads, ast.literal_eval):
            try:
                arr = loader(s)
                out = [clean_tid(t) for t in arr]
                out = [t for t in out if TID_RE.fullmatch(t)]
                if out: return out
            except Exception:
                pass
    found = TID_RE.findall(s)
    if found: return [t.upper() for t in found]
    return []


def topk_items(cnt: Counter, k: int):
    return [x for (x, c) in cnt.most_common(k)]


def build_probs_from_counts(counts: dict, key, drop_self_token=None,
                            min_branch=3, epsilon=0.05,
                            filler_pool=None, topk_observed=None):
    """
    对给定 key 的目标计数做：
    - 去自环（可选）
    - 观测边 Top-K（可选）
    - 概率归一化：观测边总质量 = (1-ε)，补边总质量 = ε
    - 至少 min_branch 个分支，若不足从 filler_pool 里补齐（不与已有重复）
    返回：[(to, p), ...]，按 p 降序
    """
    obs = counts.get(key, {})
    obs_cnt = Counter(obs)

    # 去自环
    if drop_self_token is not None and drop_self_token in obs_cnt:
        del obs_cnt[drop_self_token]

    # 观测 Top-K
    if topk_observed is not None and topk_observed > 0:
        obs_items = obs_cnt.most_common(topk_observed)
        obs_cnt = Counter(dict(obs_items))

    total_obs = sum(obs_cnt.values())
    edges = []
    if total_obs > 0:
        for to, c in obs_cnt.items():
            p = (1.0 - epsilon) * (c / total_obs)
            edges.append((to, p))

    # 补足到 min_branch
    have = set(t for t, _ in edges)
    if filler_pool:
        for t in filler_pool:
            if len(edges) >= min_branch: break
            if t in have: continue
            edges.append((t, 0.0))  # 占位，等会儿分配 ε
            have.add(t)

    # 把 ε 按补边均分；若没有补边，则把 ε 按观测边比例加回去
    k_filler = sum(1 for _, p in edges if p == 0.0)
    if k_filler > 0:
        add = epsilon / k_filler
        edges = [(t, (p if p > 0 else add)) for (t, p) in edges]
    else:
        # 没有补边：把 ε 按已有边等比分给它们
        if edges:
            add = epsilon / len(edges)
            edges = [(t, p + add) for (t, p) in edges]

    # 归一化 & 排序
    s = sum(p for _, p in edges)
    if s > 0:
        edges = [(t, p / s) for (t, p) in edges]
    edges.sort(key=lambda x: x[1], reverse=True)
    return edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", type=int, default=2, help="n-gram 阶数，默认 2")
    ap.add_argument("--min_branch", type=int, default=3)
    ap.add_argument("--drop_self", action="store_true")
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--topk_observed", type=int, default=3, help="每个 key 仅保留观测最多的 K 条边；0 或缺省表示不过滤")
    ap.add_argument("--lambda_bigram", type=float, default=0.7, help="回退插值权重：P = λ*P2 + (1-λ)*P1")
    ap.add_argument("--respect_base", type=str, default="", help="可选：给定一个已有 CSKG JSON，用其节点集/候选集做兜底")
    args = ap.parse_args()

    pf = pq.ParquetFile(args.samples)
    cols = ["split", "history", "hist", "target"]
    avail = [c for c in cols if c in pf.schema_arrow.names]

    # 统计
    uni = defaultdict(lambda: defaultdict(int))  # last1 -> next -> cnt
    bi = defaultdict(lambda: defaultdict(int))  # (last2,last1) -> next -> cnt
    next_global = Counter()
    nodes = set()

    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=avail)
        data = {c: t.column(c).to_pylist() for c in avail}
        n = len(next(iter(data.values()))) if data else 0
        for i in range(n):
            sp = (data.get("split") or ["train"] * n)[i]
            if args.split != "all" and sp != args.split:
                continue
            y = clean_tid((data.get("target") or [None] * n)[i])
            hist = parse_hist_any((data.get("history") or data.get("hist") or [None] * n)[i])
            if not y or not hist: continue
            nodes.add(y)
            nodes.update(hist)
            next_global[y] += 1

            last1 = hist[-1]
            uni[last1][y] += 1
            if len(hist) >= 2 and args.order >= 2:
                last2 = hist[-2]
                bi[(last2, last1)][y] += 1
        del t, data
        gc.collect()

    # 兜底候选池（热门 next）
    filler_pool = topk_items(next_global, args.min_branch * 2)

    # 可选：加载基础 CSKG 覆盖节点集
    base = {}
    if args.respect_base:
        base = json.loads(Path(args.respect_base).read_text(encoding="utf-8"))
        for s in base.get("nodes", []):
            nodes.add(str(s).upper())

    nodes = sorted(nodes)

    # 构建一阶/二阶边
    edges_uni = {}
    for last1 in nodes:
        drop_token = last1 if args.drop_self else None
        edges = build_probs_from_counts(uni, last1, drop_self_token=drop_token,
                                        min_branch=args.min_branch, epsilon=args.epsilon,
                                        filler_pool=filler_pool, topk_observed=(args.topk_observed or None))
        if edges:
            edges_uni[last1] = [{"to": t, "p": float(p)} for (t, p) in edges]

    edges_bi = {}
    if args.order >= 2:
        keys_bi = set(bi.keys())
        # 同时保证所有（last2,last1）对都有分支：遍历节点对
        for l2 in nodes:
            for l1 in nodes:
                key = (l2, l1)
                drop_token = l1 if args.drop_self else None
                edges = build_probs_from_counts(bi, key, drop_self_token=drop_token,
                                                min_branch=args.min_branch, epsilon=args.epsilon,
                                                filler_pool=filler_pool, topk_observed=(args.topk_observed or None))
                if edges:
                    edges_bi[f"{l2}||{l1}"] = [{"to": t, "p": float(p)} for (t, p) in edges]

    # action_mask（按概率降序）
    mask_uni = {k: [e["to"] for e in v] for k, v in edges_uni.items()}
    mask_bi = {k: [e["to"] for e in v] for k, v in edges_bi.items()} if edges_bi else {}

    out = {
        "nodes": nodes,
        "edges_unigram": edges_uni,
        "edges_bigram": edges_bi,
        "action_mask_unigram": mask_uni,
        "action_mask_bigram": mask_bi,
        "meta": {
            "order": 2 if edges_bi else 1,
            "min_branch": args.min_branch,
            "drop_self": bool(args.drop_self),
            "epsilon_for_added_edges": args.epsilon,
            "topk_observed": args.topk_observed,
            "backoff": "interpolate",
            "lambda_bigram": args.lambda_bigram,
            "note": "P = lambda_bigram * P_bigram + (1-lambda_bigram) * P_unigram；均做温度/ε归一处理后再插值；补边均分ε"
        }
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] write => {Path(args.out).resolve()} | order={out['meta']['order']} | nodes={len(nodes)} "
          f"| uni={len(edges_uni)} | bi={len(edges_bi)}")


if __name__ == "__main__":
    main()
