#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

TID_RE = re.compile(r"T\d{4}(?:\.\d+)?", re.I)


def clean_tid(tok: str) -> str:
    if tok is None: return ""
    s = str(tok).strip().upper().strip("[](){}',\" \t")
    m = TID_RE.search(s)
    return m.group(0) if m else s


def parse_hist_any(x):
    """把 history/hist/数组/字符串 解析成 tid 列表；若是以空格拼接的字符串也能识别"""
    if x is None: return []
    if isinstance(x, (list, tuple)):
        out = [clean_tid(t) for t in x]
        return [t for t in out if TID_RE.fullmatch(t)]
    s = str(x).strip()
    # 常见：空格拼接
    if " " in s and not (s.startswith("[") and s.endswith("]")):
        out = [clean_tid(t) for t in s.split()]
        return [t for t in out if TID_RE.fullmatch(t)]
    # JSON or python literal list
    if s.startswith("[") and s.endswith("]"):
        for loader in (json.loads, ast.literal_eval):
            try:
                arr = loader(s)
                out = [clean_tid(t) for t in arr]
                out = [t for t in out if TID_RE.fullmatch(t)]
                if out: return out
            except Exception:
                pass
    # 从字符串中抓取
    found = TID_RE.findall(s)
    if found: return [t.upper() for t in found]
    return []


def softmax(z):
    z = np.array(z, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(z)
    s = e.sum()
    return e / s if s > 0 else np.ones_like(z) / len(z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="next_ttp_*_change_only.parquet（含 split/history/target）")
    ap.add_argument("--cskg_json", required=True, help="CSKG json（含 action_mask，可选 edges 概率）")
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"], help="评估哪个 split")
    ap.add_argument("--rank", default="edges", choices=["edges", "uniform"],
                    help="edges: 用 edges[last] 的概率排序；uniform: 允许集内均匀")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--include_target", type=int, default=0,
                    help="是否把真实标签强制加入允许集（0/1），默认0=不强加（更接近纯CSKG）")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="若 rank=edges，给边概率加温度softmax( log(p)/T ), T<1更尖锐")
    args = ap.parse_args()

    # 读取 CSKG
    g = json.loads(Path(args.cskg_json).read_text(encoding="utf-8"))
    action_mask = g.get("action_mask", {}) or {}
    edges = g.get("edges", {}) or {}
    # 统一成大写键
    action_mask = {str(k).upper(): [str(x).upper() for x in (v or [])] for k, v in action_mask.items()}
    edges = {str(k).upper(): [{"to": str(e["to"]).upper(), "p": float(e.get("p", 0.0))} for e in v]
             for k, v in edges.items()}

    # 按 last 给一个 “候选集合 + 排名分数”
    def allow_and_scores(last_tok: str):
        key = str(last_tok).upper()
        allow = set()
        score_map = {}

        if args.rank == "edges" and key in edges and len(edges[key]) > 0:
            # 用 edges 概率
            to_list = edges[key]
            # 有些 CSKG 只列出了若干 top 转移，剩余视作 0
            # 只要 ensure 是正数集合再归一化即可
            tos = [e["to"] for e in to_list]
            ps = [max(1e-12, e.get("p", 0.0)) for e in to_list]
            # temperature 重标定
            logits = np.log(ps) / max(1e-9, args.temperature)
            probs = softmax(logits)
            for t, p in zip(tos, probs):
                allow.add(t)
                score_map[t] = float(p)
            # 若 action_mask 也有额外候选，但 edges 没列概率，可以给极小分以避免完全丢失
            extra = set(action_mask.get(key, [])) - allow
            if extra:
                tiny = 1e-12
                for t in extra:
                    allow.add(t)
                    score_map[t] = tiny
                # 重新规一化
                s = sum(score_map.values())
                if s > 0:
                    for t in list(score_map.keys()):
                        score_map[t] = score_map[t] / s
        else:
            # uniform：只用 action_mask；没有则 allow 为空
            cand = action_mask.get(key, [])
            for t in cand:
                allow.add(t)
                score_map[t] = 1.0 / len(cand) if cand else 0.0

        return list(allow), score_map

    # 读取样本
    pf = pq.ParquetFile(str(args.samples), memory_map=False)
    want_split = None if args.split == "all" else args.split

    tot = 0
    corr_top = Counter({1: 0, 3: 0, 5: 0})
    corr_ntop = Counter({1: 0, 3: 0, 5: 0})
    ntot = 0

    allow_hist = Counter()
    y_in_allow = 0
    missing_last_keys = 0
    random_tie_expect_sum = 0.0

    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg)
        cols = {c: t.column(c).to_pylist() for c in t.schema.names}
        H = cols.get("history") or cols.get("hist")
        Y = cols.get("target")
        SP = cols.get("split", ["train"] * len(Y))
        n = len(Y)

        for i in range(n):
            if want_split and SP[i] != want_split:
                continue
            hist = parse_hist_any(H[i])
            if not hist:  # 无历史无法取 last
                continue
            last = hist[-1]
            y = str(Y[i]).upper()

            allow, score_map = allow_and_scores(last)
            if args.include_target and y not in allow:
                allow.append(y)
                # 给一个极小分，避免完全排除
                if args.rank == "edges":
                    score_map[y] = max(score_map.get(y, 0.0), 1e-12)
                    s = sum(score_map.values())
                    if s > 0:
                        for k in list(score_map.keys()):
                            score_map[k] = score_map[k] / s
                else:
                    # uniform: 重新均分
                    if allow:
                        uni = 1.0 / len(allow)
                        for k in allow:
                            score_map[k] = uni

            if len(allow) == 0:
                missing_last_keys += 1
                continue

            allow_hist[len(allow)] += 1
            if y in allow: y_in_allow += 1

            # 期望随机 top1（均匀打破并列）
            random_tie_expect_sum += 1.0 / len(allow)

            # 排序取 topk
            # edges: 按 score_map 值降序；uniform: score_map 都一样 -> 相当于固定顺序（这里按字母序稳定）
            if args.rank == "edges":
                ranked = sorted(allow, key=lambda k: score_map.get(k, 0.0), reverse=True)
            else:
                ranked = sorted(allow)

            # 评估
            tot += 1
            for k in (1, 3, 5):
                predk = set(ranked[:min(k, len(ranked))])
                if y in predk: corr_top[k] += 1

            # 非自循环
            if last != y:
                ntot += 1
                for k in (1, 3, 5):
                    predk = set(ranked[:min(k, len(ranked))])
                    if y in predk: corr_ntop[k] += 1

    # 汇总
    out = {
        "mode": f"pure-CSKG[{args.rank}]",
        "split": args.split,
        "top1": corr_top[1] / max(1, tot),
        "top3": corr_top[3] / max(1, tot),
        "top5": corr_top[5] / max(1, tot),
        "top1_nonloop": corr_ntop[1] / max(1, ntot) if ntot > 0 else None,
        "top3_nonloop": corr_ntop[3] / max(1, ntot) if ntot > 0 else None,
        "top5_nonloop": corr_ntop[5] / max(1, ntot) if ntot > 0 else None,
        "eval_total": tot,
        "eval_nonloop": ntot,
        "allow_size_hist": dict(sorted(allow_hist.items())),
        "y_in_allow_ratio": y_in_allow / max(1, tot),
        "missing_last_keys": missing_last_keys,
        "expected_top1_random_tie": random_tie_expect_sum / max(1, tot),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

# 0.51左右
# python .\attck_predict\eval_pure_cskg.py --samples .\data\uem\next_ttp_synth_change_only_v2.parquet --cskg_json .\data\uem\cskg_masks_expanded.json --split test --rank edges --temperature 1.0 --include_target 0
# {
#   "mode": "pure-CSKG[edges]",
#   "split": "test",
#   "top1": 0.5124412180979775,
#   "top3": 1.0,
#   "top5": 1.0,
#   "top1_nonloop": 0.5124412180979775,
#   "top3_nonloop": 1.0,
#   "top5_nonloop": 1.0,
#   "eval_total": 43806,
#   "eval_nonloop": 43806,
#   "allow_size_hist": {
#     "3": 43806
#   },
#   "y_in_allow_ratio": 1.0,
#   "missing_last_keys": 0,
#   "expected_top1_random_tie": 0.33333333333353143
# }
