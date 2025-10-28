#!/usr/bin/env python3
# 从“去抖后的序列”或“样本窗口”构建一阶转移图（CSKG），并导出 Action Mask
import argparse
import gc
import json
from collections import defaultdict, Counter
from pathlib import Path

import pyarrow.parquet as pq


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_parquet", default="", help="sessions_ttp_seq.parquet（若有，优先使用）")
    ap.add_argument("--samples_parquet", default="", help="next_ttp_samples[_balanced].parquet（作为后备）")
    ap.add_argument("--min_count", type=int, default=5, help="最小转移计数阈值")
    ap.add_argument("--topk", type=int, default=20, help="每个源最多保留的后继数")
    ap.add_argument("--self_loop", action="store_true", help="是否允许自环")
    ap.add_argument("--out_json", required=True, help="输出 CSKG JSON（含转移和掩码）")
    return ap.parse_args()


def from_sequences(parquet_path):
    # 期望列：session_id, seq 或 hist_ids/history
    pf = pq.ParquetFile(parquet_path)
    C = Counter()
    uniq = set()
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg)
        cols = t.schema.names
        sess = t.column("session_id").to_pylist() if "session_id" in cols else [rg] * t.num_rows
        # 历史列表
        if "seq" in cols:
            lists = t.column("seq").to_pylist()
        elif "hist_ids" in cols:
            lists = t.column("hist_ids").to_pylist()
        elif "history_ids" in cols:
            lists = t.column("history_ids").to_pylist()
        elif "history" in cols:
            lists = [str(x).replace(",", " ").split() if x is not None else [] for x in t.column("history").to_pylist()]
        elif "ttp_seq" in cols:  # 添加对 ttp_seq 的支持
            lists = t.column("ttp_seq").to_pylist()
        else:
            raise KeyError("Need a sequence-like column (seq/hist_ids/history_ids/history).")
        for L in lists:
            L = [str(x) for x in L if x is not None]
            for a, b in zip(L, L[1:]):
                C[(a, b)] += 1
                uniq.add(a);
                uniq.add(b)
        del t;
        gc.collect()
    return C, uniq


def from_samples_windows(parquet_path):
    # 用窗口里的 history 推近似转移（会重复计数，但可接受）
    pf = pq.ParquetFile(parquet_path)
    C = Counter()
    uniq = set()
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["target", "hist_ids", "history", "history_ids"])
        targets = t.column("target").to_pylist()
        if "hist_ids" in t.schema.names:
            lists = t.column("hist_ids").to_pylist()
        elif "history_ids" in t.schema.names:
            lists = t.column("history_ids").to_pylist()
        else:
            lists = [str(x).replace(",", " ").split() if x is not None else [] for x in t.column("history").to_pylist()]
        for L, y in zip(lists, targets):
            L = [str(x) for x in L if x is not None]
            for a, b in zip(L, L[1:]):
                C[(a, b)] += 1
                uniq.add(a);
                uniq.add(b)
            if L:
                C[(str(L[-1]), str(y))] += 1
                uniq.add(str(y))
        del t;
        gc.collect()
    return C, uniq


def normalize_graph(C, uniq, min_count=5, topk=20, allow_self=False):
    adj = defaultdict(list)
    out_deg = defaultdict(int)
    for (a, b), c in C.items():
        if c < min_count: continue
        if not allow_self and a == b: continue
        adj[a].append((b, c))
        out_deg[a] += c
    # 归一化 & 截断
    graph = {}
    for a, lst in adj.items():
        lst.sort(key=lambda x: (-x[1], x[0]))
        lst = lst[:topk]
        tot = sum(c for _, c in lst)
        graph[a] = [{"to": b, "p": c / tot, "cnt": c} for b, c in lst if tot > 0]
    # 为每个节点生成掩码（可选：全 vocab，但更实用的是只给“可见后继”）
    masks = {a: [e["to"] for e in es] for a, es in graph.items()}
    return graph, masks


def main():
    args = parse_args()
    if args.seq_parquet and Path(args.seq_parquet).exists():
        C, uniq = from_sequences(args.seq_parquet)
    elif args.samples_parquet and Path(args.samples_parquet).exists():
        C, uniq = from_samples_windows(args.samples_parquet)
    else:
        raise SystemExit("Provide --seq_parquet or --samples_parquet")

    graph, masks = normalize_graph(C, uniq, min_count=args.min_count, topk=args.topk, allow_self=args.self_loop)
    out = {"nodes": sorted(list({*list(uniq)})), "edges": graph, "action_mask": masks,
           "meta": {"min_count": args.min_count, "topk": args.topk, "self_loop": bool(args.self_loop)}}
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] CSKG saved to {args.out_json}. nodes={len(out['nodes'])}, with_mask={len(out['action_mask'])}")


if __name__ == "__main__":
    main()
