#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ingest_cskg_json.py
提取当前的CSKG JSON（节点 + 单字词边/双字词边 + 掩码 + 元数据）并导出：
  - technique_index.json（技术标识符 -> 0..n-1）
  - ttp_transition.npy/csv（与索引对齐的单字词矩阵）
  - bigram_prior.json（可选，用于下一步插值）
  - next_mask_unigram.json
  - next_mask_bigram.json

除非进行可选的平滑/归一化处理，否则此步骤不会改变概率。
"""
import argparse
import json
import numpy as np
import os


def normalize_row(vec, eps=1e-12):
    s = float(vec.sum())
    if s <= eps:
        n = vec.shape[0]
        return np.ones(n) / n
    return vec / s


def build_index(nodes):
    # Keep the provided order
    t2i = {t: i for i, t in enumerate(nodes)}
    return t2i


def build_unigram_matrix(nodes, edges_unigram, drop_self=True, eps_add=0.0):
    n = len(nodes)
    idx = {t: i for i, t in enumerate(nodes)}
    M = np.zeros((n, n), dtype=float)
    # fill from edges
    for src, outs in edges_unigram.items():
        si = idx[src]
        for e in outs:
            t = e["to"];
            p = float(e["p"])
            if t not in idx:
                continue
            ti = idx[t]
            if drop_self and ti == si:
                continue
            M[si, ti] += p
    # row-wise normalization & optional epsilon smoothing
    for si in range(n):
        row = M[si]
        # zero negative
        row[row < 0] = 0.0
        if eps_add > 0.0:
            # add eps equally to allowed targets (respect drop_self)
            allowed = np.ones(n, dtype=bool)
            if drop_self: allowed[si] = False
            k = int(allowed.sum())
            if k > 0:
                add = np.zeros(n);
                add[allowed] = eps_add / k
                row = row * max(1.0 - eps_add, 0.0) + add
                M[si] = row
        M[si] = normalize_row(M[si])
    return M


def build_bigram_prior(nodes, edges_bigram, drop_self=True, eps_add=0.0):
    idx = {t: i for i, t in enumerate(nodes)}
    n = len(nodes)
    out = {}
    for pair, outs in edges_bigram.items():
        vec = np.zeros(n, dtype=float)
        for e in outs:
            t = e["to"];
            p = float(e["p"])
            if t not in idx: continue
            ti = idx[t]
            vec[ti] += p
        # drop_self is ambiguous for bigram → we keep as-is (usually next != current)
        if eps_add > 0.0:
            add = np.ones(n) * (eps_add / n)
            vec = vec * max(1.0 - eps_add, 0.0) + add
        vec = normalize_row(vec)
        out[pair] = vec.tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True, help="Path to CSKG JSON")
    ap.add_argument("--outdir", required=True, help="Output directory for exported files")
    ap.add_argument("--smooth_eps", type=float, default=None,
                    help="Override epsilon_for_added_edges; default=from meta")
    args = ap.parse_args()

    with open(args.in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    nodes = data["nodes"]
    edges_unigram = data.get("edges_unigram", {})
    edges_bigram = data.get("edges_bigram", {})
    meta = data.get("meta", {})
    drop_self = bool(meta.get("drop_self", True))
    eps_add = float(meta.get("epsilon_for_added_edges", 0.0)) if args.smooth_eps is None else float(args.smooth_eps)
    lambda_bigram = float(meta.get("lambda_bigram", 0.7))

    os.makedirs(args.outdir, exist_ok=True)

    # 1) technique_index.json
    t2i = build_index(nodes)
    with open(os.path.join(args.outdir, "technique_index.json"), "w", encoding="utf-8") as f:
        json.dump(t2i, f, indent=2, ensure_ascii=False)

    # 2) ttp_transition (unigram only, aligned)
    M = build_unigram_matrix(nodes, edges_unigram, drop_self=drop_self, eps_add=eps_add)
    np.save(os.path.join(args.outdir, "ttp_transition.npy"), M)
    # also write CSV for inspection
    with open(os.path.join(args.outdir, "ttp_transition.csv"), "w", encoding="utf-8") as f:
        for r in M:
            f.write(",".join(f"{x:.10f}" for x in r) + "\n")

    # 3) bigram prior (preserved for next step)
    bigram_prior = build_bigram_prior(nodes, edges_bigram, drop_self=drop_self, eps_add=eps_add)
    with open(os.path.join(args.outdir, "bigram_prior.json"), "w", encoding="utf-8") as f:
        json.dump({"lambda_bigram": lambda_bigram, "prior": bigram_prior, "index": t2i}, f, indent=2,
                  ensure_ascii=False)

    # 4) export masks
    with open(os.path.join(args.outdir, "next_mask_unigram.json"), "w", encoding="utf-8") as f:
        json.dump(data.get("action_mask_unigram", {}), f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.outdir, "next_mask_bigram.json"), "w", encoding="utf-8") as f:
        json.dump(data.get("action_mask_bigram", {}), f, indent=2, ensure_ascii=False)

    print("Exported:")
    print(" - technique_index.json")
    print(" - ttp_transition.npy / .csv")
    print(" - bigram_prior.json")
    print(" - next_mask_unigram.json")
    print(" - next_mask_bigram.json")


if __name__ == "__main__":
    main()
