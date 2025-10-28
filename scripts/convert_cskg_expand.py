#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json, gc
from pathlib import Path
from collections import Counter

import pyarrow.parquet as pq


def norm(s): return str(s).strip().upper()


def read_train_prior(samples_path):
    pf = pq.ParquetFile(samples_path)
    pri = Counter()
    # 获取schema names（只需在第一次读取时）
    schema_names = None
    for rg in range(pf.num_row_groups):
        cols = ["target", "split"]
        # 第一次读取时获取schema names
        if schema_names is None:
            # 先读取一次来获取schema
            sample_t = pf.read_row_group(rg, columns=cols)
            schema_names = sample_t.schema.names
            t = sample_t
        else:
            # 后续可以直接读取
            t = pf.read_row_group(rg, columns=[c for c in cols if c in schema_names])

        tgt = t.column("target").to_pylist()
        spl = t.column("split").to_pylist() if "split" in schema_names else ["train"] * len(tgt)
        for y, sp in zip(tgt, spl):
            if sp == "train": pri[norm(y)] += 1
        del t
        gc.collect()
    return pri


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_cskg", required=True)  # 原始 cskg_masks.json
    ap.add_argument("--samples", required=True)  # next_ttp_samples*.parquet（含 split/target）
    ap.add_argument("--out_cskg", required=True)  # 输出的新 json
    ap.add_argument("--min_allow_k", type=int, default=3)
    ap.add_argument("--drop_self_loop", action="store_true")
    ap.add_argument("--topk_keep", type=int, default=5, help="每个节点保留的非自环边最多数量（0=不限）")
    args = ap.parse_args()

    g = json.loads(Path(args.in_cskg).read_text(encoding="utf-8"))
    action_mask = g.get("action_mask", {})
    mask = {norm(k): [norm(x) for x in (v or [])] for k, v in action_mask.items()}

    prior = read_train_prior(args.samples)
    global_rank = [c for c, _ in prior.most_common()]  # 全局从高到低
    nodes = sorted({norm(k) for k in mask.keys()} | set(global_rank))

    new_mask = {}
    for last in nodes:
        allow = mask.get(last, []).copy()

        # 1) 可选：去自环
        if args.drop_self_loop:
            allow = [a for a in allow if a != last]

        # 2) 可选：限制每个节点最多保留 topk 个非自环邻居
        if args.topk_keep > 0 and len(allow) > args.topk_keep:
            # 这里没有概率信息，就按训练全局 prior 排序近似裁剪
            allow = sorted(allow, key=lambda a: prior.get(a, 0), reverse=True)[:args.topk_keep]

        # 3) 保底：补齐到 min_allow_k
        seen = set(allow)
        for c in global_rank:
            if len(allow) >= args.min_allow_k: break
            if c == last or c in seen: continue
            allow.append(c);
            seen.add(c)

        # 4) 最终仍为空（极端情况）→ 至少放全局 Top-3
        if not allow:
            for c in global_rank:
                if c != last:
                    allow.append(c)
                if len(allow) >= max(3, args.min_allow_k): break

        new_mask[last] = allow

    out = dict(g)
    out["action_mask"] = new_mask
    out.setdefault("meta", {})
    out["meta"].update({
        "post_processed": True,
        "min_allow_k": args.min_allow_k,
        "drop_self_loop": bool(args.drop_self_loop),
        "topk_keep": args.topk_keep
    })
    Path(args.out_cskg).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] saved to {args.out_cskg}. examples:", list(new_mask.items())[:3])


if __name__ == "__main__":
    main()
