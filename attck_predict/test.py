# import pyarrow.parquet as pq, sys
#
# pf = pq.ParquetFile(r"..\data\uem\next_ttp_samples_balanced.parquet")
# print("cols:", pf.schema_arrow.names)
# for rg in range(min(1, pf.num_row_groups)):
#     t = pf.read_row_group(rg, columns=[c for c in ["history", "hist", "hist_ids", "target", "split", "ttp_seq"] if
#                                        c in pf.schema_arrow.names])
#     print("preview rows:", t.num_rows)
#     print(t)

# scripts/probe_selfloops_test.py
# import pyarrow.parquet as pq
#
# pf = pq.ParquetFile(r"..\data\uem\next_ttp_samples_balanced.parquet")
# tot = 0
# selfloop = 0
# for rg in range(pf.num_row_groups):
#     need = [c for c in ["history", "hist", "hist_ids", "target", "split"] if c in pf.schema_arrow.names]
#     t = pf.read_row_group(rg, columns=need)
#     if "split" not in t.schema.names: continue
#     for i in range(t.num_rows):
#         if t.column("split")[i].as_py() != "test": continue
#         # 取历史最后一个 token
#         if "history" in need:
#             hist = t.column("history")[i].as_py()
#         elif "hist" in need:
#             hist = t.column("hist")[i].as_py()
#         else:
#             hist = t.column("hist_ids")[i].as_py()
#         hist = [str(x) for x in (hist if isinstance(hist, list) else str(hist).split())]
#         if not hist: continue
#         last = hist[-1];
#         y = str(t.column("target")[i].as_py())
#         tot += 1
#         if last == y: selfloop += 1
# print("test samples:", tot, " | selfloops:", selfloop, f"({selfloop / max(1, tot):.4%})")

# !/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import gc
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


def norm_tok(s):
    return str(s).strip().upper() if s is not None else ""


def read_samples(parquet_path, split="test", max_rows=None):
    """返回列表[(last_tok, target_tok)], 并统计 train split 的先验频率"""
    pf = pq.ParquetFile(parquet_path)
    pairs = []
    prior = Counter()
    n_scanned = 0

    # 自动适配列名
    schema = set(pf.schema_arrow.names)
    hist_cols = [c for c in ["hist_ids", "history_ids", "history", "hist"] if c in schema]
    if not hist_cols:
        raise RuntimeError("No history-like column found.")
    target_col = "target" if "target" in schema else None
    if not target_col:
        raise RuntimeError("No `target` column in samples parquet.")
    split_col = "split" if "split" in schema else None

    for rg in range(pf.num_row_groups):
        cols = [target_col] + hist_cols + ([split_col] if split_col else [])
        t = pf.read_row_group(rg, columns=cols)
        tgt = t.column(target_col).to_pylist()
        sp = t.column(split_col).to_pylist() if split_col else ["train"] * len(tgt)

        # 尝试从多个历史字段里拿到“列表/空格串”
        def get_hist(i):
            for c in hist_cols:
                col = t.column(c).to_pylist()
                v = col[i]
                if v is None:
                    continue
                if isinstance(v, list):
                    return [norm_tok(x) for x in v if x is not None]
                # 字符串：按空格切
                s = str(v).replace(",", " ")
                arr = [w.strip() for w in s.split() if w.strip()]
                return [norm_tok(x) for x in arr]
            return []

        for i, y in enumerate(tgt):
            ytok = norm_tok(y)
            if sp[i] == "train":
                prior[ytok] += 1
            if split is not None and sp[i] != split:
                continue

            hist = get_hist(i)
            if not hist:
                continue

            last = hist[-1]
            pairs.append((last, ytok))
            n_scanned += 1
            if max_rows and n_scanned >= max_rows:
                break

        del t
        gc.collect()
        if max_rows and n_scanned >= max_rows:
            break

    return pairs, prior


def load_action_mask(cskg_json):
    g = json.loads(Path(cskg_json).read_text(encoding="utf-8"))
    raw = g.get("action_mask", {})
    mask = {norm_tok(k): [norm_tok(x) for x in (v or [])] for k, v in raw.items()}
    return mask


def mask_only_predict_acc(pairs, mask, prior=None, tie_break="prior"):
    """
    只用掩码做预测：|allow|==1 则输出那一个；否则：
      - prior: 选允许集合里先验最高的；并列随机
      - random: 在允许集合里等概率随机
    prior 可从训练 split 统计得到；缺省则退化为 random
    返回：acc、细化统计
    """
    if prior is None or len(prior) == 0:
        tie_break = "random"

    total = 0
    correct = 0
    only_y = 0
    allow_sizes = Counter()
    misses = 0
    miss_examples = Counter()

    for last, y in pairs:
        allow = mask.get(last, None)
        if not allow or len(allow) == 0:
            # 无规则 => 全放行（近似为没掩码），这里记为 miss
            misses += 1
            miss_examples[str([last])] += 1
            # 退化策略：等价于random over all classes，这里不计入acc
            continue

        L = len(allow)
        allow_sizes[L] += 1
        total += 1

        if L == 1:
            pred = allow[0]
            if pred == y:
                correct += 1
                only_y += 1
            continue

        # L>1：tie-break
        if tie_break == "prior":
            # 允许集合里先验最高（并列随机）
            best = -1;
            cand = []
            for a in allow:
                p = prior.get(a, 0)
                if p > best:
                    best = p;
                    cand = [a]
                elif p == best:
                    cand.append(a)
            pred = random.choice(cand) if cand else random.choice(allow)
        else:
            pred = random.choice(allow)

        if pred == y:
            correct += 1

    acc = correct / max(1, total)
    return {
        "acc": acc,
        "count": total,
        "correct": correct,
        "only_y": only_y,
        "allow_hist": dict(sorted(allow_sizes.items())),
        "allow_mean": sum(k * v for k, v in allow_sizes.items()) / max(1, sum(allow_sizes.values())),
        "miss": misses,
        "miss_examples": dict(miss_examples.most_common(10))
    }


def permute_keys(mask):
    """置换 last→allow 的键，但不改 allow 内容，用于对照实验"""
    keys = list(mask.keys())
    vals = [mask[k] for k in keys]
    random.shuffle(keys)
    return {k: v for k, v in zip(keys, vals)}


def remove_self_loops(mask):
    """去自环对照：对每个 last，移除 allow 中与 last 相同的项（避免空集时保留原样）"""
    out = {}
    for last, allow in mask.items():
        cleaned = [a for a in allow if a != last]
        out[last] = cleaned if cleaned else allow[:]  # 避免空
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--cskg", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--perm_rounds", type=int, default=3)
    args = ap.parse_args()

    random.seed(args.seed)

    pairs, prior = read_samples(args.samples, split=args.split,
                                max_rows=(args.max_rows if args.max_rows > 0 else None))
    print(f"Loaded pairs: {len(pairs)} | prior classes: {len(prior)}")

    mask = load_action_mask(args.cskg)

    # A) 是否“掩码直接给答案”？（|allow|==1 且 allow=={Y}）
    only_y_cnt = 0
    allow_hist = Counter()
    covered = 0
    for last, y in pairs:
        allow = mask.get(last, None)
        if not allow or len(allow) == 0:
            continue
        covered += 1
        L = len(allow);
        allow_hist[L] += 1
        if L == 1 and allow[0] == y:
            only_y_cnt += 1
    only_y_ratio = only_y_cnt / max(1, len(pairs))
    print(f"[Leak check] allow size histogram:", dict(sorted(allow_hist.items())))
    print(f"[Leak check] samples with |allow|==1 & allow=={{Y}}: {only_y_cnt}/{len(pairs)} "
          f"({only_y_ratio * 100:.2f}%) | covered={covered}/{len(pairs)}")

    # B) “只用掩码”的基线准确率（先验优先 / 随机）
    res_prior = mask_only_predict_acc(pairs, mask, prior=prior, tie_break="prior")
    res_rand = mask_only_predict_acc(pairs, mask, prior=None, tie_break="random")
    print(f"[Mask-only] acc(prior-tie)={res_prior['acc']:.4f} "
          f"| count={res_prior['count']}, only_y={res_prior['only_y']}")
    print(f"[Mask-only] acc(random-tie)={res_rand['acc']:.4f} "
          f"| count={res_rand['count']}, only_y={res_rand['only_y']}")
    print(f"[Mask-only] allow_mean={res_prior['allow_mean']:.2f}, allow_hist={res_prior['allow_hist']}")

    # C1) 键置换对照
    perm_accs = []
    for r in range(args.perm_rounds):
        pmask = permute_keys(mask)
        resp = mask_only_predict_acc(pairs, pmask, prior=prior, tie_break="prior")
        perm_accs.append(resp["acc"])
    if perm_accs:
        print(f"[Permuted keys] acc mean={sum(perm_accs) / len(perm_accs):.4f} | "
              f"samples={res_prior['count']} | rounds={len(perm_accs)}")

    # C2) 去自环对照
    no_self = remove_self_loops(mask)
    res_no_self = mask_only_predict_acc(pairs, no_self, prior=prior, tie_break="prior")
    print(f"[No self-loop] acc={res_no_self['acc']:.4f} | count={res_no_self['count']} "
          f"| allow_mean={res_no_self['allow_mean']:.2f} | allow_hist={res_no_self['allow_hist']}")

    # C3) target-removed（理论检验：把真值从 allow 里拿掉，观察上限）
    removed_hit = 0
    removed_total = 0
    for last, y in pairs:
        allow = mask.get(last, None)
        if not allow:
            continue
        if y in allow:
            removed_total += 1
            if len(allow) == 1:
                removed_hit += 1  # 一旦移除，allow 变空 ⇒ 绝不可能预测对
    print(f"[Target-removed thought experiment] cases_with_y_in_allow={removed_total}, "
          f"where |allow|==1={removed_hit}")


if __name__ == "__main__":
    main()
# 3:30 start
# 5:35
