# scripts/inspect_samples_and_cskg.py
# 用法:
#   python scripts/inspect_samples_and_cskg.py --samples .\data\uem\next_ttp_samples_balanced.parquet --cskg .\data\uem\cskg_masks.json --split test --max_rows 100000

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


def norm_tok(s):
    return str(s).strip().upper()


def ensure_list(x):
    if x is None: return []
    if isinstance(x, list): return x
    # 可能是空格/逗号分隔的字符串
    s = str(x).strip()
    if not s: return []
    # 尝试按逗号/空格切
    if "[" in s and "]" in s:
        # 可能是字符串化的列表
        try:
            obj = json.loads(s.replace("'", '"'))
            if isinstance(obj, list):
                return obj
        except Exception:
            pass
    # 兜底空格切
    return [t for t in s.replace(",", " ").split() if t]


def load_cskg(cskg_path):
    g = json.loads(Path(cskg_path).read_text(encoding="utf-8"))
    nodes = [norm_tok(n) for n in g.get("nodes", [])]
    edges = g.get("edges", {})
    edges_n = {norm_tok(k): [{"to": norm_tok(e["to"]), "p": e.get("p", 0.0), "cnt": e.get("cnt", 0)}]
               for k, vs in edges.items() for e in (vs if isinstance(vs, list) else [])}
    # action mask 归一化
    am_raw = g.get("action_mask", {})
    action_mask = {norm_tok(k): [norm_tok(v) for v in (vs or [])] for k, vs in am_raw.items()}
    meta = g.get("meta", {})
    return {"nodes": nodes, "edges": g.get("edges", {}), "edges_n": edges_n, "action_mask": action_mask, "meta": meta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--cskg", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--max_rows", type=int, default=100000, help="上限扫描行数（加速）")
    args = ap.parse_args()

    pf = pq.ParquetFile(args.samples)
    schema_cols = pf.schema_arrow.names
    print("== Parquet schema columns ==")
    print(schema_cols)

    # 识别可用字段
    hist_cols_pref = ["hist_ids", "history_ids", "history", "hist"]
    hist_cols = [c for c in hist_cols_pref if c in schema_cols]
    if not hist_cols:
        print("[ERR] 未找到 history 列（hist_ids/history_ids/history/hist）")
        return
    # 目标列
    target_col = "target" if "target" in schema_cols else None
    if not target_col:
        print("[ERR] 未找到 target 列")
        return
    split_col = "split" if "split" in schema_cols else None

    g = load_cskg(args.cskg)
    nodes = set(g["nodes"])
    am = g["action_mask"]
    all_allowed = set()
    for v in am.values(): all_allowed.update(v)

    # 计数器
    N = 0
    by_last = Counter()
    by_target = Counter()
    last_not_in_mask = Counter()
    target_not_in_allowed = 0
    allowed_size_hist = []
    sample_examples = []

    # 只扫部分行用于加速
    row_groups = list(range(pf.num_row_groups))
    random.shuffle(row_groups)

    for rg in row_groups:
        cols = [c for c in ["split", target_col] + hist_cols if c in schema_cols]
        t = pf.read_row_group(rg, columns=cols)
        n = t.num_rows
        for i in range(n):
            if N >= args.max_rows: break
            sp = t.column("split")[i].as_py() if split_col else "train"
            if args.split != "all" and sp != args.split:
                continue
            # 取 history
            hist = None
            for c in hist_cols:
                hv = t.column(c)[i].as_py()
                if hv is not None:
                    hist = hv
                    break
            hist = [norm_tok(x) for x in ensure_list(hist)]
            if not hist: continue
            last = hist[-1]
            y = norm_tok(t.column(target_col)[i].as_py())
            N += 1
            by_last[last] += 1
            by_target[y] += 1

            # 掩码覆盖
            allow = am.get(last, None)
            if allow is None:
                last_not_in_mask[last] += 1
                allowed_size_hist.append(math.nan)  # 表示无掩码
            else:
                allowed_size_hist.append(len(allow))
                if y not in allow:
                    target_not_in_allowed += 1
            # 抽样记录 20 条
            if len(sample_examples) < 20 and allow is not None:
                sample_examples.append({"last": last, "target": y, "allow": allow[:10]})

        if N >= args.max_rows: break

    print("\n== Sample scan ==")
    print(f"scanned_rows={N}, split={args.split}")
    print("top-10 last tokens:")
    for k, c in by_last.most_common(10):
        print(f"  {k:10s} => {c}")

    print("top-10 targets:")
    for k, c in by_target.most_common(10):
        print(f"  {k:10s} => {c}")

    # 覆盖率与理论掩码效果
    cover = sum(c for k, c in by_last.items() if k in am)
    print(f"\nlast-token covered by action_mask keys: {cover}/{N} = {cover / max(1, N):.4%}")
    na = sum(c for k, c in by_last.items() if k not in am)
    if na:
        print("missing keys (top-5):", list(last_not_in_mask.most_common(5)))

    # 统计 allow 集大小分布（忽略 None）
    sizes = [s for s in allowed_size_hist if isinstance(s, (int, float)) and not math.isnan(s)]
    if sizes:
        from statistics import mean
        print(f"\nallow set size: mean={mean(sizes):.2f}, min={min(sizes)}, max={max(sizes)}")
        h = Counter(sizes)
        print("allow size histogram (size=>count):", dict(sorted(h.items())))
    else:
        print("\nallow set size: (无数据)")

    print(
        f"target NOT in allowed (should be 0 if you设置了always_include_target仅用于mask时放行真标签): {target_not_in_allowed}")

    print("\n== Examples (last / target / top-allow) ==")
    for ex in sample_examples:
        print(f"  last={ex['last']:<10s} target={ex['target']:<10s} allow={ex['allow']}")

    # CSKG 体检
    print("\n== CSKG check ==")
    print(f"nodes={len(nodes)} | in nodes: {sorted(nodes)}")
    outdeg = {k: len(v) for k, v in am.items()}
    print("out-degree by node:", outdeg)
    # 自环/非自环统计（基于 edges）
    non_self = []
    total_edges = 0
    self_edges = 0
    edges = g["edges"]
    for src, es in edges.items():
        for e in es:
            total_edges += 1
            if norm_tok(src) == norm_tok(e["to"]):
                self_edges += 1
            else:
                non_self.append((norm_tok(src), norm_tok(e["to"]), e.get("p", 0.0), e.get("cnt", 0)))
    print(f"edges_total={total_edges}, self_loop_edges={self_edges}, non_self_edges={total_edges - self_edges}")
    if non_self:
        non_self_sorted = sorted(non_self, key=lambda x: (-x[2], -x[3]))[:10]
        print("top non-self transitions (src→dst, p, cnt):")
        for src, dst, p, cnt in non_self_sorted:
            print(f"  {src} → {dst}  p={p:.4f}  cnt={cnt}")
    else:
        print("no non-self transitions found.")

    # 理论掩码效果：允许集合大小 < 类别总数 ⇒ 应产生效果
    all_classes = set(nodes)  # 以 CSKG nodes 作为类别全集
    if not all_classes:
        # 兜底：从数据侧推断类别全集
        all_classes = set(by_target.keys()) | set(by_last.keys())
    C = len(all_classes)
    if C > 0 and sizes:
        eff_theoretical = sum(1 for s in sizes if s < C) / len(sizes)
        print(f"\n[Theoretical Mask Effect] classes={C}, "
              f"samples_with_effect={int(eff_theoretical * len(sizes))}/{len(sizes)} "
              f"= {eff_theoretical * 100:.2f}%")
    else:
        print("\n[Theoretical Mask Effect] insufficient data to compute.")


if __name__ == "__main__":
    main()
