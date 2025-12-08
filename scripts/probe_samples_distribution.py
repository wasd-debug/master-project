#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, math, re, ast
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq

# ---------- helpers ----------
TID_RE = re.compile(r"T\d{4}(?:\.\d+)?", re.I)

def clean_tid(tok: str) -> str:
    if tok is None:
        return ""
    s = str(tok).strip().upper().strip("[](){}',\" \t")
    m = TID_RE.search(s)
    return m.group(0) if m else s

def parse_hist_any(row) -> list[str]:
    """尽量从多种字段解析历史序列"""
    # 优先 *_ids
    for k in ("hist_ids", "history_ids"):
        if k in row and row[k] is not None:
            x = row[k]
            if isinstance(x, (list, tuple)):
                out = [clean_tid(t) for t in x]
            else:
                s = str(x).strip()
                out = None
                if s.startswith("[") and s.endswith("]"):
                    try:
                        arr = json.loads(s); out = [clean_tid(t) for t in arr]
                    except Exception:
                        try:
                            arr = ast.literal_eval(s); out = [clean_tid(t) for t in arr]
                        except Exception:
                            out = None
                if out is None:
                    found = TID_RE.findall(s)
                    out = [t.upper() for t in found] if found else []
            return [t for t in out if TID_RE.fullmatch(t)]
    # 其次 history/hist（字符串）
    for k in ("history", "hist"):
        if k in row and row[k] is not None:
            x = row[k]
            if isinstance(x, (list, tuple)):
                out = [clean_tid(t) for t in x]
            else:
                s = str(x)
                # 支持空格分隔或 JSON 风格
                if s.strip().startswith("[") and s.strip().endswith("]"):
                    try:
                        arr = json.loads(s); out = [clean_tid(t) for t in arr]
                        return [t for t in out if TID_RE.fullmatch(t)]
                    except Exception:
                        try:
                            arr = ast.literal_eval(s); out = [clean_tid(t) for t in arr]
                            return [t for t in out if TID_RE.fullmatch(t)]
                        except Exception:
                            pass
                # 直接提取
                found = TID_RE.findall(s)
                if found:
                    return [t.upper() for t in found]
                # 兜底：空格/逗号切分
                out = [clean_tid(t) for t in re.split(r"[\s,]+", s.strip())]
                return [t for t in out if TID_RE.fullmatch(t)]
    return []

def quantiles_from_counter(cnt: Counter, qs=(0.5, 0.75, 0.9, 0.95, 0.99)):
    arr = []
    for v, f in cnt.items():
        arr.extend([v] * f)
    if not arr:
        return {f"p{int(q*100)}": None for q in qs}
    arr.sort()
    out = {}
    for q in qs:
        idx = min(len(arr) - 1, max(0, int(math.ceil(q * len(arr)) - 1)))
        out[f"p{int(q*100)}"] = float(arr[idx])
    return out

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True, help="样本 parquet（如 next_ttp_* .parquet）")
    ap.add_argument("--top_n", type=int, default=20, help="Top-N 类别显示")
    ap.add_argument("--max_rows", type=int, default=0, help="最多扫描多少行（0=全量）")
    ap.add_argument("--show_examples", type=int, default=0, help="打印若干样例（history/target）")
    ap.add_argument("--cskg", type=str, default="", help="（可选）CSKG json，用于覆盖率/allow大小统计")
    args = ap.parse_args()

    p = Path(args.infile)
    if not p.exists():
        raise FileNotFoundError(p)

    pf = pq.ParquetFile(str(p))
    names = pf.schema_arrow.names
    has_split = ("split" in names)
    need_cols = ["target"]
    # history 相关列尽量多读，适配多种格式
    for c in ("hist_ids", "history_ids", "history", "hist"):
        if c in names:
            need_cols.append(c)
    if has_split:
        need_cols.append("split")

    # counters
    total = 0
    by_split_total = Counter()
    cls_all = Counter()
    cls_by_split = defaultdict(Counter)
    hist_len_cnt = Counter()
    last_tok_cnt = Counter()
    last_eq_target = 0

    examples = []

    # 逐 RG 扫描
    rows_budget = args.max_rows if args.max_rows and args.max_rows > 0 else None
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=need_cols)
        cols = {c: t.column(c).to_pylist() for c in need_cols}
        n = len(cols["target"])
        for i in range(n):
            if rows_budget is not None and total >= rows_budget:
                break
            y = str(cols["target"][i]).strip().upper()
            sp = cols["split"][i] if has_split else "ALL"

            # 解析历史
            row = {c: cols[c][i] if c in cols else None for c in need_cols}
            hist = parse_hist_any(row)

            total += 1
            by_split_total[sp] += 1
            cls_all[y] += 1
            cls_by_split[sp][y] += 1
            hist_len_cnt[len(hist)] += 1

            if hist:
                last = hist[-1]
                last_tok_cnt[last] += 1
                if last == y:
                    last_eq_target += 1

            if args.show_examples and len(examples) < args.show_examples:
                examples.append({"history": hist[-10:], "target": y, "split": sp})

        if rows_budget is not None and total >= rows_budget:
            break

    # 输出
    print(f"TOTAL samples: {total}")
    # Top-N overall
    print("Top-{} targets:".format(args.top_n))
    for k, v in cls_all.most_common(args.top_n):
        pct = 100.0 * v / max(1, total)
        print(f"  {k:<10} => {v:<7} ({pct:.2f}%)")

    # by split
    if has_split:
        print("\nBy split:")
        for sp, cnt in by_split_total.items():
            pct = 100.0 * cnt / max(1, total)
            print(f"  {sp:<5} => {cnt:<7} ({pct:.2f}%)")
            # 每个 split 内的 top-N
            csp = cls_by_split[sp]
            for k, v in csp.most_common(args.top_n):
                spct = 100.0 * v / max(1, cnt)
                print(f"     - {k:<10} => {v:<7} ({spct:.2f}%)")

    # 历史长度分布（分位）
    q = quantiles_from_counter(hist_len_cnt, [0.5, 0.75, 0.9, 0.95, 0.99])
    print("\nHistory length quantiles:", json.dumps(q, ensure_ascii=False))

    # last-token 分布 & 自循环占比
    top_last = last_tok_cnt.most_common(10)
    print("\nTop-10 last tokens:")
    for k, v in top_last:
        print(f"  {k:<10} => {v}")
    loop_ratio = last_eq_target / max(1, total)
    print(f"\nlast==target count: {last_eq_target}/{total} ({loop_ratio:.4f})")

    # 样例
    if examples:
        print("\nExamples:")
        for e in examples:
            print(json.dumps(e, ensure_ascii=False))

    # （可选）CSKG 覆盖率/allow 规模统计
    if args.cskg:
        cj = Path(args.cskg)
        if cj.exists():
            g = json.loads(cj.read_text(encoding="utf-8"))
            mask = g.get("action_mask", {})
            def norm(s): return str(s).strip().upper()
            mask = {norm(k): [norm(x) for x in (v or [])] for k, v in mask.items()}

            # 需要再扫一遍（只读 last token 和 target）
            covered = 0
            allow_hist = Counter()
            y_not_in_allow = 0
            scanned = 0

            for rg in range(pf.num_row_groups):
                t = pf.read_row_group(rg, columns=need_cols)
                cols = {c: t.column(c).to_pylist() for c in need_cols}
                n = len(cols["target"])
                for i in range(n):
                    if rows_budget is not None and scanned >= rows_budget:
                        break
                    y = str(cols["target"][i]).strip().upper()
                    row = {c: cols[c][i] if c in cols else None for c in need_cols}
                    hist = parse_hist_any(row)
                    last = hist[-1] if hist else ""
                    scanned += 1

                    allow = mask.get(norm(last), None)
                    if allow is not None:
                        covered += 1
                        allow_hist[len(allow)] += 1
                        if y not in allow:
                            y_not_in_allow += 1

                if rows_budget is not None and scanned >= rows_budget:
                    break

            print("\n[CSKG coverage check]")
            print(f"  covered last-tokens: {covered}/{total} ({covered/max(1,total):.4f})")
            print(f"  allow size histogram: {dict(sorted(allow_hist.items()))}")
            print(f"  target NOT in allow: {y_not_in_allow}")
        else:
            print(f"\n[CSKG] file not found: {args.cskg}")

if __name__ == "__main__":
    main()

# python .\scripts\probe_samples_distribution.py --infile .\data\uem\next_ttp_synth_change_only_v2.parquet
# TOTAL samples: 441380
# Top-20 targets:
#   T1498      => 132472  (30.01%)
#   T1110      => 98994   (22.43%)
#   T1046      => 92136   (20.87%)
#   T1071      => 73478   (16.65%)
#   T1190      => 44300   (10.04%)
#
# By split:
#   train => 354396  (80.29%)
#      - T1498      => 106398  (30.02%)
#      - T1110      => 79406   (22.41%)
#      - T1046      => 74116   (20.91%)
#      - T1071      => 59034   (16.66%)
#      - T1190      => 35442   (10.00%)
#   val   => 43178   (9.78%)
#      - T1498      => 12924   (29.93%)
#      - T1110      => 9746    (22.57%)
#      - T1046      => 8972    (20.78%)
#      - T1071      => 7132    (16.52%)
#      - T1190      => 4404    (10.20%)
#   test  => 43806   (9.92%)
#      - T1498      => 13150   (30.02%)
#      - T1110      => 9842    (22.47%)
#      - T1046      => 9048    (20.65%)
#      - T1071      => 7312    (16.69%)
#      - T1190      => 4454    (10.17%)
#
# History length quantiles: {"p50": 4.0, "p75": 6.0, "p90": 9.0, "p95": 10.0, "p99": 12.0}
#
# Top-10 last tokens:
#   T1498      => 127016
#   T1110      => 96430
#   T1046      => 90558
#   T1071      => 73698
#   T1190      => 46864
#   T1567.002  => 6814
#
# last==target count: 0/441380 (0.0000)
