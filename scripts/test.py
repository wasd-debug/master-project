# import re
# from pathlib import Path
#
# import pyarrow.parquet as pq
#
# inter = Path("C:/Users/24298/PycharmProjects/masterProject/data/interim")
# benign_rx = re.compile(r"(?i)\bbenign\b")
#
# files = sorted(inter.glob("events_sessionized.parquet"))
# tot = ben = 0
# for p in files:
#     pf = pq.ParquetFile(p)
#     for rg in range(pf.num_row_groups):
#         tbl = pf.read_row_group(rg, columns=["raw_label"])
#         arr = tbl.column("raw_label").to_pylist()
#         for x in arr:
#             if x is None:
#                 continue
#             tot += 1
#             if benign_rx.search(str(x)):
#                 ben += 1
#
# print({"rows_total": tot, "benign": ben, "non_benign": tot-ben, "non_benign_ratio": (tot-ben)/max(tot,1)})
# {'rows_total': 63195145, 'benign': 59353486, 'non_benign': 3841659, 'non_benign_ratio': 0.06079041356737135}
"""
统计含攻击事件的会话数（raw_label != 'Benign' 视为攻击）
- 逐 row-group 读取，内存占用低
- 输出会话总数、含攻击会话数、占比，以及事件层面的 Benign/Attack 计数
"""

# import argparse
# import json
# import re
# from pathlib import Path
#
# import pyarrow.parquet as pq
#
#
# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--events", default="C:/Users/24298/PycharmProjects/masterProject/data/interim/events_sessionized.parquet", help="events_sessionized.parquet 路径")
#     ap.add_argument("--out", default="", help="可选，统计结果写入 JSON 文件路径")
#     ap.add_argument("--benign_regex", default=r"(?i)\bbenign\b",
#                     help="判定 Benign 的正则（默认匹配大小写任意的 'Benign'）")
#     args = ap.parse_args()
#
#     pf = pq.ParquetFile(Path(args.events))
#     benign_rx = re.compile(args.benign_regex)
#
#     all_sessions = set()
#     attack_sessions = set()
#     benign_events = 0
#     attack_events = 0
#
#     for rg in range(pf.num_row_groups):
#         tbl = pf.read_row_group(rg, columns=["session_id", "raw_label"])
#         sid = tbl.column("session_id").to_pylist()
#         lbl = tbl.column("raw_label").to_pylist()
#         for s, l in zip(sid, lbl):
#             all_sessions.add(s)
#             if l is not None and not benign_rx.search(str(l)):
#                 attack_sessions.add(s)
#                 attack_events += 1
#             else:
#                 benign_events += 1
#
#     sessions_total = len(all_sessions)
#     sessions_with_attack = len(attack_sessions)
#     sessions_all_benign = sessions_total - sessions_with_attack
#     result = {
#         "sessions_total": sessions_total,
#         "sessions_with_attack": sessions_with_attack,
#         "sessions_all_benign": sessions_all_benign,
#         "session_attack_ratio": round(sessions_with_attack / max(sessions_total, 1), 6),
#         "events_benign": benign_events,
#         "events_attack": attack_events,
#     }
#
#     # 打印
#     print(json.dumps(result, ensure_ascii=False, indent=2))
#
#     # 可选写文件
#     if args.out:
#         outp = Path(args.out)
#         outp.parent.mkdir(parents=True, exist_ok=True)
#         outp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
#
#     # 附带打印一个样例 session_id 列表，帮助抽查
#     if sessions_with_attack > 0:
#         from random import sample
#         demo = sample(list(attack_sessions), min(10, sessions_with_attack))
#         print("sample_attack_sessions:", demo)
#
#
# if __name__ == "__main__":
#     main()
# {
#   "sessions_total": 40658508,
#   "sessions_with_attack": 732884,
#   "sessions_all_benign": 39925624,
#   "session_attack_ratio": 0.018025,
#   "events_benign": 59353486,
#   "events_attack": 3841659
# }
# sample_attack_sessions: ['172.31.69.29:49927|18.219.211.138:8080|6#1', '172.31.69.23:64007|18.219.211.138:8080|6#1', '172.31.69.25:21|18.221.219.4:54928|6#1', '172.31.69.25:80|18.219.193.20:44566|6#1', '172.31.69.8:62962|18.219.211.138:8080|6#1', '172.31.69.28:80|18.219.32.43:64696|6#1', '172.31.69.28:80|18.218.11.51:64090|6#1', '172.31.69.10:51517|18.219.211.138:8080|6#1', '172.31.69.25:80|18.216.200.189:56731|6#1', '172.31.69.25:80|18.218.55.126:65019|6#1']


# import json
# import re
# from collections import Counter
# from pathlib import Path
#
# import pyarrow.parquet as pq
#
# pf = pq.ParquetFile(Path("C:/Users/24298/PycharmProjects/masterProject/data/interim/events_sessionized.parquet"))
# benign = re.compile(r"(?i)\bbenign\b")
# ctr = Counter()
# for rg in range(pf.num_row_groups):
#     tbl = pf.read_row_group(rg, columns=["raw_label"])
#     for x in tbl.column("raw_label").to_pylist():
#         if x is None: continue
#         s = str(x)
#         if benign.search(s): continue
#         s = re.sub(r"[-_/]+"," ", s.strip().lower())
#         s = re.sub(r"\s+"," ", s)
#         ctr[s] += 1
#
# print(json.dumps(ctr.most_common(50), ensure_ascii=False, indent=2))

# scripts/lint_rules_csv.py
# import re, sys, pandas as pd
# from pathlib import Path
#
#
# def split_clean(s: str):
#     if not isinstance(s, str): return []
#     s = s.strip().strip('"').strip("'").strip()
#     if not s: return []
#     toks = re.split(r"[;,\s]+", s.lower())
#     return [t.strip().strip('"').strip("'") for t in toks if t and t not in {'""', "''", "none", "null"}]
#
#
# df = pd.read_csv("mapping/policy_rules.csv")
# bad_rows = []
# for i, r in df.iterrows():
#     # protocol_in 只能是 tcp/udp/icmp 或 6/17/1
#     for t in split_clean(str(r.get("protocol_in", ""))):
#         if not (t in {"tcp", "udp", "icmp"} or t.isdigit() and int(t) in {1, 6, 17}):
#             bad_rows.append((i, "protocol_in", t))
#     # any_port_in 必须是数字
#     for t in split_clean(str(r.get("any_port_in", ""))):
#         if not t.isdigit():
#             bad_rows.append((i, "any_port_in", t))
#
# if bad_rows:
#     print("[WARN] 发现可疑条目：")
#     for i, col, t in bad_rows[:50]:
#         print(f"  row={i}, col={col}, token={t}")
# else:
#     print("[OK] 规则文件看起来很干净")

# from collections import defaultdict, Counter
# from pathlib import Path
# import pyarrow.parquet as pq
#
# p = Path("data/uem/ttp_events.parquet")
# pf = pq.ParquetFile(p)
# combo = defaultdict(Counter)
#
# for rg in range(pf.num_row_groups):
#     tbl = pf.read_row_group(rg, columns=["raw_label", "technique_id"])
#     lbl = tbl.column("raw_label").to_pylist()
#     tech = tbl.column("technique_id").to_pylist()
#     for l, t in zip(lbl, tech):
#         combo[l][t] += 1
#
# # 打印 Top-10 标签的映射分布
# for l, c in list(combo.items())[:10]:
#     print(l, "=>", c.most_common(5))

# botnet ares => [('T1071', 142921)] Command and Control
# botnet ares attempted => [('T1071', 262)] Command and Control
# ftp bruteforce attempted => [('T1110', 298874)] Credential Access
# dos hulk => [('T1498', 1803160)] Impact
# dos hulk attempted => [('T1498', 86)] Impact
# web attack sql => [('T1190', 39)] Initial Access
# web attack sql attempted => [('T1190', 14)] Initial Access
# web attack brute force attempted => [('T1110', 137)] Credential Access
# web attack brute force => [('T1110', 131)] Credential Access
# web attack xss => [('T1190', 113)] Initial Access

# quick_check_next_ttp.py
# import pyarrow.parquet as pq, numpy as np
#
# pf = pq.ParquetFile("data/uem/next_ttp_samples.parquet")
# n = 0
# L = []
# splits = {"train": 0, "val": 0, "test": 0}
# for rg in range(pf.num_row_groups):
#     t = pf.read_row_group(rg, columns=["length", "split"])
#     arrL = t.column("length").to_numpy()
#     n += len(arrL);
#     L.extend(arrL.tolist())
#     for s in t.column("split").to_pylist():
#         splits[s] += 1
#
# L = np.array(L)
# print("samples:", n, "split:", splits)
# for q in [50, 75, 90, 95, 99]:
#     print(f"hist_len_p{q}=", float(np.percentile(L, q)))
# 预期：
# 样本量充足（百万级不是问题）；
# 历史长度分布 p50≈5±、p90≈20（受 --max_len 20 限制）；
# split 比例接近 8:1:1。

# probe_cskg_summary.py
# import json, sys
# p = sys.argv[1]
# g = json.loads(open(p, "r", encoding="utf-8").read())
# mask = g.get("action_mask", {})
# print("nodes:", len(mask))
# for k, vs in mask.items():
#     print(f"{k}: out_degree={len(vs)}  sample={vs[:10]}")


# probe_mask_coverage.py
# import sys, json, pyarrow.parquet as pq
# from collections import Counter
#
# cskg_json, samples = sys.argv[1], sys.argv[2]
# g = json.loads(open(cskg_json, "r", encoding="utf-8").read())
# mask = g.get("action_mask", {})
#
# tot = 0; hit = 0
# by_last = Counter(); by_last_hit = Counter()
#
# pf = pq.ParquetFile(samples)
# # 兼容列名：history/hist/hist_ids 之一，target 必须有
# for rg in range(pf.num_row_groups):
#     t = pf.read_row_group(rg, columns=[c for c in ["history","hist","hist_ids","target","split"] if c in pf.schema_arrow.names])
#     hist = t.column("history") if "history" in t.schema.names else (t.column("hist") if "hist" in t.schema.names else t.column("hist_ids"))
#     target = t.column("target")
#     for i in range(t.num_rows):
#         sp = t.column("split")[i].as_py() if "split" in t.schema.names else "train"
#         if sp != "val":  # 只看验证集，更客观
#             continue
#         h = hist[i].as_py()
#         if not h:
#             continue
#         last = (h[-1] if isinstance(h, list) else str(h).split()[-1])
#         y = str(target[i].as_py())
#         tot += 1; by_last[last]+=1
#         allow = set(mask.get(str(last), []))
#         if y in allow:
#             hit += 1; by_last_hit[last]+=1
#
# print(f"VAL coverage hit={hit}/{tot} = {hit/max(1,tot):.4f}")
# for k,c in by_last.most_common():
#     r = by_last_hit[k]/c if c else 0.0
#     print(f"{k}: {by_last_hit[k]}/{c} = {r:.3f}")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, re, json
from collections import Counter, defaultdict
from pathlib import Path
import pyarrow.parquet as pq

TID_RE = re.compile(r"T\d{4}(?:\.\d+)?", re.I)


def extract_tids(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        out = []
        for it in x:
            s = str(it)
            out.extend(TID_RE.findall(s))
        return [t.upper() for t in out]
    # dict / scalar / anything -> to string and regex
    s = str(x)
    return [t.upper() for t in TID_RE.findall(s)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--max_rows", type=int, default=20000)
    args = ap.parse_args()

    pf = pq.ParquetFile(args.file)
    print("== SCHEMA ==")
    print([n for n in pf.schema_arrow.names])
    print(f"row_groups={pf.num_row_groups}")

    col_hits = Counter()
    col_runs = Counter()
    examples = defaultdict(list)
    total_rows = 0
    seq_rows = 0

    # 扫若干行（跨 RG）：
    want = args.max_rows
    got = 0
    for rg in range(pf.num_row_groups):
        # 只需一次性把这一 RG 读进来
        t = pf.read_row_group(rg)
        cols = {c: t.column(c).to_pylist() for c in t.schema.names}
        n = len(next(iter(cols.values()))) if cols else 0

        for i in range(n):
            if got >= want: break
            got += 1
            row = {c: cols[c][i] for c in cols}

            # 逐列抓 TID
            best_col = None
            best_len = 0
            for c, v in row.items():
                tids = extract_tids(v)
                if len(tids) > best_len:
                    best_len = len(tids)
                    best_col = c
            col_runs[best_col] += 1
            if best_len >= 2:
                seq_rows += 1
                col_hits[best_col] += 1
                if len(examples[best_col]) < 5:
                    examples[best_col].append({"seq_len": best_len, "sample": extract_tids(row[best_col])[:20]})
        total_rows += n
        if got >= want: break

    print("\n== DETECTED SEQ-LIKE COLUMNS ==")
    print("rows_scanned:", got)
    print("rows_with_seq(len>=2):", seq_rows)
    print("top-10 columns by hits:")
    for c, v in col_hits.most_common(10):
        print(f"  {c}: hits={v}, scanned={col_runs[c]}")
    if col_hits:
        best = col_hits.most_common(1)[0][0]
        print("\n== EXAMPLES for best column:", best, "==")
        print(json.dumps(examples[best], ensure_ascii=False, indent=2))
    else:
        print(
            "\n[WARN] 没找到任何长度>=2的 TID 序列。可能：数据里没有序列；或所有列都是单一 token；或数据是样本级而非会话级。")


if __name__ == "__main__":
    main()
