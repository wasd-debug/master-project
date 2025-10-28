# scripts/probe_mask_coverage.py
import json
import pyarrow.parquet as pq
from collections import Counter

samples = r"..\data\uem\next_ttp_samples_balanced_compact.parquet"
cskg = r"..\data\uem\cskg_masks.json"


def norm(s): return str(s).strip().upper()


# 1) 统计 test split 里最后一个 token 分布
pf = pq.ParquetFile(samples)
last_ct = Counter()
tot = 0
for rg in range(pf.num_row_groups):
    need = [c for c in ["history", "hist", "hist_ids", "target", "split"] if c in pf.schema_arrow.names]
    t = pf.read_row_group(rg, columns=need)
    for i in range(t.num_rows):
        if "split" in need and t.column("split")[i].as_py() != "test": continue
        if "history" in need:
            hist = t.column("history")[i].as_py()
        elif "hist" in need:
            hist = t.column("hist")[i].as_py()
        else:
            hist = t.column("hist_ids")[i].as_py()
        hist = [str(x) for x in (hist if isinstance(hist, list) else str(hist).split())]
        if not hist: continue
        last = norm(hist[-1])
        last_ct[last] += 1;
        tot += 1

# 2) 读取 CSKG 的键集合
g = json.loads(open(cskg, "r", encoding="utf-8").read())
raw = g.get("action_mask", {})
keys = {norm(k) for k in raw.keys()}

hit = sum(c for k, c in last_ct.items() if k in keys)
miss = tot - hit
print(f"TEST last-token coverage by CSKG keys: {hit}/{tot} = {hit / max(1, tot):.4%}")
print("Top-10 missing last tokens:")
for k, c in last_ct.most_common():
    if k not in keys:
        print(" ", k, "=>", c)
        if sum(v for kk, v in last_ct.items() if kk not in keys) <= c * 10: break

g = json.loads(open(cskg, "r", encoding="utf-8").read())
raw = g.get("action_mask", {})


def norm(s): return str(s).strip().upper()


bad = Counter()
for k, v in raw.items():
    for t in v:
        if norm(t) != t:
            bad["value_not_uppercased"] += 1
        if str(t).strip() != t:
            bad["value_has_spaces"] += 1
print("Value issues:", dict(bad))
