#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json, gc, hashlib, random, math, ast, re, os, time
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

# ---------- utils ----------
TID_RE = re.compile(r"T\d{4}(?:\.\d+)?", re.I)

def extract_tids(val):
    if val is None: return []
    if isinstance(val, (list, tuple)):
        out = []
        for it in val:
            out.extend(TID_RE.findall(str(it)))
        return [t.upper() for t in out]
    return [t.upper() for t in TID_RE.findall(str(val))]

def clean_tid(tok: str) -> str:
    if tok is None: return ""
    s = str(tok).strip().upper().strip("[](){}',\" \t")
    m = TID_RE.search(s)
    return m.group(0) if m else s

def stable_hash(*keys) -> int:
    h = hashlib.md5("|".join(str(k) for k in keys).encode()).digest()
    return int.from_bytes(h[:8], "big")

def split_of_session(session_id, seed=42, val_frac=0.10, test_frac=0.10):
    r = (stable_hash("split", session_id, seed) % 10_000) / 10_000.0
    if r < test_frac: return "test"
    if r < test_frac + val_frac: return "val"
    return "train"

def quantiles_from_counter(cnt: Counter, qs):
    arr = []
    for v, f in cnt.items(): arr.extend([v] * f)
    if not arr: return {f"p{int(q*100)}": None for q in qs}
    arr.sort()
    out = {}
    for q in qs:
        idx = min(len(arr) - 1, max(0, int(math.ceil(q*len(arr)) - 1)))
        out[f"p{int(q*100)}"] = float(arr[idx])
    return out

def keep_by_prefix(tid: str, allow_prefixes):
    tid = str(tid).upper()
    for p in allow_prefixes:
        p = p.upper()
        if tid == p or tid.startswith(p + "."):
            return True
    return False

# ---------- auto column detection ----------
def detect_seq_colnames(table, preferred=None):
    """
    返回一个列名优先列表：
    - 如果 preferred 提供（a,b,c），优先这些；不存在则忽略
    - 然后自动在所有列里挑出“像序列”的列（行内 TID 个数多的）
    """
    names = table.schema.names
    order = []
    if preferred:
        for c in preferred:
            if c in names: order.append(c)

    # 自动：扫描前几百行，统计哪列包含更多 TID
    hits = Counter()
    n = min(512, table.num_rows)
    if n > 0:
        cols = {c: table.column(c).slice(0, n).to_pylist() for c in names}
        for c, arr in cols.items():
            cnt = 0
            for v in arr:
                if len(extract_tids(v)) >= 2:
                    cnt += 1
            if cnt > 0:
                hits[c] = cnt
    for c, _ in hits.most_common():
        if c not in order:
            order.append(c)
    return order

# ---------- builder ----------
def build_change_only_samples(
    seq_parquet: Path,
    out_parquet: Path,
    min_hist=8,
    max_hist=20,
    allow_tids=None,             # 前缀白名单 e.g. ["T1110","T1498"]
    split_seed=42,
    val_frac=0.10,
    test_frac=0.10,
    windows_per_change=1,
    seq_cols=None,               # None/AUTO or explicit list
    workers=1,
    rg_chunk=1024,
    fast_mode=True,
    writer_batch_rows=200_000,
    compression="snappy",
    write_statistics=True,
):
    out_parquet = Path(out_parquet)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    print(f"[scan] file={seq_parquet} | exists={Path(seq_parquet).exists()}")

    pf = pq.ParquetFile(str(seq_parquet))

    # -------- stage 1: 生成无 split 的样本（并行） --------
    print(f"[scan] row_groups={pf.num_row_groups} | workers={workers} | rg_chunk={rg_chunk}")

    # 预读一个 RG 用于自动列探测
    t0 = pf.read_row_group(0)
    preferred = None
    if seq_cols and seq_cols.upper() != "AUTO":
        preferred = [c.strip() for c in seq_cols.split(",") if c.strip()]
    seq_order = detect_seq_colnames(t0, preferred=preferred)
    if not seq_order:
        print("[WARN] 没有检测到任何像序列的列；将对每行的所有列做兜底扫描（慢）。")
    else:
        print("[seq-cols] order:", seq_order[:8], ("..." if len(seq_order) > 8 else ""))

    def row_to_seq(row):
        # 优先用 seq_order；否则全列兜底
        cand_cols = seq_order if seq_order else row.keys()
        for c in cand_cols:
            if c not in row: continue
            tids = extract_tids(row[c])
            if len(tids) >= 2:
                return tids
        # 兜底：拼所有列
        all_tids = []
        for c, v in row.items():
            all_tids.extend(extract_tids(v))
        return all_tids if len(all_tids) >= 2 else []

    def process_chunk(rg_start):
        rg_end = min(pf.num_row_groups, rg_start + rg_chunk)
        out_rows = []
        rows_seen = 0
        seq_ok = 0
        changes = 0
        cls_cnt_local = Counter()
        len_cnt_local = Counter()

        for rg in range(rg_start, rg_end):
            t = pf.read_row_group(rg)
            cols = {c: t.column(c).to_pylist() for c in t.schema.names}
            names = list(cols.keys())
            n = len(next(iter(cols.values()))) if cols else 0
            for i in range(n):
                rows_seen += 1
                row = {c: cols[c][i] for c in names}
                sess = str(row.get("session_id") or f"NA_{rg}_{i}")

                seq = row_to_seq(row)
                if not seq or len(seq) < 2:
                    continue
                # 前缀白名单
                if allow_tids:
                    seq = [s for s in seq if keep_by_prefix(s, allow_tids)]
                    if len(seq) < 2:
                        continue
                seq_ok += 1

                # 变化点
                for k in range(1, len(seq)):
                    if seq[k] == seq[k - 1]:
                        continue
                    changes += 1
                    target = seq[k]
                    hist_full = seq[:k]
                    # 容许前期变化点：窗口上限= min(max_hist, k)
                    hi = min(max_hist, k)
                    lo = max(1, min_hist if not fast_mode else 1)
                    if hi < lo:
                        continue
                    rng = random.Random(stable_hash("win", sess, k))
                    take = max(1, int(windows_per_change))
                    for _ in range(take):
                        L = rng.randint(lo, hi)
                        if not fast_mode:
                            L = max(min_hist, L)
                        hist = hist_full[-L:]
                        if not hist:
                            continue
                        out_rows.append({
                            "session_id": sess,
                            "start_idx": k - len(hist),
                            "end_idx": k - 1,
                            "history": " ".join(hist),
                            "target": target,
                            "length": len(hist),
                        })
                        cls_cnt_local[target] += 1
                        len_cnt_local[len(hist)] += 1

        return out_rows, rows_seen, seq_ok, changes, cls_cnt_local, len_cnt_local

    parts = []
    totals = {"rows":0,"seq_ok":0,"changes":0}
    cls_cnt = Counter()
    len_hist_cnt = Counter()

    ranges = list(range(0, pf.num_row_groups, rg_chunk))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_chunk, st): st for st in ranges}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="[stage1] worker-slices"):
            out_rows, rows_seen, seq_ok, changes, c1, c2 = fut.result()
            parts.append(out_rows)
            totals["rows"] += rows_seen
            totals["seq_ok"] += seq_ok
            totals["changes"] += changes
            cls_cnt.update(c1)
            len_hist_cnt.update(c2)

    print(f"[stage1] parts={len(parts)} | total_samples={sum(len(p) for p in parts)}")

    # 写第一阶段（无 split）
    if sum(len(p) for p in parts) == 0:
        print(json.dumps({"samples_out":0, "tip":"无变化点或过滤过严"}, ensure_ascii=False, indent=2))
        return

    # 分批写，避免超大内存
    tmp_stage1 = out_parquet.with_suffix(out_parquet.suffix + f".stage1.{int(time.time())}.parquet")
    writer = None
    buf = []
    for p in parts:
        if not p: continue
        buf.extend(p)
        if len(buf) >= writer_batch_rows:
            tb = pa.Table.from_pylist(buf)
            if writer is None:
                writer = pq.ParquetWriter(str(tmp_stage1), tb.schema,
                                          compression=compression,
                                          write_statistics=write_statistics)
            writer.write_table(tb)
            buf.clear()
    if buf:
        tb = pa.Table.from_pylist(buf)
        if writer is None:
            writer = pq.ParquetWriter(str(tmp_stage1), tb.schema,
                                      compression=compression,
                                      write_statistics=write_statistics)
        writer.write_table(tb)
    if writer: writer.close()

    # -------- stage 2: 追加 split（按 session 划分） --------
    print(f"[stage2] stage1 => {tmp_stage1}")
    pf2 = pq.ParquetFile(str(tmp_stage1))
    writer2 = None
    seen_split = {}

    for rg in range(pf2.num_row_groups):
        t = pf2.read_row_group(rg)
        cols = {c: t.column(c).to_pylist() for c in t.schema.names}
        splits = []
        for sid in cols["session_id"]:
            sid = str(sid)
            sp = seen_split.get(sid)
            if not sp:
                sp = split_of_session(sid, seed=split_seed, val_frac=val_frac, test_frac=test_frac)
                seen_split[sid] = sp
            splits.append(sp)
        cols["split"] = splits
        tb = pa.table(cols)
        if writer2 is None:
            writer2 = pq.ParquetWriter(str(out_parquet), tb.schema,
                                       compression=compression,
                                       write_statistics=write_statistics)
        writer2.write_table(tb)
    if writer2: writer2.close()

    # 清理 stage1
    try:
        os.remove(tmp_stage1)
    except Exception as e:
        print(f"[warn] remove stage1 failed: {e}")

    # 诊断
    print(json.dumps({
        "rows_seen": totals["rows"],
        "seq_parsed_ok": totals["seq_ok"],
        "change_positions": totals["changes"],
        "samples_out": sum(cls_cnt.values()),
        "min_hist": min_hist,
        "max_hist": max_hist,
        "windows_per_change": windows_per_change,
        "class_top": cls_cnt.most_common(10),
        "hist_len_quantiles": quantiles_from_counter(len_hist_cnt, [0.5,0.75,0.9,0.95,0.99]),
    }, ensure_ascii=False, indent=2))

# ---------- rebalance ----------
def rebalance_uniform(in_parquet, out_parquet):
    pf = pq.ParquetFile(str(in_parquet))
    counts = defaultdict(Counter)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["target","split"])
        ys = t.column("target").to_pylist()
        ss = t.column("split").to_pylist()
        for y, s in zip(ys, ss):
            counts[s][y] += 1
    keep = {}
    for s, c in counts.items():
        if not c: continue
        m = min(c.values())
        keep[s] = {y: m for y in c}
    print("[rebalance] per-split target counts:", json.dumps(keep, ensure_ascii=False, indent=2))

    writer = None
    kept = defaultdict(Counter)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg)
        cols = {c: t.column(c).to_pylist() for c in t.schema.names}
        out = []
        for i in range(len(cols["target"])):
            y = cols["target"][i]; s = cols["split"][i]
            tgt = keep.get(s, {})
            if kept[s][y] < tgt.get(y, 0):
                kept[s][y] += 1
                out.append({k: cols[k][i] for k in t.schema.names})
        if out:
            tb = pa.Table.from_pylist(out)
            if writer is None:
                writer = pq.ParquetWriter(str(out_parquet), tb.schema, compression="snappy")
            writer.write_table(tb)
    if writer: writer.close()
    print("[rebalance] done.")

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_parquet", required=True)
    ap.add_argument("--out_parquet", required=True)
    ap.add_argument("--min_hist", type=int, default=8)
    ap.add_argument("--max_hist", type=int, default=20)
    ap.add_argument("--windows_per_change", type=int, default=1)
    ap.add_argument("--allow_tids", type=str, default="")
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.10)
    ap.add_argument("--test_frac", type=float, default=0.10)
    ap.add_argument("--seq_cols", type=str, default="AUTO", help="AUTO 或 逗号分隔列名（优先顺序）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rg_chunk", type=int, default=2048)
    ap.add_argument("--fast_mode", action="store_true")
    ap.add_argument("--writer_batch_rows", type=int, default=200000)
    ap.add_argument("--compression", type=str, default="snappy")
    ap.add_argument("--write_statistics", type=int, default=1)
    ap.add_argument("--balanced_out", type=str, default="")
    args = ap.parse_args()

    allow = None
    if args.allow_tids:
        allow = [t.strip().upper() for t in args.allow_tids.split(",") if t.strip()]

    build_change_only_samples(
        seq_parquet=Path(args.seq_parquet),
        out_parquet=Path(args.out_parquet),
        min_hist=args.min_hist,
        max_hist=args.max_hist,
        allow_tids=allow,
        split_seed=args.split_seed,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        windows_per_change=args.windows_per_change,
        seq_cols=args.seq_cols,
        workers=args.workers,
        rg_chunk=args.rg_chunk,
        fast_mode=args.fast_mode,
        writer_batch_rows=args.writer_batch_rows,
        compression=args.compression,
        write_statistics=bool(args.write_statistics),
    )

    if args.balanced_out:
        rebalance_uniform(args.out_parquet, args.balanced_out)

if __name__ == "__main__":
    main()