#!/usr/bin/env python3
import argparse, json, gc, hashlib
from pathlib import Path
from collections import Counter, defaultdict
import pyarrow.parquet as pq
import pyarrow as pa
import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True, help="next_ttp_samples.parquet")
    ap.add_argument("--outfile", required=True, help="balanced output parquet")
    ap.add_argument("--target_class", default="T1498", help="要限额的大类（目标标签名）")
    ap.add_argument("--cap_ratio", type=float, default=0.6,
                    help="该类在最终数据中的占比上限（按各 split 分别应用），(0,1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log", default="", help="可选：保存报告 JSON")
    return ap.parse_args()


def stable_keep(prob, *keys):
    h = hashlib.md5("|".join(str(k) for k in keys).encode()).digest()
    rnd = int.from_bytes(h[:8], "big") / 2 ** 64
    return rnd < prob


def main():
    args = parse_args()
    pf = pq.ParquetFile(args.infile)

    # 第一遍：统计每个 split 内 target_class 与 non_target 的数量
    cnt_split_target = Counter()
    cnt_split_other = Counter()
    total = 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["target", "split"])
        tg = t.column("target").to_pylist()
        sp = t.column("split").to_pylist()
        total += len(tg)
        for z, s in zip(tg, sp):
            if z == args.target_class:
                cnt_split_target[s] += 1
            else:
                cnt_split_other[s] += 1

    # 为每个 split 计算应保留的 target 数量：n_keep = min(C_t, r/(1-r) * C_other)
    # 使得 n_keep / (n_keep + C_other) ≈ r
    keep_quota = {}
    keep_prob = {}
    for s in (cnt_split_target.keys() | cnt_split_other.keys()):
        Ct = cnt_split_target.get(s, 0)
        Co = cnt_split_other.get(s, 0)
        if Co == 0 and Ct > 0:
            # 该 split 全是 target；将全部保留（也可选择极限下采样，但不建议）
            keep_quota[s] = Ct
            keep_prob[s] = 1.0
        else:
            cap_n = min(Ct, int((args.cap_ratio / (1 - args.cap_ratio)) * Co))
            keep_quota[s] = cap_n
            keep_prob[s] = 1.0 if Ct == 0 else (cap_n / Ct)

    # 第二遍：按 split 逐行决定是否保留
    writer = None
    kept_split_target = Counter()
    kept_split_other = Counter()
    out_rows = []

    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg)
        df = t.to_pandas(self_destruct=True)

        # 用 session_id + end_event_index 作为稳定键（没有就用 ts_utc_ms）
        sid_col = "session_id" if "session_id" in df.columns else None
        idx_col = "end_event_index" if "end_event_index" in df.columns else (
            "end_idx" if "end_idx" in df.columns else (
                "ts_end_ms" if "ts_end_ms" in df.columns else "ts_utc_ms"))

        keep_mask = []
        for row in df.itertuples(index=False):
            z = getattr(row, "target")
            s = getattr(row, "split", "train")
            if z != args.target_class:
                keep_mask.append(True)
                kept_split_other[s] += 1
            else:
                # 已达配额则不再保留
                if kept_split_target[s] >= keep_quota[s]:
                    keep_mask.append(False)
                    continue
                # 按每 split 的保留概率进行“稳定随机”选择
                sid = getattr(row, sid_col) if sid_col else ""
                key = getattr(row, idx_col)
                if stable_keep(keep_prob[s], args.target_class, s, sid, key):
                    keep_mask.append(True)
                    kept_split_target[s] += 1
                else:
                    keep_mask.append(False)

        kept_df = df[keep_mask]
        if len(kept_df):
            tb = pa.Table.from_pandas(kept_df, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(Path(args.outfile), tb.schema, compression="snappy")
            writer.write_table(tb)

        del df, t, kept_df
        gc.collect()

    if writer: writer.close()

    report = {
        "total_input": int(total),
        "target_class": args.target_class,
        "cap_ratio": args.cap_ratio,
        "cnt_split_target_input": dict(cnt_split_target),
        "cnt_split_other_input": dict(cnt_split_other),
        "keep_quota": keep_quota,
        "keep_prob": keep_prob,
        "kept_split_target": dict(kept_split_target),
        "kept_split_other": dict(kept_split_other)
    }
    if args.log:
        Path(args.log).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[OK] capped by split:", report)


if __name__ == "__main__":
    main()
