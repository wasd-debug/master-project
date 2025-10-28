"""
从去抖后的事件构建：
  A) 会话级 TTP 序列（list 列）
  B) Next-TTP 训练样本（history -> next）切片
采用哈希分桶避免高内存占用。

输入： dedup 后事件表（Parquet），列：
  session_id, start_event_index, end_event_index, ts_start_ms, ts_end_ms,
  technique_id, tactic, count_merged, confidence_agg
输出：
  - sessions_ttp_seq.parquet  （每行一个 session 的序列）
      session_id, ttp_seq, tactic_seq, ts_seq, conf_seq, length
  - next_ttp_samples.parquet  （训练切片）
      session_id, start_idx, end_idx, history, target, hist_tactics, hist_ts, hist_conf, length, split

用法：
  python build_ttp_sequences_and_windows.py \
    --in data/uem/ttp_events_dedup.parquet \
    --seq_out data/uem/sessions_ttp_seq.parquet \
    --samples_out data/uem/next_ttp_samples.parquet \
    --buckets 128 --min_len 2 --max_len 20 --stride 1 \
    --split_train 0.8 --split_val 0.1 --seed 42
"""
import argparse, gc, hashlib, json
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--seq_out", required=True)
    ap.add_argument("--samples_out", required=True)
    ap.add_argument("--tmpdir", default="tmp_buckets")
    ap.add_argument("--buckets", type=int, default=128)
    ap.add_argument("--min_len", type=int, default=2, help="history 最短长度")
    ap.add_argument("--max_len", type=int, default=20, help="history 最长截断")
    ap.add_argument("--stride", type=int, default=1, help="切片步长（按序列位置）")
    ap.add_argument("--split_train", type=float, default=0.8)
    ap.add_argument("--split_val", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def buck(sid: str, K: int):
    h = int(hashlib.md5(str(sid).encode()).hexdigest(), 16)
    return h % K


def main():
    args = parse_args()
    tmp = Path(args.tmpdir);
    tmp.mkdir(parents=True, exist_ok=True)

    # 第1阶段：把去抖事件按 session_id 分桶落盘（Parquet per bucket）
    pf = pq.ParquetFile(Path(args.inp))
    writers = {}
    schema = None
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg)
        df = tbl.to_pandas(self_destruct=True)
        # 确保顺序：同 session 内按 start_event_index
        df.sort_values(["session_id", "event_index"], inplace=True, kind="mergesort")
        for _, r in df.iterrows():
            b = buck(r["session_id"], args.buckets)
            p = tmp / f"bucket_{b}.parquet"
            row_df = pd.DataFrame([r])
            tb = pa.Table.from_pandas(row_df, preserve_index=False)
            if p not in writers:
                writers[p] = pq.ParquetWriter(p, tb.schema, compression="snappy")
            writers[p].write_table(tb)
        del df, tbl
        gc.collect()
    for w in writers.values():
        w.close()
    writers.clear()

    # 准备输出 writers
    seq_writer = None
    samp_writer = None

    # 会话划分（哈希分桶保证一致性）
    tr_th = int(args.split_train * 10)
    va_th = tr_th + int(args.split_val * 10)

    # 第2阶段：逐桶构建序列与切片
    total_sessions = total_samples = 0
    for b in range(args.buckets):
        p = tmp / f"bucket_{b}.parquet"
        if not p.exists(): continue
        pf_b = pq.ParquetFile(p)

        # 聚合同一 session
        by_sid = {}
        for rg in range(pf_b.num_row_groups):
            df = pf_b.read_row_group(rg).to_pandas(self_destruct=True)
            for _, r in df.iterrows():
                sid = r["session_id"]
                by_sid.setdefault(sid, []).append((
                    int(r["event_index"]),
                    str(r["technique_id"]),
                    str(r["tactic"]),
                    int(r["ts_utc_ms"]),
                    float(r["confidence"])
                ))
            del df
            gc.collect()

        # 对每个 session 排序并写出序列与样本
        for sid, items in by_sid.items():
            items.sort(key=lambda x: x[0])
            ttp_seq = [t for _, t, _, __, ___ in items]
            tactic_seq = [ta for _, __, ta, ___, ____ in items]
            ts_seq = [ts for _, __, ___, ts, ____ in items]
            conf_seq = [cf for _, __, ___, ____, cf in items]
            L = len(ttp_seq)

            # 写序列
            seq_row = pd.DataFrame([{
                "session_id": sid,
                "ttp_seq": ttp_seq,
                "tactic_seq": tactic_seq,
                "ts_seq": ts_seq,
                "conf_seq": conf_seq,
                "length": L
            }])
            tb = pa.Table.from_pandas(seq_row, preserve_index=False)
            if seq_writer is None:
                seq_writer = pq.ParquetWriter(Path(args.seq_out), tb.schema, compression="snappy")
            seq_writer.write_table(tb)
            total_sessions += 1

            # 划分 split
            h = buck(sid, 10)
            split = "train" if h < tr_th else ("val" if h < va_th else "test")

            # 生成 Next-TTP 样本：位置 t 的目标是 t（索引从0），history 是 [max(0,t-max_len), t) 区间
            rows = []
            for t in range(1, L):  # 至少要有一个历史
                h_start = max(0, t - args.max_len)
                hist = ttp_seq[h_start:t]
                if len(hist) < args.min_len:
                    continue
                if (t % args.stride) != 0:
                    continue
                rows.append({
                    "session_id": sid,
                    "start_idx": h_start,
                    "end_idx": t - 1,
                    "history": hist,
                    "target": ttp_seq[t],
                    "hist_tactics": tactic_seq[h_start:t],
                    "hist_ts": ts_seq[h_start:t],
                    "hist_conf": conf_seq[h_start:t],
                    "length": len(hist),
                    "split": split
                })
            if rows:
                tb2 = pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False)
                if samp_writer is None:
                    samp_writer = pq.ParquetWriter(Path(args.samples_out), tb2.schema, compression="snappy")
                samp_writer.write_table(tb2)
                total_samples += len(rows)

        by_sid.clear()
        gc.collect()

    if seq_writer: seq_writer.close()
    if samp_writer: samp_writer.close()

    print("[OK] sequences/samples built:",
          {"sessions": total_sessions, "samples": total_samples,
           "seq_out": str(Path(args.seq_out)), "samples_out": str(Path(args.samples_out))})


if __name__ == "__main__":
    main()
