"""
内存优化的会话化：
- 仅从Parquet中选择所需列
- 一次处理一个文件（不进行全局拼接）
- 增量Parquet写入
- 若有5元组模式则使用；否则 fallback（目的端口|协议）
- 可选无向键

用法：
  python sessionize_events.py --interim data/interim --out data/interim --logs logs --idle 900 --undirected

注意事项：
- 本脚本中的会话不会跨文件边界（以保持低内存占用）。
- 若需要跨文件连续性，请使用哈希分桶/外部排序变体。

输出：
  - events_sessionized.parquet：包含会话ID、事件索引、UTC时间戳（毫秒）、会话密钥的事件级行
  - sessions_summary.parquet：每个会话的摘要
  - logs/sessionize_log.json：使用的统计数据和模式
"""

import argparse
import gc
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

FIVE_TUPLE_COLS = ["src_ip", "src_port", "dst_ip", "dst_port", "protocol"]
FALLBACK_COLS = ["dst_port", "protocol"]
BASE_COLS = [
    "ts_utc_ms", "raw_label",
    "Attempted Category", "Attack Category", "Category", "Label"
]


def undirected_pair(a_ip, a_port, b_ip, b_port):
    left = f"{a_ip}:{a_port}"
    right = f"{b_ip}:{b_port}"
    return tuple(sorted([left, right]))


def make_key_cols(df, undirected=False, fallback=False):
    if not fallback:
        for c in FIVE_TUPLE_COLS:
            if c not in df.columns:
                raise KeyError(f"Missing column for 5-tuple mode: {c}")
        if undirected:
            pair = df.apply(lambda r: undirected_pair(r["src_ip"], r["src_port"], r["dst_ip"], r["dst_port"]), axis=1)
            df["sess_key_a"], df["sess_key_b"] = zip(*pair)
            df["sess_key"] = (df["sess_key_a"] + "|" + df["sess_key_b"] + "|" + df["protocol"].astype(str)).astype(
                "category")
            df.drop(columns=["sess_key_a", "sess_key_b"], inplace=True)
        else:
            df["sess_key"] = (
                    df["src_ip"].astype(str) + ":" + df["src_port"].astype(str) + ">" +
                    df["dst_ip"].astype(str) + ":" + df["dst_port"].astype(str) + "|" +
                    df["protocol"].astype(str)
            ).astype("category")
    else:
        if not all(c in df.columns for c in FALLBACK_COLS):
            raise KeyError("Fallback mode requires at least dst_port and protocol.")
        df["sess_key"] = (df["dst_port"].astype(str) + "|" + df["protocol"].astype(str)).astype("category")
    return df


def sessionize_in_file(table, idle_timeout_ms=900_000, undirected=False):
    # Decide mode & select columns
    cols = set(table.column_names)
    have_5tuple = all(c in cols for c in FIVE_TUPLE_COLS)
    need_cols = (FIVE_TUPLE_COLS if have_5tuple else FALLBACK_COLS) + BASE_COLS
    need_cols = [c for c in need_cols if c in cols]

    df = table.select(need_cols).to_pandas(self_destruct=True)
    # Basic dtype downcast
    for c in ["src_port", "dst_port", "protocol"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int32")
    # Clean timestamps
    if "ts_utc_ms" not in df.columns:
        raise KeyError("Missing ts_utc_ms; run normalization first.")
    df = df[~df["ts_utc_ms"].isna()].copy()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    df["ts_utc_ms"] = df["ts_utc_ms"].astype("int64", errors="ignore")

    # Build session key
    df = make_key_cols(df, undirected=undirected, fallback=not have_5tuple)

    # Sort (key, ts) and compute sessions
    df.sort_values(["sess_key", "ts_utc_ms"], inplace=True, kind="mergesort")
    df["gap"] = df.groupby("sess_key", observed=True)["ts_utc_ms"].diff().fillna(idle_timeout_ms + 1)
    df["new_sess_flag"] = (df["gap"] > idle_timeout_ms).astype("int8")
    df["local_sess_idx"] = df.groupby("sess_key", observed=True)["new_sess_flag"].cumsum()
    df["session_id"] = (df["sess_key"].astype(str) + "#" + df["local_sess_idx"].astype(str))
    df["event_index"] = df.groupby("session_id").cumcount()

    # Build summaries
    grp = df.groupby("session_id", as_index=False).agg(
        sess_key=("sess_key", lambda s: s.iloc[0].__str__() if len(s) else ""),
        session_start_ms=("ts_utc_ms", "min"),
        session_end_ms=("ts_utc_ms", "max"),
        flow_count=("ts_utc_ms", "count")
    )
    grp["duration_ms"] = grp["session_end_ms"] - grp["session_start_ms"]

    # Drop temporaries to reduce memory
    df.drop(columns=["gap", "new_sess_flag", "local_sess_idx"], inplace=True, errors="ignore")

    return df, grp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--idle", type=int, default=900)
    ap.add_argument("--undirected", action="store_true")
    args = ap.parse_args()

    inter = Path(args.interim)
    out = Path(args.out)
    logs = Path(args.logs)
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    files = sorted(inter.glob("*.parquet"))
    if not files:
        print(f"[ERR] No parquet files in {inter}")
        return 1

    # Prepare writers (schemas created on first batch)
    events_writer = None
    sessions_writer = None

    import json
    total_rows = 0
    mode_detected = None

    for i, p in enumerate(files):
        # Read table with minimal columns (we select inside the function)
        table = pq.read_table(p)  # low memory: selection happens inside

        # Detect mode from first file
        if mode_detected is None:
            cols = set(table.column_names)
            mode_detected = "5tuple" if all(c in cols for c in FIVE_TUPLE_COLS) else "fallback"

        ev, ss = sessionize_in_file(table, idle_timeout_ms=args.idle * 1000, undirected=args.undirected)
        total_rows += len(ev)

        # Initialize writers lazily
        if events_writer is None and not ev.empty:
            events_writer = pq.ParquetWriter(out / "events_sessionized.parquet",
                                             pa.Table.from_pandas(ev, preserve_index=False).schema,
                                             compression="snappy")
        if sessions_writer is None and not ss.empty:
            sessions_writer = pq.ParquetWriter(out / "sessions_summary.parquet",
                                               pa.Table.from_pandas(ss, preserve_index=False).schema,
                                               compression="snappy")

        # Write and free
        if events_writer and not ev.empty:
            events_writer.write_table(pa.Table.from_pandas(ev, preserve_index=False))
        if sessions_writer and not ss.empty:
            sessions_writer.write_table(pa.Table.from_pandas(ss, preserve_index=False))
        del table, ev, ss
        gc.collect()

    if events_writer: events_writer.close()
    if sessions_writer: sessions_writer.close()

    stats = {"mode": mode_detected, "files_processed": len(files),
             "rows_total": int(total_rows), "idle_timeout_sec": args.idle,
             "undirected": bool(args.undirected)}
    with open(logs / "sessionize_log.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("[OK] mem-optimized sensitization complete:", stats)


if __name__ == "__main__":
    main()
