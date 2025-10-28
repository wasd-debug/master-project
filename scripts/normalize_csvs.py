"""
将 Kaggle 下载的 CSE/CIC 风格 IDS CSV 文件标准化为统一的 Parquet 文件。
- 分块读取以处理大文件
- 规范化关键列（流 ID、IP/端口、协议、时间戳、标签）
- 将时间戳解析为 UTC 并添加 ts_utc_ms
- 将 "Infinity"/"-Infinity" 字符串及 +/-inf 替换为 NaN
- 安全地强制转换数值列
- 按文件删除重复行（子集可配置）
- 每个源 CSV 文件写入 parquet（snappy 压缩），并为每个文件生成一个 QC 日志
用法：
  python normalize_csvs.py --raw data/raw --out data/interim --logs logs --chunksize 300000
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# 列名映射
CANON_MAP = {
    # Canonical name : possible variants in source CSVs
    "flow_id": ["Flow ID", "FlowID", "FID"],
    "src_ip": ["Source IP", "Src IP", "SrcIP", "Src IP Address"],
    "src_port": ["Source Port", "Src Port", "SrcPort"],
    "dst_ip": ["Destination IP", "Dst IP", "DstIP", "Dst IP Address"],
    "dst_port": ["Destination Port", "Dst Port", "DstPort"],
    "protocol": ["Protocol", "Proto"],
    "timestamp": ["Timestamp", "Flow Timestamp", "StartTime", "Start Time", "Flow Start"],
    "raw_label": ["Label", "Attack", "Category"]
}

REVERSE_MAP = None  # built at runtime


def build_reverse_map():
    """构建列名映射，建立反向Map"""
    global REVERSE_MAP
    REVERSE_MAP = {}
    for canon, variants in CANON_MAP.items():
        for v in variants:
            REVERSE_MAP[v.lower()] = canon


def canonicalize_columns(df):
    """将已知列重命名为规范名称；其他列保持不变"""
    new_cols = {}
    for c in df.columns:
        key = c.lower().strip()
        if key in REVERSE_MAP:
            new_cols[c] = REVERSE_MAP[key]
        else:
            new_cols[c] = c  # keep original
    df = df.rename(columns=new_cols)
    return df


def parse_timestamp_to_utc_ms(s):
    """将字符串解析为自纪元以来的UTC毫秒数。将无时区信息的时间视为UTC（记录此假设）"""
    # Pandas的to_datetime函数在utc=True的情况下，会将未指定时区的时间戳转换为UTC时区的时间戳
    ts = pd.to_datetime(s, errors="coerce", utc=True)
    # 转换为自纪元以来的毫秒数；NaT -> NaN
    # 在pandas 1.4及以上版本中，.view已被弃用；请使用.astype('int64')
    arr = ts.astype("int64")
    # NaT在对象领域中表示为NaN；在这里它变成了-9223372036854775808；要对其进行保护
    # Convert negatives (NaT) to np.nan
    arr = np.where(arr < 0, np.nan, arr)
    ms = arr // 1_000_000  # ns -> ms
    return pd.Series(ms, index=s.index)


def coerce_numeric(df):
    """尝试在可能的情况下将非关键列转换为数值（安全强制转换）"""
    key_cols = {"flow_id", "src_ip", "src_port", "dst_ip", "dst_port", "protocol", "timestamp", "raw_label"}
    for c in df.columns:
        if c in key_cols:
            continue
        if df[c].dtype == object:
            # 尝试将诸如“1.23”“Infinity”“-Infinity”之类的字符串转换为数值
            df[c] = pd.to_numeric(df[c], errors="ignore")
    return df


def replace_infinities_and_strings(df):
    # 替换常见的字符串表示形式
    df = df.replace({"Infinity": np.nan, "-Infinity": np.nan, "inf": np.nan, "-inf": np.nan})
    # Replace actual +/-inf
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            s = df[c]
            s = s.replace([np.inf, -np.inf], np.nan)
            df[c] = s
    return df


def drop_dupes(df):
    # 如果（flow_id，timestamp）两者都存在，则优先选择重复项；否则选择整行哈希
    subset = []
    if "flow_id" in df.columns:
        subset.append("flow_id")
    if "timestamp" in df.columns:
        subset.append("timestamp")
    if subset:
        before = len(df)
        df = df.drop_duplicates(subset=subset, keep="first")
        after = len(df)
        removed = before - after
        return df, removed, f"subset={subset}"
    else:
        before = len(df)
        df = df.drop_duplicates(keep="first")
        after = len(df)
        removed = before - after
        return df, removed, "subset=ALL_COLUMNS"


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def process_csv(in_path: Path, out_dir: Path, logs_dir: Path, chunksize: int = 300_000):
    relname = in_path.name
    out_path = out_dir / (relname.rsplit(".", 1)[0] + ".parquet")
    log_path = logs_dir / (relname.rsplit(".", 1)[0] + "_normalize_log.json")
    stats = {
        "source_csv": str(in_path),
        "sha256": sha256_of_file(in_path),
        "rows_in": 0,
        "rows_out": 0,
        "dupe_removed": 0,
        "dupe_rule": None,
        "nan_counts_sample": {},
        "columns_final": None,
        "ts_parse_fail": 0,
    }

    # Prepare ParquetWriter (schema decided by first chunk)
    writer = None
    total_dupes = 0
    total_in = 0
    total_out = 0
    ts_fail = 0

    # Read in chunks
    # Note: We'll let pandas infer dtypes, but ensure object for safe cleaning first
    # We'll pass na_values to capture common strings.
    for i, chunk in enumerate(pd.read_csv(in_path, chunksize=chunksize, low_memory=False, encoding="utf-8",
                                          na_values=["Infinity", "-Infinity", "inf", "-inf", "NaN"])):
        # Ensure columns are strings
        chunk.columns = [str(c) for c in chunk.columns]
        # Canonicalize column names
        chunk = canonicalize_columns(chunk)

        # Ensure key columns exist (some may be absent in a subset—fill if missing)
        for need in ["flow_id", "src_ip", "src_port", "dst_ip", "dst_port", "protocol", "timestamp", "raw_label"]:
            if need not in chunk.columns:
                chunk[need] = pd.NA

        # Normalize protocol (optional: keep numeric)
        # If protocol is object, try to coerce to numeric where possible
        if chunk["protocol"].dtype == object:
            chunk["protocol"] = pd.to_numeric(chunk["protocol"], errors="ignore")

        # Timestamp to UTC ms
        ts_ms = parse_timestamp_to_utc_ms(chunk["timestamp"].astype(str))
        ts_fail += int(ts_ms.isna().sum())
        chunk["ts_utc_ms"] = ts_ms

        # Replace infinities
        chunk = replace_infinities_and_strings(chunk)

        # Coerce numerics for non-key columns
        chunk = coerce_numeric(chunk)

        # Drop duplicates (within-chunk)
        chunk, removed, rule = drop_dupes(chunk)
        total_dupes += removed

        # 在 table = pa.Table.from_pandas(chunk, preserve_index=False) 之前添加
        if writer is not None:
            # 统一数据类型以匹配现有 schema
            existing_schema = writer.schema
            for col_name in chunk.columns:
                if col_name in existing_schema.names:
                    expected_type = existing_schema.field(col_name).type
                    if chunk[col_name].dtype != expected_type:
                        try:
                            # 尝试转换为期望的数据类型
                            if str(expected_type) == 'double':
                                chunk[col_name] = pd.to_numeric(chunk[col_name], errors='coerce')
                            elif str(expected_type) == 'int64':
                                chunk[col_name] = pd.to_numeric(chunk[col_name], errors='coerce').astype('Int64')
                        except:
                            pass  # 如果转换失败，保持原样

        # Append to Parquet
        # 替换 table = pa.Table.from_pandas(chunk, preserve_index=False) 这一行
        if writer is None:
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
            stats["columns_final"] = list(chunk.columns)
            stats["dupe_rule"] = rule
        else:
            # 使用现有 schema 来创建 table，确保数据类型一致性
            table = pa.Table.from_pandas(chunk, schema=writer.schema, preserve_index=False)
        writer.write_table(table)

        total_in += len(chunk) + removed  # before drop
        total_out += len(chunk)

        # For the first chunk, capture NaN counts of a sample of important columns
        if i == 0:
            sample_cols = [c for c in
                           ["flow_id", "src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp", "ts_utc_ms",
                            "raw_label"] if c in chunk.columns]
            stats["nan_counts_sample"] = {c: int(chunk[c].isna().sum()) for c in sample_cols}

    if writer is not None:
        writer.close()

    stats["rows_in"] = total_in
    stats["rows_out"] = total_out
    stats["dupe_removed"] = total_dupes
    stats["ts_parse_fail"] = ts_fail

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    return out_path, log_path


def main():
    # python normalize_csvs.py --raw data/raw/csv --out data/interim --logs logs --chunksize 300000
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=str, required=True, help="Directory containing Kaggle CSVs")
    parser.add_argument("--out", type=str, required=True, help="Directory to write normalized Parquet files")
    parser.add_argument("--logs", type=str, required=True, help="Directory to write QC logs")
    parser.add_argument("--glob", type=str, default="*.csv", help="Glob pattern for input CSVs")
    parser.add_argument("--chunksize", type=int, default=300_000, help="CSV chunk size")
    args = parser.parse_args()

    raw_dir = Path(args.raw)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = Path(args.logs)
    logs_dir.mkdir(parents=True, exist_ok=True)

    build_reverse_map()

    csv_files = sorted(raw_dir.glob(args.glob))
    if not csv_files:
        print(f"[WARN] No CSV files found under {raw_dir} with pattern {args.glob}", file=sys.stderr)
        sys.exit(1)

    manifest = []
    for p in csv_files:
        print(f"[INFO] Processing {p.name} ...")
        out_path, log_path = process_csv(p, out_dir, logs_dir, chunksize=args.chunksize)
        print(f"[OK]  -> {out_path.name} ; log: {log_path.name}")
        manifest.append({"source": str(p), "out": str(out_path), "log": str(log_path)})

    man_path = logs_dir / "normalize_manifest.json"
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[DONE] Manifest written: {man_path}")


if __name__ == "__main__":
    main()
