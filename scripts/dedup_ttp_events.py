"""
去抖动 / 相邻相同 TTP 合并（跨 row-group 连续）
输入：映射后的 UEM 事件表（Parquet），至少包含：
  session_id, event_index, ts_utc_ms, technique_id, tactic, source, confidence
输出：
  - ttp_events_dedup.parquet：合并后的事件，列含：
      session_id, start_event_index, end_event_index,
      ts_start_ms, ts_end_ms, technique_id, tactic,
      count_merged, confidence_agg, sources_merged
  - dedup_stats.json：合并统计
用法：
  python dedup_ttp_events.py --in data/uem/ttp_events.parquet \
                             --out data/uem/ttp_events_dedup.parquet \
                             --stats logs/dedup_stats.json \
                             --group_by technique \
                             --fuse_window_ms 0 \
                             --conf_reduce max
"""
import argparse, json, gc
from pathlib import Path
from collections import defaultdict
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--group_by", choices=["technique", "technique+tactic"], default="technique",
                    help="相邻是否要求 tactic 也相同")
    ap.add_argument("--fuse_window_ms", type=int, default=0,
                    help="非相邻时允许的时间桥接窗口（毫秒），0=禁用")
    ap.add_argument("--adj_max_gap_ms", type=int, default=-1,
                    help="索引相邻时的最大允许时间间隔（毫秒），<=0 表示不限制")
    ap.add_argument("--conf_reduce", choices=["max", "mean", "first", "last"], default="max",
                    help="合并后 confidence 聚合方式")
    ap.add_argument("--max_run_len", type=int, default=0,
                    help="单个run最大长度（事件数），>0则达到上限立即flush")
    return ap.parse_args()


def flush_run(run, sink_rows, conf_reduce):
    if not run: return
    if conf_reduce == "max":
        conf = max(run["confs"])
    elif conf_reduce == "mean":
        conf = sum(run["confs"]) / len(run["confs"])
    elif conf_reduce == "first":
        conf = run["confs"][0]
    else:
        conf = run["confs"][-1]
    sink_rows.append({
        "session_id": run["sid"],
        "start_event_index": run["start_idx"],
        "end_event_index": run["end_idx"],
        "ts_start_ms": run["start_ts"],
        "ts_end_ms": run["end_ts"],
        "technique_id": run["tech"],
        "tactic": run["tactic"],
        "count_merged": run["count"],
        "confidence_agg": float(conf),
        "sources_merged": ";".join(sorted(run["sources"]))[:512],
    })


def quantiles(arr, qs=(50, 75, 90, 95, 99)):
    if not arr: return {f"p{q}": None for q in qs}
    a = np.array(arr, dtype=np.float64)
    return {f"p{q}": float(np.percentile(a, q)) for q in qs}


def pct(x, y):
    return round((x / max(y, 1)) * 100, 2)


def main():
    args = parse_args()
    pf = pq.ParquetFile(Path(args.inp))

    # 进行中的 run（按 session）
    runs = {}  # sid -> dict
    out_writer = None
    sink_rows = []

    # 总体计数
    total_in = 0
    total_out = 0
    merged_events = 0

    # 诊断计数
    merged_by_adj = 0  # 通过“索引相邻”合并
    merged_by_time = 0  # 通过“时间桥接”合并（非相邻）
    blocked_by_window = 0  # 非相邻但 gap 超过 fuse_window_ms
    blocked_adj_by_cap = 0  # 相邻但 gap 超过 adj_max_gap_ms

    # 诊断分布
    bridged_time_gaps = []  # 成功桥接的时间差（ms）
    adj_time_gaps = []  # 相邻索引的时间差（ms）
    blocked_time_gaps = []  # 非相邻被窗口挡掉的时间差（ms）
    blocked_adj_gaps = []  # 相邻被上限挡掉的时间差（ms）
    run_lengths = []  # 每个 run 合并长度

    # 按 Technique 的 run 统计
    tech_run_stats = defaultdict(lambda: {"runs": 0, "events": 0})

    def _flush_and_diag(run):
        nonlocal total_out, merged_events, run_lengths, tech_run_stats
        flush_run(run, sink_rows, args.conf_reduce)
        total_out += 1
        merged_events += (run["count"] - 1)
        run_lengths.append(run["count"])
        st = tech_run_stats[run["tech"]]
        st["runs"] += 1
        st["events"] += run["count"]

    # 主循环：逐 row-group 流式处理
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(
            rg,
            columns=["session_id", "event_index", "ts_utc_ms", "technique_id", "tactic", "source", "confidence"]
        )
        df = tbl.to_pandas(self_destruct=True)
        df.sort_values(["session_id", "event_index"], inplace=True, kind="mergesort")

        for r in df.itertuples(index=False):
            sid = r.session_id
            ev_idx = int(r.event_index)
            ts = int(r.ts_utc_ms)
            tech = str(r.technique_id)
            tact = str(r.tactic)
            src = str(r.source)
            conf = float(r.confidence)
            total_in += 1

            if sid not in runs:
                runs[sid] = {
                    "sid": sid, "start_idx": ev_idx, "end_idx": ev_idx,
                    "start_ts": ts, "end_ts": ts,
                    "tech": tech, "tactic": tact,
                    "count": 1, "confs": [conf], "sources": {src}
                }
                continue

            cur = runs[sid]
            same_tech = (tech == cur["tech"]) and (
                tact == cur["tactic"] if args.group_by == "technique+tactic" else True)
            idx_adj = (ev_idx == cur["end_idx"] + 1)
            gap_ms = ts - cur["end_ts"]
            gap_ok = (args.fuse_window_ms > 0 and gap_ms <= args.fuse_window_ms)
            adj_ok = (idx_adj and (args.adj_max_gap_ms <= 0 or gap_ms <= args.adj_max_gap_ms))

            # 诊断采样
            if same_tech and idx_adj:
                adj_time_gaps.append(gap_ms)
                if args.adj_max_gap_ms > 0 and gap_ms > args.adj_max_gap_ms:
                    blocked_adj_by_cap += 1
                    blocked_adj_gaps.append(gap_ms)
            elif same_tech and (not idx_adj):
                if args.fuse_window_ms > 0:
                    if gap_ms <= args.fuse_window_ms:
                        bridged_time_gaps.append(gap_ms)
                    else:
                        blocked_by_window += 1
                        blocked_time_gaps.append(gap_ms)

            # 合并条件：同一键 且（相邻且未超 cap，或 非相邻但在时间窗内）
            merge_cond = same_tech and (adj_ok or gap_ok)

            if merge_cond:
                if idx_adj and (args.adj_max_gap_ms <= 0 or gap_ms <= args.adj_max_gap_ms):
                    merged_by_adj += 1
                elif (not idx_adj) and gap_ok:
                    merged_by_time += 1

                # 继续合并
                cur["end_idx"] = ev_idx
                cur["end_ts"] = ts
                cur["count"] += 1
                cur["confs"].append(conf)
                cur["sources"].add(src)
                if 0 < args.max_run_len <= cur["count"]:
                    _flush_and_diag(cur)
                    runs[sid] = {
                        "sid": sid, "start_idx": ev_idx, "end_idx": ev_idx,
                        "start_ts": ts, "end_ts": ts,
                        "tech": tech, "tactic": tact,
                        "count": 1, "confs": [conf], "sources": {src}
                    }
            else:
                _flush_and_diag(cur)
                runs[sid] = {
                    "sid": sid, "start_idx": ev_idx, "end_idx": ev_idx,
                    "start_ts": ts, "end_ts": ts,
                    "tech": tech, "tactic": tact,
                    "count": 1, "confs": [conf], "sources": {src}
                }

            # 批量落盘控内存
            if len(sink_rows) >= 500_000:
                tb = pa.Table.from_pandas(pd.DataFrame(sink_rows), preserve_index=False)
                if out_writer is None:
                    out_writer = pq.ParquetWriter(Path(args.out), tb.schema, compression="snappy")
                out_writer.write_table(tb)
                sink_rows.clear()
                gc.collect()

        del df, tbl
        gc.collect()

    # 收尾
    for sid, cur in runs.items():
        _flush_and_diag(cur)
    runs.clear()

    if sink_rows:
        tb = pa.Table.from_pandas(pd.DataFrame(sink_rows), preserve_index=False)
        if out_writer is None:
            out_writer = pq.ParquetWriter(Path(args.out), tb.schema, compression="snappy")
        out_writer.write_table(tb)
        sink_rows.clear()
    if out_writer: out_writer.close()

    # 技术概览 Top 15
    tech_overview = []
    for t, s in tech_run_stats.items():
        avg_len = s["events"] / max(1, s["runs"])
        tech_overview.append((t, int(s["runs"]), int(s["events"]), round(avg_len, 3)))
    tech_overview.sort(key=lambda x: (-x[1], -x[2]))
    tech_overview = tech_overview[:15]

    stats = {
        "input_events": int(total_in),
        "output_events": int(total_out),
        "merged_events": int(merged_events),
        "reduction_ratio": round(1 - total_out / max(total_in, 1), 6),
        "group_by": args.group_by,
        "fuse_window_ms": args.fuse_window_ms,
        "adj_max_gap_ms": args.adj_max_gap_ms,
        "conf_reduce": args.conf_reduce,
        "diagnostics": {
            "merged_by_adj": int(merged_by_adj),
            "merged_by_time": int(merged_by_time),
            "time_bridge_share_pct": pct(merged_by_time, max(1, merged_by_adj + merged_by_time)),
            "candidate_time_bridges": int(merged_by_time + blocked_by_window),
            "blocked_by_window": int(blocked_by_window),
            "blocked_adjacent_by_cap": int(blocked_adj_by_cap),
            "gap_ms_bridged_quantiles": quantiles(bridged_time_gaps),
            "gap_ms_adjacent_quantiles": quantiles(adj_time_gaps),
            "gap_ms_blocked_quantiles": quantiles(blocked_time_gaps),
            "gap_ms_blocked_adjacent_quantiles": quantiles(blocked_adj_gaps),
            "run_length_quantiles": quantiles(run_lengths),
            "top_techniques_by_runs": [
                {"technique_id": t, "runs": r, "events": e, "avg_len": avg_len}
                for (t, r, e, avg_len) in tech_overview
            ]
        }
    }
    Path(args.stats).write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[OK] dedup:", stats)


if __name__ == "__main__":
    main()
