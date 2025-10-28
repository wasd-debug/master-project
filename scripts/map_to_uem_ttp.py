#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import gc
import json
import logging
import re
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def setup_logging(log_file_path):
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(log_file_path, "w", encoding="utf-8"),
                                  logging.StreamHandler()])
    return logging.getLogger(__name__)


def norm(s: str) -> str:
    if s is None: return ""
    s = str(s).strip().lower()
    s = re.sub(r"[-_/]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s


def parse_protocol_from_key(key: str):
    if "|" in key:
        p = key.split("|")[-1]
        try:
            return int(p)
        except:
            m = {"tcp": 6, "udp": 17, "icmp": 1}
            return m.get(p.strip().lower(), p.strip().lower())
    return None


def parse_ports_from_key(key: str):
    ports = []
    if "|" not in key: return ports
    head = key.split("|")[:-1]
    for seg in head:
        if ">" in seg:
            left, right = seg.split(">", 1)
            for x in (left, right):
                if ":" in x:
                    try:
                        ports.append(int(x.split(":")[-1]))
                    except:
                        pass
        else:
            if ":" in seg:
                try:
                    ports.append(int(seg.split(":")[-1]))
                except:
                    pass
            else:
                try:
                    ports.append(int(seg))
                except:
                    pass
    return ports


def load_rules(path: Path):
    # 不把空白读成 NaN
    df = pd.read_csv(path, keep_default_na=False, na_values=[])

    def _split_clean(val):
        # val 可能是空串/None；统一成小写 tokens
        if val is None: return []
        s = str(val).strip().strip('"').strip("'")
        if not s: return []
        toks = re.split(r"[;,\s]+", s.lower())
        out = []
        for t in toks:
            t = t.strip().strip('"').strip("'")
            if not t or t in {"nan", "none", "null", "\"\"", "''"}:
                continue
            out.append(t)
        return out

    rules = []
    for _, r in df.iterrows():
        rx = str(r.get("label_regex", "")).strip()
        regex = re.compile(rx, flags=re.I) if rx else None

        # any_port_in：只保留数字端口
        ports = set()
        for t in _split_clean(r.get("any_port_in", "")):
            if t.isdigit():
                ports.add(int(t))

        # protocol_in：只允许 {tcp,udp,icmp} 或 {6,17,1}
        protos = set()
        for t in _split_clean(r.get("protocol_in", "")):
            m = {"tcp": 6, "udp": 17, "icmp": 1}
            if t in m:
                protos.add(m[t])
            elif t.isdigit() and int(t) in {1, 6, 17}:
                protos.add(int(t))
            # 其余一律忽略（视作“不门控”）

        rules.append({
            "rule_id": int(r["rule_id"]),
            "regex": regex,
            "ports": ports,  # 空集合 => 不门控
            "protos": protos,  # 空集合 => 不门控
            "technique_id": str(r["technique_id"]).strip().strip('"').strip("'"),
            "tactic": str(r["tactic"]).strip(),
            "confidence": float(r["confidence"]),
            "source": (str(r.get("source", "policy")).strip() or "policy"),
        })
    return rules


def choose_rule(label_n, ports, proto, rules, logger=None, no_gate=False, diag=None):
    best_strict = None
    best_relax = None
    matched_ids = []
    gated_out_ids = []

    best_strict_unknown = None
    best_relax_unknown = None

    for r in rules:
        tech = r["technique_id"]
        if tech in ("NONE", "", "nan"):  # 跳过 Benign
            continue
        rx = r["regex"]
        if rx and not rx.search(label_n):
            continue

        is_unknown = (tech == "UNKNOWN")

        # 放宽（仅用于上限/relax阶段）
        if (best_relax is None or r["confidence"] > best_relax["confidence"]) and not is_unknown:
            best_relax = r
        if (best_relax_unknown is None or r["confidence"] > best_relax_unknown["confidence"]) and is_unknown:
            best_relax_unknown = r

        # 严格门控
        ok = True
        if (not no_gate) and r["ports"]:
            if not any(p in r["ports"] for p in ports):
                ok = False
        if (not no_gate) and r["protos"]:
            if proto not in r["protos"]:
                ok = False

        if not is_unknown:
            matched_ids.append(r["rule_id"])
            if ok:
                if (best_strict is None) or (r["confidence"] > best_strict["confidence"]):
                    best_strict = r
            else:
                gated_out_ids.append(r["rule_id"])
        else:
            # UNKNOWN 不参与 gated_out 统计
            if ok and (best_strict_unknown is None or r["confidence"] > best_strict_unknown["confidence"]):
                best_strict_unknown = r

    # 如果没有正常规则命中，再考虑 UNKNOWN
    if best_strict is None and best_strict_unknown is not None:
        best_strict = best_strict_unknown
    if best_relax is None and best_relax_unknown is not None:
        best_relax = best_relax_unknown
    # 诊断：只要有非 UNKNOWN 的候选被考虑，就算一次 regex 命中
    if diag is not None:
        if best_strict is not None or matched_ids:  # 严格命中或至少命中过正则
            diag["regex_hits"] += 1
        elif best_relax is not None and matched_ids:  # 仅放宽命中，也算正则命中
            diag["regex_hits"] += 1
        if (best_strict is None) and (best_relax is not None) and matched_ids:
            diag["gated_out"] += 1

    return best_strict, best_relax, matched_ids, gated_out_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--coverage", required=True)
    ap.add_argument("--log", default="mapping_run.log")
    ap.add_argument("--debug_no_gate", action="store_true", help="完全忽略端口/协议门控，用于估算上限")
    ap.add_argument("--relax_gate", action="store_true", help="未严格命中时，启用放宽门控（降低置信度）")
    ap.add_argument("--relax_decay", type=float, default=0.85, help="放宽后置信度衰减系数")
    ap.add_argument("--diag_out", default="", help="可选，导出诊断 JSON（按 label 聚合）")
    args = ap.parse_args()

    logger = setup_logging(args.log)
    logger.info(f"{datetime.now()} - Started")

    pf = pq.ParquetFile(Path(args.events))
    rules = load_rules(Path(args.rules))

    writer = None
    total = mapped = unknown = benign_skipped = 0

    cols = ["session_id", "event_index", "ts_utc_ms", "sess_key", "raw_label"]
    have = [c for c in cols if c in pf.schema_arrow.names]
    benign_rx = re.compile(r"(?i)\bbenign\b")

    # 诊断累积器（按归一化后的 label）
    diag = defaultdict(lambda: {"regex_hits": 0, "gated_out": 0, "mapped_strict": 0, "mapped_relax": 0, "unknown": 0})
    gate_block_counter = Counter()  # 统计最常把规则挡住的 rule_id

    for rg in range(pf.num_row_groups):
        logger.info(f"Processing row group {rg + 1}/{pf.num_row_groups}")
        table = pf.read_row_group(rg, columns=have)
        df = table.to_pandas(self_destruct=True)

        # 归一化标签
        df["__lbl__"] = df["raw_label"].map(norm)

        # 跳过 Benign（不计入 total）
        df = df[~df["__lbl__"].str.contains(benign_rx, na=False)]
        logger.info(f"Row group {rg + 1}: {len(df)} non-Benign events")

        # 协议、端口
        df["__proto__"] = df["sess_key"].astype(str).map(parse_protocol_from_key)
        df["__ports__"] = df["sess_key"].astype(str).map(parse_ports_from_key)

        out = []
        for _, row in df.iterrows():
            total += 1
            label_n = row["__lbl__"]
            ports = row["__ports__"]
            proto = row["__proto__"]

            dslot = diag[label_n]
            best_strict, best_relax, matched_ids, gated_ids = choose_rule(
                label_n, ports, proto, rules, logger,
                args.debug_no_gate, dslot
            )
            # 记录谁在门口拦人
            for rid in gated_ids:
                gate_block_counter[rid] += 1

            if best_strict is not None:
                dslot["mapped_strict"] += 1
                r = best_strict
                out.append({
                    "session_id": row["session_id"],
                    "event_index": int(row["event_index"]),
                    "ts_utc_ms": int(row["ts_utc_ms"]),
                    "technique_id": r["technique_id"],
                    "tactic": r["tactic"],
                    "source": r["source"],
                    "confidence": float(r["confidence"]),
                    "raw_label": label_n
                })
                mapped += 1
            else:
                # 严格失败 → 可选放宽
                if args.relax_gate and best_relax is not None:
                    dslot["mapped_relax"] += 1
                    r = best_relax.copy()
                    r["confidence"] = r["confidence"] * args.relax_decay
                    out.append({
                        "session_id": row["session_id"],
                        "event_index": int(row["event_index"]),
                        "ts_utc_ms": int(row["ts_utc_ms"]),
                        "technique_id": r["technique_id"],
                        "tactic": r["tactic"],
                        "source": r["source"] + "_relaxed",
                        "confidence": float(r["confidence"]),
                        "raw_label": label_n
                    })
                    mapped += 1
                else:
                    dslot["unknown"] += 1
                    out.append({
                        "session_id": row["session_id"],
                        "event_index": int(row["event_index"]),
                        "ts_utc_ms": int(row["ts_utc_ms"]),
                        "technique_id": "UNKNOWN",
                        "tactic": "UNKNOWN",
                        "source": "policy",
                        "confidence": 0.2,
                        "raw_label": label_n
                    })

        if out:
            tb = pa.Table.from_pandas(pd.DataFrame(out), preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(Path(args.out), tb.schema, compression="snappy")
            writer.write_table(tb)
        del df, table, out
        gc.collect()

    if writer: writer.close()

    cov = {
        "events_total": int(total),
        "events_mapped": int(mapped),
        "events_unknown": int(total - mapped),
        "mapped_ratio": round(mapped / max(total, 1), 6),
        "unknown_ratio": round((total - mapped) / max(total, 1), 6),
        "rules_count": len(rules),
        "debug_no_gate": bool(args.debug_no_gate),
        "relax_gate": bool(args.relax_gate),
        "relax_decay": args.relax_decay
    }
    Path(args.coverage).write_text(json.dumps(cov, ensure_ascii=False, indent=2), encoding="utf-8")

    # 导出诊断（按 label 汇总 + 谁拦人最多）
    if args.diag_out:
        diag_out = {
            "coverage": cov,
            "by_label": diag,
            "gate_block_top": gate_block_counter.most_common(50)
        }
        Path(args.diag_out).write_text(json.dumps(diag_out, ensure_ascii=False, indent=2), encoding="utf-8")

    logging.getLogger(__name__).info(f"[OK] mapping complete: {cov}")
    print("[OK] mapping complete:", cov)


if __name__ == "__main__":
    main()
