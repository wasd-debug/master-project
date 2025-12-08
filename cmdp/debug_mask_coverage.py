#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import json
from collections import defaultdict


def load_jsonl(p):
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip(): rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    args = ap.parse_args()

    mask = json.load(open(args.mask, "r", encoding="utf-8"))
    tid_allow = {k: set(v) for k, v in mask.items()}

    used_by_tid = defaultdict(set)
    for p in args.datasets:
        for r in load_jsonl(p):
            used_by_tid[r["s"]["tid"]].add(r["a"])

    total = 0;
    missing_tid = 0;
    fully_covered = 0;
    violations = 0
    per_tid_stat = {}
    for tid, used in used_by_tid.items():
        total += 1
        allow = tid_allow.get(tid, set())
        miss = (len(allow) == 0)
        missing_tid += 1 if miss else 0
        not_allowed = used - allow if allow else set()
        viol = len(not_allowed)
        violations += viol
        fully_covered += 1 if (allow and viol == 0) else 0
        per_tid_stat[tid] = {
            "used_cnt": len(used),
            "allow_cnt": len(allow),
            "not_allowed_cnt": len(not_allowed),
            "not_allowed_examples": sorted(list(not_allowed))[:10],
        }

    print("== MASK COVERAGE REPORT ==")
    print(f"TIDs_in_data={total}  TIDs_missing_in_mask={missing_tid}  "
          f"TIDs_fully_covered={fully_covered}  total_dataset_violations={violations}")
    # 若需要细节，打印前 10 个
    leak = [(tid, s["not_allowed_cnt"]) for tid, s in per_tid_stat.items()]
    leak.sort(key=lambda x: x[1], reverse=True)
    for tid, nbad in leak[:10]:
        s = per_tid_stat[tid]
        print(f"- {tid}: used={s['used_cnt']} allow={s['allow_cnt']} not_allowed={s['not_allowed_cnt']}"
              f" examples={s['not_allowed_examples']}")


if __name__ == "__main__":
    main()
