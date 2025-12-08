#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import csv
import json
from pathlib import Path

import yaml

TARGET_TIDS = ["T1046", "T1071", "T1110", "T1190", "T1498", "T1567.002"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="cskg_overlay_pkg/configs/actions_catalog.yaml")
    ap.add_argument("--csv", default="", help="(可选) engage_to_attack.csv: engage_activity,attack_techniques")
    ap.add_argument("--out", default="cskg_overlay_pkg/configs/engage_overlay.json")
    args = ap.parse_args()

    cat = yaml.safe_load(open(args.catalog, "r", encoding="utf-8"))
    act_defs = {a["id"]: a for a in cat["actions"]}
    engage2acts = cat.get("engage_activity_actions", {})
    pref_by_tid = cat.get("preferred_by_tid", {})

    # 读你（若提供的）Engage→ATT&CK覆盖；否则最小覆盖：仅覆盖6个TTP
    engage2tids = {}
    if args.csv:
        with open(args.csv, "r", encoding="utf-8-sig") as f:
            rdr = csv.DictReader(f)
            for row in rdr:
                eng = row.get("engage_activity", "").strip()
                tids = [t.strip() for t in
                        row.get("attack_techniques", "").replace("；", ";").replace(",", ";").split(";") if t.strip()]
                tids = [t for t in tids if t in TARGET_TIDS]
                if eng and tids:
                    engage2tids[eng] = sorted(set(tids))
    else:
        # 按 preferred_by_tid 的逆映射，给出最小覆盖
        rev = {}
        for tid in TARGET_TIDS:
            rev[tid] = []
        # 用 engage2acts 的“常见活动名”覆盖6个TTP（不严谨，但与preferred保持一致即可）
        rough_map = {
            "Decoy Accounts": ["T1110", "T1071"],
            "Decoy Credentials": ["T1110", "T1071"],
            "Decoy Systems": ["T1046", "T1190", "T1498"],
            "Decoy Network Services": ["T1046", "T1190"],
            "Decoy Content/Files": ["T1567.002", "T1071"],
            "DNS Sinkhole": ["T1046", "T1498", "T1071"]
        }
        engage2tids = {k: [t for t in v if t in TARGET_TIDS] for k, v in rough_map.items()}

    # 反向映射：tid→engage活动
    tid2eng = {}
    for eng, tids in engage2tids.items():
        for t in tids:
            tid2eng.setdefault(t, []).append(eng)

    # 关键：tid→allowed_actions 与数据集动作完全一致
    tid2allowed = {}
    for t in TARGET_TIDS:
        acts = set()
        # 由 Engage 活动推导到动作
        for eng in tid2eng.get(t, []):
            for aid in engage2acts.get(eng, []):
                if aid in act_defs:
                    acts.add(aid)
        # 叠加“数据集偏好动作”（保证一致性）
        for aid in pref_by_tid.get(t, []):
            if aid in act_defs:
                acts.add(aid)
        tid2allowed[t] = sorted(acts)

    out = {
        "engage_to_tids": {k: sorted(v) for k, v in engage2tids.items()},
        "tid_to_engage": {k: sorted(v) for k, v in tid2eng.items()},
        "engage_to_actions": engage2acts,  # 活动→动作
        "preferred_by_tid": pref_by_tid,  # 数据集同源
        "tid_to_allowed_actions": tid2allowed  # 供硬/软掩码直接使用
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Saved {args.out}  activities={len(engage2tids)}  tids={len(tid2eng)}  tid→allowed_actions ready.")


if __name__ == "__main__":
    main()
# python cskg_overlay_pkg\src\fetch_or_ingest_engage.py ^
#   --catalog cskg_overlay_pkg\configs\actions_catalog.yaml ^
#   --out cskg_overlay_pkg\configs\engage_overlay.json
# Saved .\cskg_overlay_pkg\configs\engage_overlay.json  activities=6  tids=6  tid→allowed_actions ready.
