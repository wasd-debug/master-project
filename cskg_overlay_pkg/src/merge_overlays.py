#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json
from pathlib import Path
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-cskg", default="cskg_overlay_pkg/configs/pre_cskg.json")
    ap.add_argument("--attack-subset", default="cskg_overlay_pkg/configs/attack_subset.json")
    ap.add_argument("--d3fend", default="cskg_overlay_pkg/configs/d3fend_mitigations.json")
    ap.add_argument("--engage", default="cskg_overlay_pkg/configs/engage_overlay.json")
    ap.add_argument("--out", default="cskg_overlay_pkg/configs/cskg_enhanced.json")
    args = ap.parse_args()

    base = json.load(open(args.base_cskg, "r", encoding="utf-8"))
    att = json.load(open(args.attack_subset, "r", encoding="utf-8"))
    d3 = json.load(open(args.d3fend, "r", encoding="utf-8")) if Path(args.d3fend).exists() else {}
    eng = json.load(open(args.engage, "r", encoding="utf-8"))

    # build tid -> mitigations
    tid2m = defaultdict(list)
    for e in att.get("mitigates", []):
        tid2m[e["tid"]].append(e["mid"])

    # annotate nodes
    nodes = set(base.get("nodes", []))
    for tid in att.get("techniques", {}).keys():
        nodes.add(tid)

    # copy base as is, then append overlays
    out = dict(base)
    out["nodes"] = sorted(nodes)
    out.setdefault("overlays", {})
    out["overlays"]["attack_subset"] = att
    out["overlays"]["d3fend"] = d3
    out["overlays"]["engage"] = eng

    # attach per-tid attributes block
    tid_attrs = {}
    for tid, tinfo in att.get("techniques", {}).items():
        tid_attrs[tid] = {
            "name": tinfo.get("name", ""),
            "platforms": tinfo.get("platforms", []),
            "tactics": tinfo.get("tactics", []),
            "mitigations": sorted(set(tid2m.get(tid, []))),
            "engage_activities": sorted(set(eng.get("tid_to_engage", {}).get(tid, [])))
        }
    out["overlays"]["per_tid"] = tid_attrs

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Saved {args.out}  nodes={len(out['nodes'])}  per_tid={len(tid_attrs)}")


if __name__ == "__main__":
    main()
# python cskg_overlay_pkg\src\merge_overlays.py ^
#   --base-cskg cskg_overlay_pkg\configs\pre_cskg.json ^
#   --attack-subset cskg_overlay_pkg\configs\attack_subset.json ^
#   --d3fend cskg_overlay_pkg\configs\d3fend_mitigations.json ^
#   --engage cskg_overlay_pkg\configs\engage_overlay.json ^
#   --out cskg_overlay_pkg\configs\cskg_enhanced.json
# Saved .\cskg_overlay_pkg\configs\cskg_enhanced.json  nodes=6  per_tid=6
