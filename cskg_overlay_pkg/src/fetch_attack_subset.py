#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import json
import requests
from pathlib import Path

DEFAULT_STIX_URL = ("https://raw.githubusercontent.com/mitre-attack/"
                    "attack-stix-data/master/enterprise-attack/enterprise-attack.json")

TARGET_TIDS = ["T1046", "T1071", "T1110", "T1190", "T1498", "T1567.002"]


def load_stix(stix_file=None, stix_url=DEFAULT_STIX_URL):
    if stix_file:
        return json.load(open(stix_file, "r", encoding="utf-8"))
    r = requests.get(stix_url, timeout=60)
    r.raise_for_status()
    return r.json()


def external_id(obj, source_name="mitre-attack"):
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == source_name and ref.get("external_id"):
            return ref["external_id"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tids", nargs="*", default=TARGET_TIDS, help="TIDs to keep")
    ap.add_argument("--stix-file", default="", help="Use local enterprise-attack.json if provided")
    ap.add_argument("--stix-url", default=DEFAULT_STIX_URL)
    ap.add_argument("--out", default="cskg_overlay_pkg/configs/attack_subset.json")
    args = ap.parse_args()

    bundle = load_stix(args.stix_file or None, args.stix_url)
    objs = bundle.get("objects", [])

    # index by id
    by_id = {o.get("id"): o for o in objs}

    # 1) collect techniques (attack-pattern)
    techniques = {}
    stix_to_tid = {}
    for o in objs:
        if o.get("type") != "attack-pattern": continue
        tid = external_id(o, "mitre-attack")
        if not tid: continue
        if tid not in args.tids: continue
        stix_to_tid[o["id"]] = tid
        techniques[tid] = {
            "stix_id": o["id"],
            "name": o.get("name", ""),
            "description": o.get("description", ""),
            "platforms": o.get("x_mitre_platforms", []),
            "tactics": [p["phase_name"] for p in o.get("kill_chain_phases", [])
                        if p.get("kill_chain_name") == "mitre-attack"],
            "is_subtechnique": o.get("x_mitre_is_subtechnique", False),
            "revoked": o.get("revoked", False),
            "deprecated": o.get("x_mitre_deprecated", False)
        }

    # 2) mitigations (course-of-action) and mitigates relations
    mitigations = {}
    stix_to_mid = {}
    mitigates_edges = []  # {mid, tid}

    for o in objs:
        if o.get("type") == "course-of-action":
            mid = external_id(o, "mitre-attack")
            if not mid: continue
            mitigations[mid] = {
                "stix_id": o["id"], "name": o.get("name", ""),
                "description": o.get("description", ""),
            }
            stix_to_mid[o["id"]] = mid

    for o in objs:
        if o.get("type") != "relationship": continue
        if o.get("relationship_type") != "mitigates": continue
        src = o.get("source_ref");
        tgt = o.get("target_ref")
        if src in stix_to_mid and tgt in stix_to_tid:
            tid = stix_to_tid[tgt];
            mid = stix_to_mid[src]
            if tid in techniques:  # only keep our 6 TTPs
                mitigates_edges.append({"mid": mid, "tid": tid})

    out = {
        "techniques": techniques,
        "mitigations": {m: v for m, v in mitigations.items()
                        if any(e["mid"] == m for e in mitigates_edges)},
        "mitigates": mitigates_edges
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(
        f"Saved {args.out}  techniques={len(techniques)}  mitigations={len(out['mitigations'])}  edges={len(mitigates_edges)}")


if __name__ == "__main__":
    main()

# python .\cskg_overlay_pkg\src\fetch_attack_subset.py --out .\cskg_overlay_pkg\configs\attack_subset.json
# Saved .\cskg_overlay_pkg\configs\attack_subset.json  techniques=6  mitigations=15  edges=19
