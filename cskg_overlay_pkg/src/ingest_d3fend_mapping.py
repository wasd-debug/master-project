#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="cskg_overlay_pkg/configs/mitigations_to_d3fend.csv")
    ap.add_argument("--attack-subset", default="cskg_overlay_pkg/configs/attack_subset.json")
    ap.add_argument("--out", default="cskg_overlay_pkg/configs/d3fend_mitigations.json")
    args = ap.parse_args()

    subset = json.load(open(args.attack_subset, "r", encoding="utf-8"))
    mids_in_scope = {e["mid"] for e in subset.get("mitigates", [])}

    out = {}
    with open(args.csv, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter=",")
        for row in reader:
            mid = row.get("ATT&CK ID", "").strip()
            if not mid.startswith("M"):  # 只要 M****
                continue
            if mid not in mids_in_scope:
                # 可选：跳过与我们6个TTP无关的M
                continue
            d3 = [x.strip() for x in
                  row.get("Related D3FEND Techniques", "").replace("；", ";").replace(",", ";").split(";") if x.strip()]
            out[mid] = {
                "mitigation": row.get("ATT&CK Enterprise Mitigation", "").strip(),
                "d3fend": d3,
                "comment": row.get("Comment", "").strip() if row.get("Comment") is not None else "",
            }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Saved {args.out}  entries={len(out)}")


if __name__ == "__main__":
    main()
# python .\cskg_overlay_pkg\src\ingest_d3fend_mapping.py --csv .\cskg_overlay_pkg\configs\d3fend.csv
# --attack-subset .\cskg_overlay_pkg\configs\attack_subset.json --out .\cskg_overlay_pkg\configs\d3fend_mitigations.json
# Saved .\cskg_overlay_pkg\configs\d3fend_mitigations.json  entries=15
