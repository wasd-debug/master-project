#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import json
import os
from pathlib import Path

import yaml


def load_allowlist(path_yaml):
    allow = yaml.safe_load(open(path_yaml, "r", encoding="utf-8"))
    tid2allow = {}
    for item in allow.get("actions", []):
        aid = item["action_id"]
        for tid in item.get("applies_to_tids", []):
            tid2allow.setdefault(tid, set()).add(aid)
    return {k: sorted(v) for k, v in tid2allow.items()}


def load_from_engage_overlay(path_json):
    obj = json.load(open(path_json, "r", encoding="utf-8"))
    # 直接给出 tid_to_allowed_actions 的优先使用
    if "tid_to_allowed_actions" in obj and obj["tid_to_allowed_actions"]:
        return {k: sorted(set(v)) for k, v in obj["tid_to_allowed_actions"].items()}
    # 否则尝试由 engage_to_tids + engage_to_actions 反推
    e2t = obj.get("engage_to_tids", {})
    # actions_catalog.yaml 里定义了 engage_activity_actions，故这里只返回“活动→TID”的骨架
    return None  # 让上层再结合 catalog 来推导


def build_from_catalog_and_overlay(catalog_yaml, engage_json=None):
    cat = yaml.safe_load(open(catalog_yaml, "r", encoding="utf-8"))
    act_defs = {a["id"]: a for a in cat["actions"]}
    engage2acts = cat.get("engage_activity_actions", {})
    pref_by_tid = cat.get("preferred_by_tid", {})

    # 初始：用 preferred_by_tid 先填一遍
    tid2allow = {}
    for tid, aids in pref_by_tid.items():
        tid2allow.setdefault(tid, set()).update([a for a in aids if a in act_defs])

    # 若有 engage_overlay，再并上 “活动→动作” 映射到 TID
    if engage_json and os.path.exists(engage_json):
        obj = json.load(open(engage_json, "r", encoding="utf-8"))
        e2t = obj.get("engage_to_tids", {})
        for eng_name, tids in e2t.items():
            for tid in tids:
                for aid in engage2acts.get(eng_name, []):
                    if aid in act_defs:
                        tid2allow.setdefault(tid, set()).add(aid)

    return {k: sorted(v) for k, v in tid2allow.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allowlist", default="cskg_overlay_pkg/configs/allowlist_assets.yaml")
    ap.add_argument("--engage", default="cskg_overlay_pkg/configs/engage_overlay.json")
    ap.add_argument("--catalog", default="cskg_overlay_pkg/configs/actions_catalog.yaml")
    ap.add_argument("--out-unigram", default="cskg_overlay_pkg/configs/next_mask_unigram.json")
    ap.add_argument("--check-datasets", nargs="*", default=[], help="(可选) JSONL数据：校验动作一致性")
    args = ap.parse_args()

    tid2allow = None
    # 1) allowlist 优先
    if os.path.exists(args.allowlist):
        print(f"[info] using allowlist: {args.allowlist}")
        tid2allow = load_allowlist(args.allowlist)
    else:
        # 2) 尝试 engage_overlay
        if os.path.exists(args.engage):
            print(f"[info] no allowlist, probing engage_overlay: {args.engage}")
            t = load_from_engage_overlay(args.engage)
            if t is not None:
                tid2allow = t
        # 3) 用 catalog (+ engage) 推导
        if tid2allow is None and os.path.exists(args.catalog):
            print(f"[info] building allow from catalog (+ engage if present)")
            tid2allow = build_from_catalog_and_overlay(args.catalog,
                                                       args.engage if os.path.exists(args.engage) else None)

    if not tid2allow:
        raise SystemExit("[ERR] 无法生成硬掩码：缺少 allowlist / engage_overlay / actions_catalog 任一可用来源。")

    Path(args.out_unigram).parent.mkdir(parents=True, exist_ok=True)
    json.dump(tid2allow, open(args.out_unigram, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Saved {args.out_unigram}  tids={len(tid2allow)}")

    # 可选：校验数据集动作是否全部包含于 allow 定义
    import json as _json
    all_actions = set()
    for v in tid2allow.values(): all_actions.update(v)
    for p in args.check_datasets:
        used = set()
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = _json.loads(line)
                    used.add(obj["a"])
        diff = used - all_actions
        if diff:
            print(f"[WARN] {p} 中存在未在允许表定义的动作ID：{sorted(diff)}")
        else:
            print(f"[OK] {p} 动作ID与允许表一致。")


if __name__ == "__main__":
    main()
# python .\cskg_overlay_pkg\src\build_masks_from_allowlist.py --engage .\cskg_overlay_pkg\configs\engage_overlay.json
# --catalog .\cskg_overlay_pkg\configs\actions_catalog.yaml
# --out-unigram .\cskg_overlay_pkg\configs\next_mask_unigram.json
# --check-datasets .\cmdp\dataset\C_synth\train.jsonl .\cmdp\dataset\C_synth\valid.jsonl
# [info] no allowlist, probing engage_overlay: .\cskg_overlay_pkg\configs\engage_overlay.json
# Saved .\cskg_overlay_pkg\configs\next_mask_unigram.json  tids=6
# [WARN] .\cmdp\dataset\C_synth\train.jsonl 中存在未在允许表定义的动作ID：['isolate:net-segment']
# [WARN] .\cmdp\dataset\C_synth\valid.jsonl 中存在未在允许表定义的动作ID：['isolate:net-segment']
