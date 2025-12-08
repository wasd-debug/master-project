#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 per-TTP 的动作先验分布（软掩码），不强制依赖 allowlist_assets.yaml。
允许集合的推导优先级：
1) engage_overlay.json 的 tid_to_allowed_actions
2) actions_catalog.yaml + engage_overlay.json 的 engage_to_tids 与 engage_activity_actions
3) 仅 actions_catalog.yaml 的 preferred_by_tid
4) 退路：全动作（不推荐，仅为兜底）

score(tid,a) = w_eng * I[a∈Engage(tid)] + w_pref * pref_rank_weight(a) - beta_cost * norm_cost(a)
prior(a|tid) = softmax(score/τ) over allowed actions

可选：--restrict-to-datasets train.jsonl ... 只对数据集中出现过的动作建先验，防止漂移。
"""
import argparse, json, math, os
from pathlib import Path
import yaml


def load_catalog(p):
    cat = yaml.safe_load(open(p, "r", encoding="utf-8"))
    actions = {a["id"]: a for a in cat["actions"]}
    engage2acts = cat.get("engage_activity_actions", {})
    preferred = cat.get("preferred_by_tid", {})
    return actions, engage2acts, preferred


def load_engage(p):
    if not p or not os.path.exists(p): return {}
    return json.load(open(p, "r", encoding="utf-8"))


def minmax_norm(d):
    if not d: return {}
    vals = list(d.values());
    lo = min(vals);
    hi = max(vals)
    if hi <= lo: return {k: 0.0 for k in d}
    return {k: (v - lo) / (hi - lo) for k, v in d.items()}


def build_allowed_sets(eng_obj, actions, engage2acts, preferred, target_tids=None):
    """
    返回 tid -> allowed_actions 列表
    优先使用 engage_obj['tid_to_allowed_actions']。
    否则由 engage_to_tids + engage_activity_actions 反推并 ∪ preferred_by_tid。
    再否则，仅用 preferred_by_tid。
    """
    tid2allow = {}

    # 1) 直接可用
    t2a = eng_obj.get("tid_to_allowed_actions", {}) if eng_obj else {}
    if t2a:
        for tid, lst in t2a.items():
            tid2allow[tid] = sorted({a for a in lst if a in actions})

    # 2) 反推：engage_to_tids + engage_activity_actions
    if not tid2allow and eng_obj:
        e2t = eng_obj.get("engage_to_tids", {})
        tmp = {}
        for ename, tids in e2t.items():
            for tid in tids:
                for aid in engage2acts.get(ename, []):
                    if aid in actions:
                        tmp.setdefault(tid, set()).add(aid)
        # 合并 preferred
        for tid, lst in preferred.items():
            for aid in lst:
                if aid in actions:
                    tmp.setdefault(tid, set()).add(aid)
        tid2allow = {k: sorted(v) for k, v in tmp.items()}

    # 3) 仅 preferred
    if not tid2allow:
        tid2allow = {tid: [aid for aid in aids if aid in actions]
                     for tid, aids in preferred.items() if aids}

    # 4) 兜底：全动作（仅当上述都没有）
    if not tid2allow and actions:
        all_acts = sorted(actions.keys())
        if target_tids:
            tid2allow = {tid: all_acts[:] for tid in target_tids}
        else:
            tid2allow = {"*": all_acts[:]}

    return tid2allow


def per_tid_engage_actions(eng_obj, engage2acts):
    """
    构造 tid -> {由 Engage 活动映射而来的动作集合}，用于 w_eng 加分。
    """
    if not eng_obj: return {}
    e2t = eng_obj.get("engage_to_tids", {})
    tid2engacts = {}
    for ename, tids in e2t.items():
        acts = engage2acts.get(ename, [])
        for tid in tids:
            s = tid2engacts.setdefault(tid, set())
            for a in acts: s.add(a)
    return tid2engacts


def read_dataset_used_actions_by_tid(jsonl_paths):
    """
    可选：读取数据集，统计 tid -> 出现过的动作集合。
    """
    used = {}
    for p in jsonl_paths or []:
        if not os.path.exists(p): continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                obj = json.loads(line)
                tid = obj["s"]["tid"];
                aid = obj["a"]
                used.setdefault(tid, set()).add(aid)
    return {k: sorted(v) for k, v in used.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="cskg_overlay_pkg/configs/actions_catalog.yaml")
    ap.add_argument("--engage", default="cskg_overlay_pkg/configs/engage_overlay.json")
    ap.add_argument("--allowlist", default="", help="可选：仍支持 allowlist_assets.yaml（但不强制）")
    ap.add_argument("--out", default="cskg_overlay_pkg/configs/next_soft_prior.json")
    ap.add_argument("--w-eng", type=float, default=1.0)
    ap.add_argument("--w-pref", type=float, default=1.0)
    ap.add_argument("--beta-cost", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--restrict-to-datasets", nargs="*", default=[],
                    help="可选：一个或多个 JSONL（train/valid/test），只对数据集中出现过的动作建先验")
    args = ap.parse_args()

    # 真源
    actions, engage2acts, preferred = load_catalog(args.catalog)
    eng_obj = load_engage(args.engage)

    # 允许集合：优先 allowlist；否则自动推导
    tid2allowed = {}
    if args.allowlist and os.path.exists(args.allowlist):
        allow = yaml.safe_load(open(args.allowlist, "r", encoding="utf-8"))
        for item in allow.get("actions", []):
            aid = item["action_id"]
            for tid in item.get("applies_to_tids", []):
                if aid in actions:
                    tid2allowed.setdefault(tid, set()).add(aid)
        tid2allowed = {k: sorted(v) for k, v in tid2allowed.items()}
    else:
        # 自动推导
        tids_all = list(preferred.keys())
        tid2allowed = build_allowed_sets(eng_obj, actions, engage2acts, preferred, tids_all)

    # （可选）限制到数据集真实出现的动作，避免先验覆盖到未训练到的动作
    if args.restrict - to - datasets if False else None:  # just placate linters
        pass
    ds_used = read_dataset_used_actions_by_tid(args.restrict_to_datasets)
    if ds_used:
        for tid, allow in list(tid2allowed.items()):
            inter = sorted(set(allow) & set(ds_used.get(tid, [])))
            if inter:
                tid2allowed[tid] = inter
            # 若交集空，则保留原 allow（避免覆盖缺失时把先验清空）

    # 成本归一
    raw_cost = {aid: (a.get("cost", {}).get("op", 0.0) + a.get("cost", {}).get("risk", 0.0))
                for aid, a in actions.items()}
    cost_norm = minmax_norm(raw_cost)

    # per-TID 的“Engage覆盖动作”
    tid2engacts = per_tid_engage_actions(eng_obj, engage2acts)

    # 计算 per-TID 先验
    out = {}
    for tid, allow in tid2allowed.items():
        if not allow: continue

        # 偏好顺序权重
        pref_seq = preferred.get(tid, [])
        rank_w = {}
        for i, aid in enumerate(pref_seq):
            rank_w[aid] = [1.0, 0.7, 0.5][i] if i < 3 else 0.3

        # 打分
        scores = {}
        eng_set = set(tid2engacts.get(tid, []))
        for aid in allow:
            s = 0.0
            s += args.w_eng * (1.0 if aid in eng_set else 0.0)
            s += args.w_pref * rank_w.get(aid, 0.0)
            s += - args.beta_cost * cost_norm.get(aid, 0.0)
            scores[aid] = s

        # softmax
        tau = max(1e-6, float(args.tau))
        exps = {aid: math.exp(scores[aid] / tau) for aid in allow}
        Z = sum(exps.values()) or 1.0
        out[tid] = {aid: (exps[aid] / Z) for aid in allow}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Saved {args.out}  tids={len(out)}  (每个tid内概率和=1)")
    # 简短提示
    if not os.path.exists(args.allowlist):
        print("[info] 未提供 allowlist_assets.yaml，已按 engage_overlay / catalog 自动推导允许集合。")
    if args.restrict_to_datasets:
        print("[info] 已根据数据集出现过的动作做了限制，避免先验覆盖未见样本。")


if __name__ == "__main__":
    main()

# 仅依据 engage_overlay.json + actions_catalog.yaml 自动推导允许集合并生成软先验

#   --restrict-to-datasets cmdp\dataset\C_synth\train.jsonl cmdp\dataset\C_synth\valid.jsonl
# python .\cskg_overlay_pkg\src\gen_soft_prior.py --catalog .\cskg_overlay_pkg\configs\actions_catalog.yaml
# --engage .\cskg_overlay_pkg\configs\engage_overlay.json --out .\cskg_overlay_pkg\configs\next_soft_prior.json
# --w-eng 1.0 --w-pref 1.0 --beta-cost 0.5 --tau 0.7
# --restrict-to-datasets cmdp\dataset\C_synth\train.jsonl cmdp\dataset\C_synth\valid.jsonl
# Saved .\cskg_overlay_pkg\configs\next_soft_prior.json  tids=6  (每个tid内概率和=1)
# [info] 未提供 allowlist_assets.yaml，已按 engage_overlay / catalog 自动推导允许集合。
# [info] 已根据数据集出现过的动作做了限制，避免先验覆盖未见样本。
