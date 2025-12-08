#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import json
import os
import yaml
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn


# ----- Policy -----
class PolicyNet(nn.Module):
    def __init__(self, n_tid, n_plat, n_seg, n_act, hidden=128):
        super().__init__()
        self.emb_tid = nn.Embedding(n_tid, 32)
        self.emb_plat = nn.Embedding(n_plat, 8)
        self.emb_seg = nn.Embedding(n_seg, 8)
        self.mlp = nn.Sequential(
            nn.Linear(32 + 8 + 8 + 1, hidden),
            nn.ReLU(), nn.Linear(hidden, hidden),
            nn.ReLU(), nn.Linear(hidden, n_act)
        )

    def forward(self, T, P, G, D):
        x = torch.cat([self.emb_tid(T), self.emb_plat(P), self.emb_seg(G), D], dim=1)
        return self.mlp(x)


# ----- IO -----
def load_jsonl(p):
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def apply_mask(logits, tid, allow_map, act_stoi):
    if not allow_map: return logits
    allow = allow_map.get(tid, None)
    if not allow: return logits
    idxs = [act_stoi[a] for a in allow if a in act_stoi]
    if not idxs: return logits
    mask = torch.full_like(logits, float("-inf"))
    mask[idxs] = 0.0
    return logits + mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--epoch", type=int, default=20)
    ap.add_argument("--hard_mask", default="")
    ap.add_argument("--soft_prior", default="")
    ap.add_argument("--catalog", default="cskg_overlay_pkg/configs/actions_catalog.yaml")
    ap.add_argument("--outdir", default="")
    # 如果你想强制“掩码参与决策”，再加这个开关；默认不参加，只用于判分
    ap.add_argument("--mask_for_decision", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = Path(args.run_dir)
    vocab = json.load(open(run / "vocab.json", "r", encoding="utf-8"))
    tid_itos, plat_itos, seg_itos, act_itos = vocab["tid_itos"], vocab["plat_itos"], vocab["seg_itos"], vocab[
        "act_itos"]
    tid_stoi = {s: i for i, s in enumerate(tid_itos)}
    plat_stoi = {s: i for i, s in enumerate(plat_itos)}
    seg_stoi = {s: i for i, s in enumerate(seg_itos)}
    act_stoi = {s: i for i, s in enumerate(act_itos)}

    # 模型
    n_tid, n_plat, n_seg, n_act = len(tid_itos), len(plat_itos), len(seg_itos), len(act_itos)
    policy = PolicyNet(n_tid, n_plat, n_seg, n_act, hidden=128).to(device)
    ckpt = torch.load(run / f"policy_ep{args.epoch}.pt", map_location=device)
    policy.load_state_dict(ckpt["state_dict"]);
    policy.eval()

    # 掩码 / 先验 / 成本
    allow_map = {}
    hard_mask_used = False
    if args.hard_mask and os.path.exists(args.hard_mask):
        m = json.load(open(args.hard_mask, "r", encoding="utf-8"))
        allow_map = {k: list(v) for k, v in m.items()}
        hard_mask_used = True

    soft_prior = {}
    soft_prior_used = False
    if args.soft_prior and os.path.exists(args.soft_prior):
        sp = json.load(open(args.soft_prior, "r", encoding="utf-8"))
        soft_prior = {tid: {a: float(p) for a, p in d.items()} for tid, d in sp.items()}
        soft_prior_used = True

    costs = {}
    if args.catalog and os.path.exists(args.catalog):
        cat = yaml.safe_load(open(args.catalog, "r", encoding="utf-8"))
        for a in cat.get("actions", []):
            costs[a["id"]] = float(a.get("cost", {}).get("op", 0.0)) + float(a.get("cost", {}).get("risk", 0.0))

    rows = load_jsonl(args.test)

    n = 0
    policy_violations = 0
    dataset_violations = 0
    sum_cost = 0.0
    sum_benefit = 0.0
    # 统计哪些动作在违规（策略/数据集两个维度）
    pv_counter = Counter()
    dv_counter = Counter()
    pv_by_tid = defaultdict(int)
    dv_by_tid = defaultdict(int)

    with torch.no_grad():
        for r in rows:
            s = r["s"]
            T = torch.tensor([tid_stoi[s["tid"]]], dtype=torch.long, device=device)
            P = torch.tensor([plat_stoi.get(s.get("platform", "linux"), 0)], dtype=torch.long, device=device)
            G = torch.tensor([seg_stoi.get(s.get("seg", "dmz"), 0)], dtype=torch.long, device=device)
            D = torch.tensor([[float(s.get("depth", 0))]], dtype=torch.float32, device=device)

            logits = policy(T, P, G, D).squeeze(0)  # [A]
            logits_for_decision = apply_mask(logits.clone(), s["tid"], allow_map, act_stoi) if (
                        args.mask_for_decision and allow_map) else logits
            a_idx = int(torch.argmax(logits_for_decision).item())
            a_id = act_itos[a_idx]

            # ---- 判违例（策略）----
            if allow_map:
                allow = allow_map.get(s["tid"], [])
                if allow and (a_id not in allow):
                    policy_violations += 1
                    pv_counter[a_id] += 1
                    pv_by_tid[s["tid"]] += 1

                # ---- 判违例（数据集真实动作）----
                gt = r["a"]
                if allow and (gt not in allow):
                    dataset_violations += 1
                    dv_counter[gt] += 1
                    dv_by_tid[s["tid"]] += 1

            # 成本/收益
            sum_cost += float(costs.get(a_id, 0.0))
            if soft_prior and (s["tid"] in soft_prior) and (a_id in soft_prior[s["tid"]]):
                sum_benefit += float(soft_prior[s["tid"]][a_id])
            else:
                sum_benefit += 1.0

            n += 1

    ratio = (sum_benefit / max(1e-8, sum_cost)) if sum_cost > 0 else float('inf')
    pv_rate = policy_violations / max(1, n)
    dv_rate = dataset_violations / max(1, n)

    outdir = Path(args.outdir or (run / "eval"))
    outdir.mkdir(parents=True, exist_ok=True)

    report = {
        "n_steps": n,
        "policy_violation_rate": pv_rate,
        "dataset_violation_rate": dv_rate,
        "policy_violations": policy_violations,
        "dataset_violations": dataset_violations,
        "policy_violation_top": pv_counter.most_common(10),
        "dataset_violation_top": dv_counter.most_common(10),
        "policy_violation_by_tid": dict(pv_by_tid),
        "dataset_violation_by_tid": dict(dv_by_tid),
        "benefit_sum": sum_benefit,
        "cost_sum": sum_cost,
        "cost_benefit_ratio": ratio,
        "hard_mask_used": hard_mask_used,
        "soft_prior_used": soft_prior_used,
        "decision_mask_applied": bool(args.mask_for_decision)
    }
    json.dump(report, open(outdir / "eval_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    with open(outdir / "eval_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"steps={n}\n"
                f"policy_violations={policy_violations} rate={pv_rate:.4f}\n"
                f"dataset_violations={dataset_violations} rate={dv_rate:.4f}\n"
                f"benefit_sum={sum_benefit:.4f}\n"
                f"cost_sum={sum_cost:.4f}\n"
                f"ratio={ratio:.4f}\n"
                f"decision_mask_applied={bool(args.mask_for_decision)}\n")
    print("== Eval ==")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    # 打印最后一轮训练日志（若有）
    logp = run / "train_log.csv"
    if os.path.exists(logp):
        with open(logp, "r", encoding="utf-8") as f:
            lines = f.read().strip().splitlines()
        if len(lines) > 1:
            last = lines[-1].split(",")
            print(f"[convergence] last_epoch ce={last[1]} "
                  f"{'cql=' + last[2] if len(last) > 3 else ''} "
                  f"kl={(last[3] if len(last) > 3 else 'NA')} "
                  f"cost={(last[4] if len(last) > 4 else 'NA')} "
                  f"lambda={(last[5] if len(last) > 5 else 'NA')}")


if __name__ == "__main__":
    main()

# python cmdp\runs\eval_policy_offline.py ^
#   --test cmdp\dataset\C_synth\test.jsonl ^
#   --run_dir cmdp\runs\CQL_with_CSKG ^
#   --epoch 20 ^
#   --hard_mask cskg_overlay_pkg\configs\next_mask_unigram.json ^
#   --soft_prior cskg_overlay_pkg\configs\next_soft_prior.json ^
#   --catalog cskg_overlay_pkg\configs\actions_catalog.yaml ^
#   --outdir cmdp\runs\CQL_with_CSKG\eval

# python cmdp\eval_policy_offline.py ^
#   --test cmdp\dataset\C_synth\test.jsonl ^
#   --run_dir cmdp\runs\CQL_no_CSKG ^
#   --epoch 20 ^
#   --hard_mask cskg_overlay_pkg\configs\next_mask_unigram.json ^
#   --soft_prior cskg_overlay_pkg\configs\next_soft_prior.json ^
#   --catalog cskg_overlay_pkg\configs\actions_catalog.yaml ^
#   --outdir cmdp\runs\CQL_no_CSKG\eval ^
#   --mask_for_decision

# cost_benefit_ratio（越高越好）
# violation_rate（越低越好）
# 收敛性：终端会打印最后一行 ce / kl / cost / lambda

# 运行结果 带CSKG
# == Eval ==
# {
#   "n_steps": 171,
#   "policy_violation_rate": 0.0,
#   "dataset_violation_rate": 0.1111111111111111,
#   "policy_violations": 0,
#   "dataset_violations": 19,
#   "policy_violation_top": [],
#   "dataset_violation_top": [
#     [
#       "isolate:net-segment",
#       8
#     ],
#     [
#       "expose:ssh-cowrie",
#       5
#     ],
#     [
#       "redirect:dns-sinkhole",
#       3
#     ],
#     [
#       "drop:honeypdf",
#       2
#     ],
#     [
#       "plant:decoy-cred",
#       1
#     ]
#   ],
#   "policy_violation_by_tid": {},
#   "dataset_violation_by_tid": {
#     "T1110": 8,
#     "T1071": 5,
#     "T1567.002": 1,
#     "T1190": 3,
#     "T1498": 1,
#     "T1046": 1
#   },
#   "benefit_sum": 63.790551117928224,
#   "cost_sum": 100.84999999999974,
#   "cost_benefit_ratio": 0.6325290145555617,
#   "hard_mask_used": true,
#   "soft_prior_used": true,
#   "decision_mask_applied": true
# }
# [convergence] last_epoch ce=0.868060 cql=0.868060 kl=0.000000 cost=0.615850 lambda=0.001214
# 不带CSKG
# == Eval ==
# {
#   "n_steps": 171,
#   "policy_violation_rate": 0.0,
#   "dataset_violation_rate": 0.1111111111111111,
#   "policy_violations": 0,
#   "dataset_violations": 19,
#   "policy_violation_top": [],
#   "dataset_violation_top": [
#     [
#       "isolate:net-segment",
#       8
#     ],
#     [
#       "expose:ssh-cowrie",
#       5
#     ],
#     [
#       "redirect:dns-sinkhole",
#       3
#     ],
#     [
#       "drop:honeypdf",
#       2
#     ],
#     [
#       "plant:decoy-cred",
#       1
#     ]
#   ],
#   "policy_violation_by_tid": {},
#   "dataset_violation_by_tid": {
#     "T1110": 8,
#     "T1071": 5,
#     "T1567.002": 1,
#     "T1190": 3,
#     "T1498": 1,
#     "T1046": 1
#   },
#   "benefit_sum": 63.1692172539703,
#   "cost_sum": 103.34999999999972,
#   "cost_benefit_ratio": 0.6112164223896513,
#   "hard_mask_used": true,
#   "soft_prior_used": true,
#   "decision_mask_applied": false
# }
# [convergence] last_epoch ce=1.077078 cql=1.077078 kl=0.000000 cost=0.701203 lambda=0.144025
# 结论为，成本收益比有CSKG=0.6325 无CSKG为0.6112，有3.5% 的相对提升
# 成本为：CSKG为0.616，无CSKG为0.701，可以认为CSKG明显压低成本并贴近约束
# 拉格朗日乘子为：CSKG为0.0012 无CSKG为0.144 说明模型基本自然满足成本约束，但是无CSKG训练在持续拉回成本
