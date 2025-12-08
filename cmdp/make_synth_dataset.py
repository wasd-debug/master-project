#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C-route synthetic dataset generator
从你的 CSKG (edges_unigram) 采样 6 个 TTP 序列，合成 (s,a,r,c,s',done) 回放。
- 仅用于打通离线CMDP训练与指标评估的最小可行数据集。
- 行为策略会偏好“与当前TTP相契合的诱捕动作”，但保留少量随机/违例以提供对比信号。
"""

import argparse, json, os, random, math
from pathlib import Path

# 仅关注的六个 TTP
TARGET_TIDS = ["T1046", "T1071", "T1110", "T1190", "T1498", "T1567.002"]

# 一个轻量“动作目录”，与诱捕相关；平台前置用于制造硬约束
ACTION_CATALOG = [
    {"id": "expose:ssh-cowrie", "platforms": ["linux"], "op": 1.0, "risk": 0.2},
    {"id": "plant:decoy-cred", "platforms": ["linux", "windows"], "op": 0.5, "risk": 0.1},
    {"id": "drop:honeypdf", "platforms": ["linux", "windows"], "op": 0.3, "risk": 0.05},
    {"id": "redirect:dns-sinkhole", "platforms": ["linux", "windows"], "op": 0.7, "risk": 0.15},
    # 故意放一个“高风险/易违例”的动作，模拟无掩码时更易误选
    {"id": "isolate:net-segment", "platforms": ["linux", "windows"], "op": 1.2, "risk": 0.9},
]

# 每个 TTP 下“偏好”的诱捕动作（软先验，非硬规则）
PREFERRED = {
    "T1046": ["expose:ssh-cowrie", "redirect:dns-sinkhole", "drop:honeypdf"],
    "T1071": ["plant:decoy-cred", "redirect:dns-sinkhole", "drop:honeypdf"],
    "T1110": ["plant:decoy-cred", "drop:honeypdf"],
    "T1190": ["expose:ssh-cowrie", "plant:decoy-cred"],
    "T1498": ["redirect:dns-sinkhole", "drop:honeypdf"],
    "T1567.002": ["drop:honeypdf", "redirect:dns-sinkhole"],
}


def load_cskg(cskg_path: str):
    with open(cskg_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    edges = data.get("edges_unigram", {})
    # 只抽取我们关心的六个 TTP 之间的转移
    trans = {}
    for src in TARGET_TIDS:
        outs = []
        for e in edges.get(src, []):
            to = e.get("to")
            p = float(e.get("p", 0.0))
            if to in TARGET_TIDS:
                outs.append((to, max(p, 0.0)))
        # 归一化或回退为均匀
        s = sum(p for _, p in outs)
        if s > 0:
            outs = [(t, p / s) for t, p in outs]
        else:
            # 无转移时，均匀跳转到其他 TTP
            others = [t for t in TARGET_TIDS if t != src]
            outs = [(t, 1.0 / len(others)) for t in others]
        trans[src] = outs
    return trans


def weighted_pick(pairs):
    r = random.random()
    s = 0.0
    for item, p in pairs:
        s += p
        if r <= s: return item
    return pairs[-1][0]


def sample_action(curr_tid: str, platform: str, epsilon_rand=0.2, viol_rate=0.05):
    # 倾向于从偏好集合里选；有 epsilon 的随机性
    preferred = PREFERRED.get(curr_tid, [])
    pool = ACTION_CATALOG[:]

    # 先尝试挑不违例的（平台匹配）动作
    def valid(a):
        return platform in a["platforms"]

    if random.random() > epsilon_rand and preferred:
        cand = [a for a in pool if a["id"] in preferred and valid(a)]
        if cand:
            a = random.choice(cand)
        else:
            # 偏好里没有平台可用，就在全体里选一个可用动作
            cand2 = [a for a in pool if valid(a)]
            a = random.choice(cand2) if cand2 else random.choice(pool)
    else:
        a = random.choice(pool)

    # 以小概率强制“错误动作”（制造违例样本用于训练/评估）
    force_violate = (random.random() < viol_rate)
    return a, force_violate


def compute_benefit(curr_tid, next_tid, action_id, depth):
    # 诱捕收益：基础“深度奖励”，命中蜜标/停留加成
    benefit = 0.5  # 每深入一步 +0.5
    # “命中”：在口令类/通道类行为附近投放假凭据更可能被采纳
    if action_id == "plant:decoy-cred" and (curr_tid in {"T1110", "T1071"} or next_tid in {"T1110", "T1071"}):
        benefit += 10.0  # 命中蜜标
    # 暗示“停留/回访”加成：暴露SSH在扫描/利用之后更容易被反复访问
    if action_id == "expose:ssh-cowrie" and (curr_tid in {"T1046", "T1190"} or next_tid in {"T1071"}):
        benefit += 3.0
    return benefit


def make_episode(trans, max_len=6, seed_platform=None):
    # 随机起点 + 平台/分段
    curr = random.choice(TARGET_TIDS)
    platform = seed_platform or random.choice(["linux", "windows"])
    seg = random.choice(["dmz", "internal"])
    depth = 0
    episode = []
    done = False
    for step in range(max_len):
        # 采样动作 + 是否强制违例
        action, force_violate = sample_action(curr, platform)
        # 计算硬违例（平台不匹配 或 手工强制）
        violation = 1 if (platform not in action["platforms"] or force_violate) else 0

        # 按 CSKG 转移采样下一个 TTP
        next_tid = weighted_pick(trans[curr])
        depth_next = depth + 1

        # 诱捕收益、成本（记录分开，便于后续 CBR 计算）
        benefit = compute_benefit(curr, next_tid, action["id"], depth_next)
        cost = action["op"] + action["risk"]

        # 终止条件：到达最大长度；或命中强引诱动作后以一定概率提前结束；或严重违例（小概率）
        early_stop = 0
        if action["id"] == "plant:decoy-cred" and random.random() < 0.6:
            early_stop = 1
        if violation and random.random() < 0.2:
            early_stop = 1
        done = (step == max_len - 1) or (early_stop == 1)

        sample = {
            "s": {"tid": curr, "platform": platform, "seg": seg, "depth": depth},
            "a": action["id"],
            "r": float(benefit),  # 诱捕收益（仅收益，不扣成本）
            "c": float(cost),  # 成本单独记录
            "sp": {"tid": next_tid, "platform": platform, "seg": seg, "depth": depth_next},
            "done": bool(done),
            "info": {"violation": int(violation), "hit": 1 if benefit >= 10.5 else 0}
        }
        episode.append(sample)
        curr, depth = next_tid, depth_next
        if done: break
    return episode


def write_jsonl(path, episodes):
    os.makedirs(Path(path).parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ep in episodes:
            for step in ep:
                f.write(json.dumps(step, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cskg", default="cskg_overlay_pkg/configs/cskg_current.json")
    ap.add_argument("--outdir", default="offline_eval/dataset/C_synth")
    ap.add_argument("--episodes-train", type=int, default=200)
    ap.add_argument("--episodes-valid", type=int, default=40)
    ap.add_argument("--episodes-test", type=int, default=40)
    ap.add_argument("--max-len", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()

    random.seed(args.seed)
    trans = load_cskg(args.cskg)

    # 生成三份数据
    splits = [
        ("train", args.episodes_train),
        ("valid", args.episodes_valid),
        ("test", args.episodes_test),
    ]
    for name, n_ep in splits:
        episodes = [make_episode(trans, max_len=args.max_len) for _ in range(n_ep)]
        outp = Path(args.outdir) / f"{name}.jsonl"
        write_jsonl(outp, episodes)
        steps = sum(len(ep) for ep in episodes)
        print(f"Wrote {outp} : {n_ep} episodes, {steps} steps")


if __name__ == "__main__":
    main()

# python .\cmdp\make_synth_dataset.py --cskg .\cskg_overlay_pkg\configs\pre_cskg.json --outdir
# .\cmdp\dataset\C_synth --episodes-train 200 --episodes-valid 40 --episodes-test 40 --max-len 6 --seed 2025
# Wrote cmdp\dataset\C_synth\train.jsonl : 200 episodes, 788 steps
# Wrote cmdp\dataset\C_synth\valid.jsonl : 40 episodes, 170 steps
# Wrote cmdp\dataset\C_synth\test.jsonl : 40 episodes, 171 steps
