#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, json, yaml, argparse, random
from pathlib import Path
from collections import defaultdict, Counter

import torch
import torch.nn as nn


# ====== load utils ======
def load_jsonl(p):
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_vocab(run_dir):
    voc = json.load(open(Path(run_dir) / "vocab.json", "r", encoding="utf-8"))
    return voc["tid_itos"], voc["plat_itos"], voc["seg_itos"], voc["act_itos"]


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


def to_idx(v, itos):
    stoi = {s: i for i, s in enumerate(itos)}
    return stoi[v] if v in stoi else 0


# ====== build count-based MDP from dataset ======
def build_mdp(rows):
    # keys on (tid, action_id)
    trans = defaultdict(lambda: Counter())
    reward = defaultdict(lambda: [])
    cost = defaultdict(lambda: [])
    viol = defaultdict(lambda: [])

    start_tid = Counter()
    ep_start = True
    prev_tid = None

    for r in rows:
        s, a, sp = r["s"], r["a"], r["sp"]
        tid = s["tid"];
        tid2 = sp["tid"]
        trans[(tid, a)][tid2] += 1
        reward[(tid, a)].append(float(r["r"]))
        cost[(tid, a)].append(float(r["c"]))
        viol[(tid, a)].append(int(r["info"].get("violation", 0)))

        if prev_tid is None or s.get("depth", 0) == 0:
            start_tid[tid] += 1
        prev_tid = tid

    # normalize
    P = {}
    for key, cnt in trans.items():
        total = sum(cnt.values())
        P[key] = {k: v / total for k, v in cnt.items()}
    R = {k: sum(v) / max(1, len(v)) for k, v in reward.items()}
    C = {k: sum(v) / max(1, len(v)) for k, v in cost.items()}
    V = {k: sum(v) / max(1, len(v)) for k, v in viol.items()}
    start = {k: v / sum(start_tid.values()) for k, v in start_tid.items()}
    return P, R, C, V, start


def sample_next(P_sa):
    r = random.random()
    s = 0.0
    items = list(P_sa.items())
    for k, p in items:
        s += p
        if r <= s: return k
    return items[-1][0]


# ====== masks ======
def load_mask_file(path):
    if not path or not os.path.exists(path): return {}
    m = json.load(open(path, "r", encoding="utf-8"))
    return {k: set(v) for k, v in m.items()}


# ====== rollout with learned policy on count-MDP ======
def rollout(cfg, run_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # vocab + policy
    tid_itos, plat_itos, seg_itos, act_itos = load_vocab(run_dir)
    n_tid, n_plat, n_seg, n_act = len(tid_itos), len(plat_itos), len(seg_itos), len(act_itos)
    net = PolicyNet(n_tid, n_plat, n_seg, n_act, hidden=cfg["model"]["hidden"]).to(device)

    # load last checkpoint by default
    ckpts = sorted(Path(run_dir).glob("policy_ep*.pt"))
    assert ckpts, f"No checkpoints found in {run_dir}"
    ckpt = torch.load(ckpts[-1], map_location=device)
    net.load_state_dict(ckpt["state_dict"]);
    net.eval()

    # build MDP from train+valid
    rows = load_jsonl(cfg["data"]["train"]) + load_jsonl(cfg["data"]["valid"])
    P, R, C, V, start = build_mdp(rows)
    start_tids = list(start.keys());
    start_probs = list(start.values())

    hard_map = load_mask_file(cfg["mask"].get("hard_file", ""))
    act_stoi = {s: i for i, s in enumerate(act_itos)}

    def pick_action(tid, platform="linux", seg="dmz", depth=0):
        T = torch.tensor([tid_itos.index(tid)], dtype=torch.long, device=device)
        Pidx = torch.tensor([plat_itos.index(platform)], dtype=torch.long, device=device)
        Gidx = torch.tensor([seg_itos.index(seg)], dtype=torch.long, device=device)
        D = torch.tensor([[float(depth)]], dtype=torch.float32, device=device)
        logits = net(T, Pidx, Gidx, D).detach().cpu().view(-1)

        # hard mask: set disallowed logits=-inf
        allow = hard_map.get(tid, None)
        if allow:
            allow_idx = {act_stoi[a] for a in allow if a in act_stoi}
            mask = torch.full_like(logits, float("-inf"))
            if allow_idx:
                mask[list(allow_idx)] = 0.0
                logits = logits + mask
        probs = torch.softmax(logits, dim=0).numpy()
        a_idx = int(probs.argmax())  # greedy
        return act_itos[a_idx]

    # rollout
    random.seed(2025)
    metrics = []
    for seed in cfg["eval"]["seeds"]:
        random.seed(seed)
        for ep in range(cfg["eval"]["episodes"]):
            # sample start tid
            r = random.random();
            s = 0.0
            tid0 = start_tids[-1]
            for k, p in zip(start_tids, start_probs):
                s += p
                if r <= s:
                    tid0 = k;
                    break
            tid = tid0;
            depth = 0;
            platform = "linux";
            seg = "dmz"
            sum_r = 0.0;
            sum_c = 0.0;
            viol_steps = 0;
            steps = 0
            for t in range(cfg["eval"]["max_len"]):
                a = pick_action(tid, platform, seg, depth)
                # reward/cost/viol：使用计数MDP的期望
                rr = R.get((tid, a), 0.0)
                cc = C.get((tid, a), 0.0)
                vv = V.get((tid, a), 0.0)
                sum_r += rr;
                sum_c += cc;
                viol_steps += (1 if vv >= 0.5 else 0);
                steps += 1
                # 转移
                Ps = P.get((tid, a), None)
                if not Ps: break
                next_tid = sample_next(Ps)
                tid = next_tid;
                depth += 1
            cbr = sum_r / (sum_c + 1e-9)
            vr = viol_steps / max(1, steps)
            metrics.append({"CBR": cbr, "VR_step": vr})
    # aggregate
    import statistics as st
    CBR_mean = st.mean([m["CBR"] for m in metrics])
    VR_mean = st.mean([m["VR_step"] for m in metrics])
    out = {"CBR_mean": CBR_mean, "VR_step_mean": VR_mean, "n_episodes": len(metrics)}
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(run_dir) / "fqe_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[{Path(run_dir).name}] CBR={CBR_mean:.4f}  VR_step={VR_mean:.4f}  (episodes={len(metrics)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--run_dir", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.cfg, "r", encoding="utf-8"))
    rollout(cfg, args.run_dir)
