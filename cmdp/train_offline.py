#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, json, yaml, argparse, math
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader


# =============== IO utils ===============
def load_jsonl(p):
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_vocab(items):
    itos = sorted(set(items))
    stoi = {s: i for i, s in enumerate(itos)}
    return stoi, itos


def _load_mask(path):
    if not path: return {}
    with open(path, "r", encoding="utf-8") as f:
        m = json.load(f)
    return {k: list(v) for k, v in m.items()}


def _load_soft_prior(path):
    if not path: return {}
    with open(path, "r", encoding="utf-8") as f:
        sp = json.load(f)
    # 结构标准化为 {tid: {action: float}}
    return {tid: {aid: float(p) for aid, p in d.items()} for tid, d in sp.items()}


def build_prior_vec(tid: str, act_itos, act_stoi, allow_map, soft_prior, eps=1e-6, uniform_fallback=True, device="cpu"):
    """
    基于允许集 + 软先验构造 q(a|s) 向量（长度=|A|），最后做归一化。
    - 若有 allowlist：仅在允许集上分配质量；其余给 eps。
    - 若 allowlist 里某动作无先验：给 eps（或给均匀：uniform_fallback=True 时按均匀）。
    - 若 tid 不在 allow/先验中：可退化为全均匀。
    """
    A = len(act_itos)
    q = torch.full((A,), eps, dtype=torch.float32, device=device)

    allow = allow_map.get(tid, None)
    sp = soft_prior.get(tid, {})

    if allow:
        if uniform_fallback and not sp:
            mass = 1.0 / max(1, len(allow))
            for a in allow:
                if a in act_stoi:
                    q[act_stoi[a]] = mass
        else:
            for a in allow:
                if a in act_stoi:
                    q[act_stoi[a]] = float(sp.get(a, eps))
    else:
        # 无 allow：用先验或全均匀
        if sp:
            for a, v in sp.items():
                if a in act_stoi:
                    q[act_stoi[a]] = float(v)
        else:
            q = torch.full((A,), 1.0 / A, dtype=torch.float32, device=device)

    s = torch.sum(q)
    if s.item() > 0:
        q = q / s
    else:
        q = torch.full((A,), 1.0 / A, dtype=torch.float32, device=device)
    return q


def load_mask_file(path):
    if not path or not os.path.exists(path): return {}
    m = json.load(open(path, "r", encoding="utf-8"))
    return {k: set(v) for k, v in m.items()}


def load_soft_prior_file(path):
    if not path or not os.path.exists(path): return {}
    m = json.load(open(path, "r", encoding="utf-8"))
    out = {}
    for tid, d in m.items():
        out[tid] = {k: float(v) for k, v in d.items()}
    return out


def load_action_costs_from_catalog(catalog_yaml):
    if not catalog_yaml or not os.path.exists(catalog_yaml):
        return {}
    cat = yaml.safe_load(open(catalog_yaml, "r", encoding="utf-8"))
    costs = {}
    for a in cat.get("actions", []):
        aid = a["id"]
        c = a.get("cost", {}) or {}
        costs[aid] = float(c.get("op", 0.0)) + float(c.get("risk", 0.0))
    return costs


# =============== Dataset ===============
class Replay(torch.utils.data.Dataset):
    """
    期望行格式：{"s":{"tid":...,"platform":..,"seg":..,"depth":..}, "a":"action_id", "sp":{...}, "done":bool}
    """

    def __init__(self, rows, tid_stoi, act_stoi, plat_stoi, seg_stoi):
        self.rows = []
        for r in rows:
            s, a, sp = r["s"], r["a"], r["sp"]
            item = {
                "tid": tid_stoi[s["tid"]],
                "plat": plat_stoi.get(s.get("platform", "linux"), 0),
                "seg": seg_stoi.get(s.get("seg", "dmz"), 0),
                "depth": float(s.get("depth", 0)),
                "a": act_stoi[a],
                "tidp": tid_stoi[sp["tid"]],
                "platp": plat_stoi.get(sp.get("platform", "linux"), 0),
                "segp": seg_stoi.get(sp.get("seg", "dmz"), 0),
                "depthp": float(sp.get("depth", 0)),
                "done": float(r.get("done", False))
            }
            item["tid_raw"] = s["tid"]
            item["a_raw"] = a
            self.rows.append(item)

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return (
            torch.tensor([r["tid"]], dtype=torch.long).squeeze(0),
            torch.tensor([r["plat"]], dtype=torch.long).squeeze(0),
            torch.tensor([r["seg"]], dtype=torch.long).squeeze(0),
            torch.tensor([[r["depth"]]], dtype=torch.float32).squeeze(0),
            torch.tensor([r["a"]], dtype=torch.long).squeeze(0),
            r["tid_raw"], r["a_raw"]
        )


def collate(batch):
    T, P, G, D, A, TT, AA = zip(*batch)
    to = lambda xs: torch.stack(xs, dim=0)
    return to(T), to(P), to(G), torch.stack(D), to(A), list(TT), list(AA)


# =============== Networks ===============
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
        return self.mlp(x)  # logits over actions


# =============== Mask helpers ===============
def build_allow_index(hard_map, act_stoi):
    allow_idx = {}
    for tid, aset in hard_map.items():
        allow_idx[tid] = sorted([act_stoi[a] for a in aset if a in act_stoi])
    return allow_idx


def apply_samplewise_hard_mask(logits, tids_raw, allow_idx, target_idx=None):
    if not allow_idx: return logits
    B, A = logits.size()
    mask = torch.zeros_like(logits)
    for i, tid in enumerate(tids_raw):
        allow = allow_idx.get(tid, None)
        if allow is None or len(allow) == 0:
            continue
        # 若标签不在允许集，避免屏蔽该样本（防止NAN）
        if target_idx is not None:
            y = int(target_idx[i].item())
            if y not in allow:
                continue
        mask[i, :] = float("-inf")
        mask[i, allow] = 0.0
    return logits + mask


def build_soft_prior_tensor(tids_raw, act_stoi, soft_prior_map, allow_idx, n_act, device):
    B = len(tids_raw)
    tgt = torch.zeros((B, n_act), dtype=torch.float32, device=device)
    for i, tid in enumerate(tids_raw):
        filled = False
        if tid in soft_prior_map and len(soft_prior_map[tid]) > 0:
            for aid, prob in soft_prior_map[tid].items():
                if aid in act_stoi:
                    tgt[i, act_stoi[aid]] = float(prob)
                    filled = True
        if not filled:
            allow = allow_idx.get(tid, None) if allow_idx else None
            if allow and len(allow) > 0:
                tgt[i, allow] = 1.0 / len(allow)
            else:
                tgt[i, :] = 1.0 / n_act
    return tgt


# =============== Train (CQL + Lagrange) ===============
def train(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- data ----
    train_rows = load_jsonl(cfg["data"]["train"])
    valid_rows = load_jsonl(cfg["data"]["valid"])
    rows_all = train_rows + valid_rows

    tids = [r["s"]["tid"] for r in rows_all]
    plats = [r["s"].get("platform", "linux") for r in rows_all]
    segs = [r["s"].get("seg", "dmz") for r in rows_all]
    acts = [r["a"] for r in rows_all]

    tid_stoi, tid_itos = build_vocab(tids)
    plat_stoi, plat_itos = build_vocab(plats)
    seg_stoi, seg_itos = build_vocab(segs)
    act_stoi, act_itos = build_vocab(acts)
    n_tid, n_plat, n_seg, n_act = len(tid_itos), len(plat_itos), len(seg_itos), len(act_itos)

    ds_tr = Replay(train_rows, tid_stoi, act_stoi, plat_stoi, seg_stoi)
    dl_tr = DataLoader(ds_tr, batch_size=cfg["model"]["batch_size"], shuffle=True, collate_fn=collate)

    # ---- masks/priors ----
    hard_map = load_mask_file(cfg["mask"].get("hard_file", ""))
    allow_idx = build_allow_index(hard_map, act_stoi) if hard_map else {}
    soft_prior_map = load_soft_prior_file(cfg["mask"].get("soft_prior_file", ""))
    soft_alpha = float(cfg["mask"].get("soft_alpha", 0.0))

    # ---- action costs (for constraint) ----
    action_cost = load_action_costs_from_catalog(cfg.get("catalog", ""))
    # 如未提供，默认成本=0，约束形同关闭
    cost_limit = float(cfg.get("lagrange", {}).get("cost_limit", 0.0))
    lr_lambda = float(cfg.get("lagrange", {}).get("lr_lambda", 0.0))
    lam = torch.tensor(float(cfg.get("lagrange", {}).get("lambda_init", 0.0)), device="cpu")

    # ---- model & opt ----
    policy = PolicyNet(n_tid, n_plat, n_seg, n_act, hidden=cfg["model"]["hidden"]).to(device)
    opt = optim.Adam(policy.parameters(), lr=cfg["model"]["lr"])
    ce_loss = nn.CrossEntropyLoss()

    # CQL 系数
    alpha_cql = float(cfg.get("cql", {}).get("alpha", 1.0))

    out_dir = Path(cfg["out_dir"]);
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"tid_itos": tid_itos, "plat_itos": plat_itos, "seg_itos": seg_itos, "act_itos": act_itos},
              open(out_dir / "vocab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    logf = open(out_dir / "train_log.csv", "w", encoding="utf-8")
    logf.write("epoch,loss_ce,loss_cql,loss_kl,cost,lambda\n")

    for ep in range(1, cfg["model"]["epochs"] + 1):
        policy.train()
        ce_meter = cql_meter = kl_meter = cost_meter = 0.0;
        nstep = 0
        for (T, P, G, D, A, T_raw, A_raw) in dl_tr:
            T = T.to(device);
            P = P.to(device);
            G = G.to(device);
            D = D.to(device);
            A = A.to(device)

            logits = policy(T, P, G, D)  # [B,A]
            logits = apply_samplewise_hard_mask(logits, T_raw, allow_idx, target_idx=A)

            # 主损失：BC
            loss = ce_loss(logits, A)
            loss_ce = loss.detach().item()

            # CQL：logsumexp - logits[action]
            lse = torch.logsumexp(logits, dim=1).mean()
            picked = logits[torch.arange(logits.size(0)), A].mean()
            cql_reg = (lse - picked) * alpha_cql
            loss = loss + cql_reg
            loss_cql = cql_reg.detach().item()

            # ===== Safe KL(π || q) =====
            loss_kl = 0.0
            if soft_alpha > 0.0:
                # 1) 用硬掩码后的 logits 计算策略分布 π，确保 π 只在允许集内归一
                logits_kl = apply_samplewise_hard_mask(logits.clone(), T_raw, allow_idx)  # 不传 target_idx
                pi = torch.softmax(logits_kl, dim=1)  # [B, A]，部分位置会是严格 0
                logpi = torch.log(pi + 1e-8)  # 避免 log(0) = -inf

                # 2) 构造先验 q（仅在允许集内分布）并取 logq
                with torch.no_grad():
                    q_list = []
                    for tid in T_raw:  # tid 是字符串（如 "T1110"）
                        q_i = build_prior_vec(
                            tid=tid, act_itos=act_itos, act_stoi=act_stoi,
                            allow_map=hard_map, soft_prior=soft_prior_map,
                            eps=1e-6, uniform_fallback=True, device=device
                        )
                        q_list.append(q_i.unsqueeze(0))
                    q = torch.cat(q_list, dim=0)  # [B, A]
                    logq = torch.log(q + 1e-8)

                # 3) KL(π‖q) = Σ π * (log π − log q)，对 π=0 的位置强制置 0，避免 0 * (-inf)
                terms = pi * (logpi - logq)  # [B, A]
                terms = torch.where(pi > 0, terms, torch.zeros_like(terms))
                kl_pi_q = terms.sum(dim=1).mean()

                loss = loss + soft_alpha * kl_pi_q
                loss_kl = kl_pi_q.detach().item()
            # ===== end KL =====

            # Lagrange 成本约束：E_pi[cost] <= cost_limit
            # 用 masked softmax 作为 π(a|s)
            with torch.no_grad():
                logits_pi = apply_samplewise_hard_mask(policy(T, P, G, D), T_raw, allow_idx)  # fresh forward
                pi = torch.softmax(logits_pi, dim=1)  # [B,A]
                # 把动作成本向量贴到张量
                cost_vec = torch.zeros_like(pi)
                for aid, idx in build_vocab(list(action_cost.keys()))[0].items():
                    pass  # not used
                # 直接逐列赋值
                for j, act_name in enumerate(
                        json.load(open(out_dir / "vocab.json", "r", encoding="utf-8"))["act_itos"]):
                    cost_j = float(action_cost.get(act_name, 0.0))
                    cost_vec[:, j] = cost_j
                batch_cost = (pi * cost_vec).sum(dim=1).mean().item()

            if lr_lambda > 0.0:
                # 拉格朗日惩罚项（只加惩罚，不反向传播 lam）
                penalty = lam.item() * (batch_cost - cost_limit)
                loss = loss + penalty

                # λ 更新（投影到 [0,∞)）
                lam = torch.tensor(max(0.0, lam.item() + lr_lambda * (batch_cost - cost_limit)))

            opt.zero_grad();
            loss.backward();
            opt.step()

            ce_meter += loss_ce
            cql_meter += loss_cql
            kl_meter += loss_kl
            cost_meter += batch_cost
            nstep += 1

        print(f"[{cfg['exp_name']}] ep{ep}/{cfg['model']['epochs']}  "
              f"ce={ce_meter / max(1, nstep):.4f}  cql={cql_meter / max(1, nstep):.4f}  "
              f"kl={kl_meter / max(1, nstep):.4f}  cost={cost_meter / max(1, nstep):.4f}  lambda={lam.item():.4f}")
        logf.write(f"{ep},{ce_meter / max(1, nstep):.6f},{cql_meter / max(1, nstep):.6f},"
                   f"{kl_meter / max(1, nstep):.6f},{cost_meter / max(1, nstep):.6f},{lam.item():.6f}\n");
        logf.flush()

        torch.save({"state_dict": policy.state_dict()}, out_dir / f"policy_ep{ep}.pt")

    logf.close()
    print("Done. Artifacts at:", cfg["out_dir"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.cfg, "r", encoding="utf-8"))
    train(cfg)
# python cmdp\train_offline.py --cfg cmdp\configs\cql_with_cskg.yaml
# python cmdp\train_offline.py --cfg cmdp\configs\cql_no_cskg.yaml
