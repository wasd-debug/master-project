#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json, random, math, hashlib, gc
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


# ----------------------------- utils -----------------------------
def stable_hash(*keys) -> int:
    h = hashlib.md5("|".join(str(k) for k in keys).encode()).digest()
    return int.from_bytes(h[:8], "big")


def split_of_session(session_id, seed=42, val_frac=0.10, test_frac=0.10):
    r = (stable_hash("split", session_id, seed) % 10_000) / 10_000.0
    if r < test_frac: return "test"
    if r < test_frac + val_frac: return "val"
    return "train"


def softmax01(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max()
    e = np.exp(x)
    s = e.sum()
    return e / s if s > 0 else np.ones_like(x) / len(x)


# ------------------------- load base CSKG ------------------------
def load_base_cskg(cskg_json):
    g = json.loads(Path(cskg_json).read_text(encoding="utf-8"))
    # 允许两种来源：edges(带概率) 或 action_mask(只列出允许集合 => 均匀)
    nodes = g.get("nodes") or list((g.get("action_mask") or {}).keys())
    nodes = [str(n).upper() for n in nodes]
    node2id = {t: i for i, t in enumerate(nodes)}
    C = len(nodes)

    # 初始出边概率矩阵 P0[u, v]
    P0 = np.zeros((C, C), dtype=np.float64)

    if "edges" in g and g["edges"]:
        for u_tok, outs in g["edges"].items():
            u_tok = str(u_tok).upper()
            if u_tok not in node2id: continue
            u = node2id[u_tok]
            for e in outs:
                v_tok = str(e["to"]).upper()
                if v_tok not in node2id: continue
                v = node2id[v_tok]
                P0[u, v] += float(e.get("p", 0.0))
        # 行归一
        for u in range(C):
            s = P0[u].sum()
            if s > 0: P0[u] /= s
    else:
        # 退化：用 action_mask 均匀
        am = g.get("action_mask", {})
        for u_tok, allow in am.items():
            u_tok = str(u_tok).upper()
            if u_tok not in node2id: continue
            u = node2id[u_tok]
            allow_ids = [node2id[a.upper()] for a in allow if a.upper() in node2id]
            if allow_ids:
                P0[u, allow_ids] = 1.0 / len(allow_ids)

    return nodes, node2id, P0


# ----------------------- motif generation ------------------------
def make_motifs_auto(P0, nodes, K=10, Lmin=3, Lmax=5, seed=42):
    """从基图随机游走生成一批 motif 片段"""
    rng = random.Random(seed)
    C = len(nodes)
    motifs = []
    for k in range(K):
        L = rng.randint(Lmin, Lmax)
        u = rng.randrange(C)
        seq = [u]
        for _ in range(L - 1):
            probs = P0[u]
            if probs.sum() <= 0 or np.allclose(probs, 0):  # fall back: 均匀随机
                v = rng.randrange(C)
            else:
                v = int(np.random.choice(np.arange(C), p=probs))
            seq.append(v)
            u = v
        # 去掉全同的退化 motif
        if len(set(seq)) > 1:
            motifs.append(seq)
    return motifs


# ------------------- profile-specific transitions ----------------
def build_profiles(P0, num_profiles=4, dirichlet_conc=0.3, motif_boost=6.0,
                   motifs=None, seed=42, mix_eps=0.05):
    """
    给定基础转移矩阵 P0[u,v]，为每个画像 z 生成 Pz[u,v]
    - 先对每个 u 的出边做 Dirichlet 缩放（制造“不同画像下的偏好差异”）
    - 对出现在某个 motif 的 (u->v) 边乘以 motif_boost（显著放大套路）
    - 最后做 epsilon-mix：P' = (1 - eps)*Pz + eps*Uniform(allowed_u)
    """
    rng = np.random.default_rng(seed)
    C = P0.shape[0]
    profiles = []
    # 预计算：每个 u 的“允许集合”
    allow = [np.where(P0[u] > 0)[0] for u in range(C)]
    # motif 边集（提升权重）
    motif_edges = set()
    if motifs:
        for seq in motifs:
            for a, b in zip(seq[:-1], seq[1:]):
                motif_edges.add((a, b))

    for z in range(num_profiles):
        Pz = np.zeros_like(P0)
        for u in range(C):
            outs = allow[u]
            if len(outs) == 0:
                continue
            base = P0[u, outs]
            # Dirichlet 偏置：base 作为 prior 方向，浓度 conc 越小越“尖锐”
            alpha = np.maximum(base, 1e-6) * dirichlet_conc * len(outs)
            w = rng.dirichlet(alpha)
            # motif 提升
            for j, v in enumerate(outs):
                if (u, v) in motif_edges:
                    w[j] *= motif_boost
            # 归一化
            w = w / w.sum()
            Pz[u, outs] = w

        # epsilon 掺一点均匀，避免极端过拟合
        for u in range(C):
            outs = allow[u]
            if len(outs) == 0: continue
            uni = np.zeros_like(Pz[u])
            uni[outs] = 1.0 / len(outs)
            Pz[u] = (1.0 - mix_eps) * Pz[u] + mix_eps * uni
            # 再归一
            s = Pz[u].sum()
            if s > 0: Pz[u] /= s
        profiles.append(Pz)
    return profiles


# ----------------------- session synthesizer ---------------------
def synth_sessions(nodes, P_profiles, num_sessions=20000, len_min=6, len_max=18,
                   p_use_motif=0.6, motifs=None, seed=42, p_self=0.0):
    """
    - 每个会话采一个画像 z
    - 以概率 p_use_motif 进入/延续一个 motif 片段；否则按 Pz[last] 采样
    - p_self 控制自环概率（默认 0，不允许连续相同）
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed + 1)
    C = len(nodes)
    sessions = []
    for sid in tqdm(range(num_sessions), desc="[synth] sessions", ncols=88):
        z = rng.randrange(len(P_profiles))
        L = rng.randint(len_min, len_max)
        # 随机起点
        u = rng.randrange(C)
        seq = [u]
        motif_ptr = None  # (motif_seq, idx)
        for t in range(1, L):
            if motifs and (motif_ptr is None) and (rng.random() < p_use_motif):
                motif = rng.choice(motifs)
                # 试图从 last 开始匹配 motif 的下一个
                if len(motif) >= 2 and motif[0] == u:
                    motif_ptr = (motif, 1)

            if motif_ptr is not None:
                motif, idx = motif_ptr
                if idx < len(motif):
                    v = motif[idx]
                    motif_ptr = (motif, idx + 1) if (idx + 1) < len(motif) else None
                else:
                    motif_ptr = None
                    probs = P_profiles[z][u]
                    v = int(np_rng.choice(np.arange(C), p=probs))
            else:
                probs = P_profiles[z][u]
                v = int(np_rng.choice(np.arange(C), p=probs))

            if p_self <= 0.0 and v == u:
                # 避免自环：换一个
                outs = np.where(P_profiles[z][u] > 0)[0]
                outs = [x for x in outs if x != u]
                if not outs:
                    seq.append(v)
                else:
                    v = int(np_rng.choice(np.array(outs)))
                    seq.append(v)
            else:
                # 允许少量自环
                if v == u and rng.random() > p_self:
                    outs = np.where(P_profiles[z][u] > 0)[0]
                    outs = [x for x in outs if x != u]
                    if outs:
                        v = int(np_rng.choice(np.array(outs)))
                seq.append(v)
            u = seq[-1]
        sessions.append((sid, z, [nodes[x] for x in seq]))
    return sessions


# --------------------- change-only sampling ----------------------
def build_change_only(samples_sessions, min_hist=4, max_hist=12,
                      windows_per_change=2, split_seed=42, val_frac=0.10, test_frac=0.10):
    """只在 seq[k]!=seq[k-1] 的变化点采样，随机取多窗口"""
    rows = []
    rng = random.Random(7)
    for sid, z, seq in tqdm(samples_sessions, desc="[synth] change-only", ncols=88):
        sp = split_of_session(sid, seed=split_seed, val_frac=val_frac, test_frac=test_frac)
        for k in range(1, len(seq)):
            if seq[k] == seq[k - 1]:
                continue
            target = seq[k]
            hist_full = seq[:k]
            hi = min(max_hist, len(hist_full))
            lo = max(1, min_hist) if len(hist_full) >= min_hist else 1
            if hi < 1: continue
            take = max(1, windows_per_change)
            for w in range(take):
                L = rng.randint(lo, hi)
                hist = hist_full[-L:]
                rows.append({
                    "session_id": str(sid),
                    "start_idx": k - len(hist),
                    "end_idx": k - 1,
                    "history": " ".join(hist),
                    "target": target,
                    "length": len(hist),
                    "split": sp
                })
    return rows


# ------------------------------ main -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cskg", required=True)
    ap.add_argument("--sessions_out", required=True)
    ap.add_argument("--samples_out", required=True)
    # profiles & motifs
    ap.add_argument("--num_profiles", type=int, default=4)
    ap.add_argument("--dirichlet_conc", type=float, default=0.3)
    ap.add_argument("--motif_boost", type=float, default=6.0)
    ap.add_argument("--motif_num", type=int, default=24)
    ap.add_argument("--motif_len_min", type=int, default=3)
    ap.add_argument("--motif_len_max", type=int, default=5)
    ap.add_argument("--motif_use_p", type=float, default=0.6)
    ap.add_argument("--mix_epsilon", type=float, default=0.05)
    ap.add_argument("--p_self", type=float, default=0.0)
    # sessions & samples
    ap.add_argument("--num_sessions", type=int, default=20000)
    ap.add_argument("--len_min", type=int, default=6)
    ap.add_argument("--len_max", type=int, default=18)
    ap.add_argument("--min_hist", type=int, default=4)
    ap.add_argument("--max_hist", type=int, default=12)
    ap.add_argument("--windows_per_change", type=int, default=2)
    # split
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.10)
    ap.add_argument("--test_frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    nodes, node2id, P0 = load_base_cskg(args.cskg)
    # 自动生成 motifs & profiles
    motifs = make_motifs_auto(P0, nodes, K=args.motif_num,
                              Lmin=args.motif_len_min, Lmax=args.motif_len_max,
                              seed=args.seed)
    profiles = build_profiles(P0,
                              num_profiles=args.num_profiles,
                              dirichlet_conc=args.dirichlet_conc,
                              motif_boost=args.motif_boost,
                              motifs=motifs,
                              seed=args.seed,
                              mix_eps=args.mix_epsilon)

    # 合成 sessions
    sessions = synth_sessions(nodes, profiles,
                              num_sessions=args.num_sessions,
                              len_min=args.len_min, len_max=args.len_max,
                              p_use_motif=args.motif_use_p,
                              motifs=motifs, seed=args.seed,
                              p_self=args.p_self)

    # 写 sessions parquet
    sess_rows = [{"session_id": str(sid), "profile": int(z), "ttp_seq": seq}
                 for sid, z, seq in sessions]
    tb_sess = pa.Table.from_pylist(sess_rows)
    pq.write_table(tb_sess, args.sessions_out, compression="snappy")

    # 变化点采样
    samples = build_change_only(sessions,
                                min_hist=args.min_hist, max_hist=args.max_hist,
                                windows_per_change=args.windows_per_change,
                                split_seed=args.split_seed,
                                val_frac=args.val_frac, test_frac=args.test_frac)

    # 写 samples parquet
    tb_samp = pa.Table.from_pylist(samples)
    pq.write_table(tb_samp, args.samples_out, compression="snappy")

    # 诊断
    cnt = Counter([r["target"] for r in samples])
    hist_len = Counter([r["length"] for r in samples])
    print(json.dumps({
        "sessions": len(sessions),
        "samples": len(samples),
        "class_top": cnt.most_common(10),
        "hist_len_quantiles": _q_from_counter(hist_len),
        "split": dict(Counter([r["split"] for r in samples])),
        "notes": {
            "profiles": args.num_profiles,
            "dirichlet_conc": args.dirichlet_conc,
            "motif_boost": args.motif_boost,
            "motif_use_p": args.motif_use_p,
            "mix_epsilon": args.mix_epsilon
        }
    }, ensure_ascii=False, indent=2))


def _q_from_counter(cnt):
    arr = []
    for v, f in cnt.items(): arr.extend([v] * f)
    if not arr: return {}
    arr.sort()

    def quant(p):
        i = min(len(arr) - 1, max(0, int(math.ceil(p * len(arr)) - 1)))
        return float(arr[i])

    return {"p50": quant(0.5), "p75": quant(0.75), "p90": quant(0.9), "p95": quant(0.95), "p99": quant(0.99)}


if __name__ == "__main__":
    main()
