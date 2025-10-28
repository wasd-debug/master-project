#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json, random, math, hashlib, gc
from pathlib import Path
from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


# ---------------- utils ----------------
def stable_hash(*keys) -> int:
    h = hashlib.md5("|".join(str(k) for k in keys).encode()).digest()
    return int.from_bytes(h[:8], "big")


def split_of_session(session_id, seed=42, val_frac=0.10, test_frac=0.10):
    r = (stable_hash("split", session_id, seed) % 10_000) / 10_000.0
    if r < test_frac: return "test"
    if r < test_frac + val_frac: return "val"
    return "train"


def choose_weighted(rng: random.Random, items, probs):
    # items: list[str], probs: list[float], sum≈1
    x = rng.random()
    s = 0.0
    for it, p in zip(items, probs):
        s += p
        if x <= s: return it
    return items[-1]


# ---------------- CSKG expand ----------------
def load_and_expand_cskg(cskg_path: Path, min_branch=3, drop_self=True, epsilon=0.15):
    """
    读取 CSKG，基于 action_mask/edges 构建有向图，然后做分支扩展：
      - 若某节点 out-degree < min_branch，则补若干非自环边
      - 补边总概率 mass=epsilon，原有边概率质量=1-epsilon（若原边为空则均分到补边）
    返回：nodes(list), adj_map: dict[src] -> list[(dst, prob)]
          allow_map: dict[src] -> list[dst]  （训练时可用为“硬/软掩码”的候选集）
    """
    g = json.loads(Path(cskg_path).read_text(encoding="utf-8"))
    nodes = [str(n).strip().upper() for n in g.get("nodes", [])]
    # 先从 action_mask 取允许集；没有则从 edges 估概率
    action_mask = g.get("action_mask", {})
    edges = g.get("edges", {})

    # 初始允许
    allow_raw = {}
    for k, vs in action_mask.items():
        kk = str(k).strip().upper()
        allow_raw[kk] = [str(x).strip().upper() for x in (vs or [])]

    # 如果 action_mask 不存在，就从 edges 推导
    if not allow_raw:
        for src, es in edges.items():
            srcu = str(src).strip().upper()
            allow_raw[srcu] = [str(e["to"]).strip().upper() for e in es]

    # 规范节点集合
    if not nodes:
        # 从 allow_raw/edges 收集
        acc = set()
        for k, vs in allow_raw.items():
            acc.add(k);
            acc.update(vs)
        nodes = sorted(list(acc))

    # 初始化概率（若 edges 里有 p 就用；否则均分）
    prob_raw = {}
    for src, vs in allow_raw.items():
        vs = [v for v in vs if v in nodes]
        if drop_self:
            vs = [v for v in vs if v != src]
        if not vs:
            prob_raw[src] = []
            continue
        # 有 edges 的 p？
        e_list = edges.get(src, [])
        p_map = {str(e["to"]).strip().upper(): float(e.get("p", 0.0)) for e in e_list}
        ps = [p_map.get(v, 0.0) for v in vs]
        if sum(ps) <= 0:
            ps = [1.0 / len(vs)] * len(vs)
        else:
            s = sum(ps)
            ps = [p / s for p in ps]
        prob_raw[src] = list(zip(vs, ps))

    # 扩展分支
    nodes_set = set(nodes)
    adj = {}
    allow = {}
    for src in nodes:
        cur = prob_raw.get(src, [])
        cur_vs = [v for v, _ in cur]
        # 先去自环
        cur_vs = [v for v in cur_vs if v != src]
        cur = [(v, p) for v, p in cur if v in cur_vs]

        # 需要补边的数量
        need = max(0, min_branch - len(cur_vs))
        if need > 0:
            # 备选：所有非自环 & 不在 cur_vs
            cand = [v for v in nodes if v != src and v not in cur_vs]
            rng = random.Random(stable_hash("expand", src, len(cur_vs)))
            rng.shuffle(cand)
            add = cand[:need]
        else:
            add = []

        # 重新分配概率：原边 (1-eps)，补边 eps（若原边空则全 eps=1.0）
        if cur:
            base_mass = max(0.0, 1.0 - epsilon)
            add_mass = 1.0 - base_mass
            # 归一化原边
            s = sum(p for _, p in cur)
            if s <= 0:  # 极端兜底
                cur = [(v, 1.0 / len(cur)) for v, _ in cur]
            else:
                cur = [(v, p / s * base_mass) for v, p in cur]
        else:
            add_mass = 1.0
            base_mass = 0.0

        if add:
            add_p = [add_mass / len(add)] * len(add)
            cur.extend(list(zip(add, add_p)))

        # 最终归一化
        ss = sum(p for _, p in cur)
        cur = [(v, p / ss) for v, p in cur] if ss > 0 else []

        adj[src] = cur
        allow[src] = [v for v, _ in cur]

    return nodes, adj, allow


# ---------------- synth sessions & samples ----------------
def gen_sessions(nodes, adj, n_sessions=5000, len_min=5, len_max=12, seed=42):
    rng = random.Random(seed)
    sessions = []
    for i in tqdm(range(n_sessions), desc="[synth] sessions"):
        sid = f"SYN_{i:08d}"
        L = rng.randint(len_min, len_max)
        cur = rng.choice(nodes)  # 均匀起点；也可自定义先验
        seq = [cur]
        for _ in range(L - 1):
            nxts = adj.get(cur, [])
            if not nxts:  # 死路：重抽一个起点继续（或直接断掉）
                cur = rng.choice([n for n in nodes if n != cur])
            else:
                vs = [v for v, _ in nxts]
                ps = [p for _, p in nxts]
                cur = choose_weighted(rng, vs, ps)
            seq.append(cur)
        sessions.append((sid, seq))
    return sessions


def change_only_pairs(sessions, min_hist=4, max_hist=12, windows_per_change=2):
    rng = random.Random(9871)
    rows = []
    for sid, seq in tqdm(sessions, desc="[synth] change-only"):
        # 我们采样所有 k（因为生成时已避免自环）
        for k in range(1, len(seq)):
            target = seq[k]
            hist_full = seq[:k]
            hi = min(max_hist, k)
            lo = max(1, min_hist) if k >= min_hist else 1
            take = max(1, int(windows_per_change))
            # 为了可复现，每个位置再派生一个子 rng
            local = random.Random(stable_hash("win", sid, k))
            for w in range(take):
                L = local.randint(lo, hi)
                hist = hist_full[-L:]
                rows.append({
                    "session_id": sid,
                    "start_idx": k - len(hist),
                    "end_idx": k - 1,
                    "history": " ".join(hist),
                    "target": target,
                    "length": len(hist),
                })
    return rows


def write_sessions_parquet(sessions, outfile: Path):
    tb = pa.Table.from_pylist([{
        "session_id": sid,
        "ttp_seq": seq,
        "length": len(seq),
        "source": "synthetic"
    } for sid, seq in sessions])
    pq.write_table(tb, str(outfile), compression="snappy")


def write_samples_with_split(rows, outfile: Path, split_seed=42, val_frac=0.10, test_frac=0.10, compression="snappy"):
    # 追加 split（按 session_id 稳定切分）
    for r in rows:
        r["split"] = split_of_session(r["session_id"], seed=split_seed, val_frac=val_frac, test_frac=test_frac)
    tb = pa.Table.from_pylist(rows)
    pq.write_table(tb, str(outfile), compression=compression)


def quantiles(arr, qs=(0.5, 0.75, 0.9, 0.95, 0.99)):
    if not arr: return {f"p{int(q * 100)}": None for q in qs}
    a = sorted(arr)
    out = {}
    for q in qs:
        i = max(0, min(len(a) - 1, int(math.ceil(q * len(a)) - 1)))
        out[f"p{int(q * 100)}"] = float(a[i])
    return out


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cskg", required=True)
    ap.add_argument("--sessions_out", default="")
    ap.add_argument("--samples_out", required=True)
    ap.add_argument("--num_sessions", type=int, default=6000)
    ap.add_argument("--len_min", type=int, default=5)
    ap.add_argument("--len_max", type=int, default=12)
    ap.add_argument("--min_branch", type=int, default=3)
    ap.add_argument("--drop_self", action="store_true")
    ap.add_argument("--epsilon", type=float, default=0.15)
    ap.add_argument("--min_hist", type=int, default=4)
    ap.add_argument("--max_hist", type=int, default=12)
    ap.add_argument("--windows_per_change", type=int, default=2)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.10)
    ap.add_argument("--test_frac", type=float, default=0.10)
    args = ap.parse_args()

    nodes, adj, allow = load_and_expand_cskg(
        Path(args.cskg), min_branch=args.min_branch, drop_self=args.drop_self, epsilon=args.epsilon
    )

    print(
        f"[cskg] nodes={len(nodes)} | min_branch={args.min_branch} | drop_self={args.drop_self} | epsilon={args.epsilon}")
    deg = {k: len(v) for k, v in allow.items()}
    print(
        f"[cskg] out-degree stats: min={min(deg.values())}, max={max(deg.values())}, mean={sum(deg.values()) / len(deg):.2f}")

    sessions = gen_sessions(nodes, adj, n_sessions=args.num_sessions, len_min=args.len_min, len_max=args.len_max)
    if args.sessions_out:
        write_sessions_parquet(sessions, Path(args.sessions_out))

    rows = change_only_pairs(sessions, min_hist=args.min_hist, max_hist=args.max_hist,
                             windows_per_change=args.windows_per_change)
    write_samples_with_split(rows, Path(args.samples_out), split_seed=args.split_seed, val_frac=args.val_frac,
                             test_frac=args.test_frac)

    # 诊断
    cls = Counter([r["target"] for r in rows])
    lens = [r["length"] for r in rows]
    print(json.dumps({
        "sessions": len(sessions),
        "samples": len(rows),
        "class_top": cls.most_common(10),
        "hist_len_quantiles": quantiles(lens),
        "split": Counter([r["split"] for r in rows]),
        "avg_allow_size_hint": sum(len(v) for v in allow.values()) / max(1, len(allow))
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
