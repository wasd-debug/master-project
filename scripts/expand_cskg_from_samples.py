#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json, ast, re, gc
from pathlib import Path
from collections import Counter, defaultdict

import pyarrow.parquet as pq

TID_RE = re.compile(r"T\d{4}(?:\.\d+)?", re.I)


def clean_tid(tok):
    if tok is None: return ""
    s = str(tok).strip().upper().strip("[](){}',\" \t")
    m = TID_RE.search(s)
    return m.group(0) if m else s


def parse_hist_any(x):
    if x is None: return []
    if isinstance(x, (list, tuple)):
        out = [clean_tid(t) for t in x]
        return [t for t in out if TID_RE.fullmatch(t)]
    s = str(x).strip()
    if " " in s and not (s.startswith("[") and s.endswith("]")):
        out = [clean_tid(t) for t in s.split()]
        return [t for t in out if TID_RE.fullmatch(t)]
    if s.startswith("[") and s.endswith("]"):
        for loader in (json.loads, ast.literal_eval):
            try:
                arr = loader(s)
                out = [clean_tid(t) for t in arr]
                out = [t for t in out if TID_RE.fullmatch(t)]
                if out: return out
            except Exception:
                pass
    found = TID_RE.findall(s)
    return [t.upper() for t in found] if found else []


def read_rows(pf, columns):
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=columns)
        data = {c: t.column(c).to_pylist() for c in columns}
        n = len(next(iter(data.values()))) if data else 0
        yield n, data
        del t, data
        gc.collect()


def extract_transitions(samples_path: Path, split="train", drop_self=True, hist_cols=("history", "hist"),
                        tgt_col="target"):
    pf = pq.ParquetFile(str(samples_path))
    cols = ["split", tgt_col, *hist_cols]
    cols = [c for c in cols if c in pf.schema_arrow.names]
    trans = defaultdict(Counter)
    global_tgt = Counter()
    seen_last = set()
    total = 0;
    used = 0
    for n, data in read_rows(pf, cols):
        for i in range(n):
            sp = (data.get("split") or ["train"] * n)[i]
            if split != "all" and sp != split: continue
            y = clean_tid((data.get(tgt_col) or [None] * n)[i])
            hist = None
            for hc in hist_cols:
                if hc in data:
                    hist = parse_hist_any((data[hc] or [None] * n)[i]);
                    if hist: break
            if not hist or not y:
                continue
            last = hist[-1]
            if drop_self and last == y:
                continue
            trans[last][y] += 1
            global_tgt[y] += 1
            seen_last.add(last)
            used += 1
        total += n
    info = {"rows_total": total, "rows_used": used, "unique_last": len(seen_last), "unique_targets": len(global_tgt)}
    return trans, global_tgt, seen_last, info


def load_base_cskg(path: Path | None):
    if not path:
        return {"nodes": [], "edges": {}, "action_mask": {}, "meta": {}}
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    obj.setdefault("nodes", [])
    obj.setdefault("edges", {})
    obj.setdefault("action_mask", {})
    obj.setdefault("meta", {})
    # normalize case
    nodes = [str(t).upper() for t in obj["nodes"]]
    edges = {str(k).upper(): [{"to": str(e["to"]).upper(), "p": float(e.get("p", 0.0))} for e in v]
             for k, v in (obj.get("edges") or {}).items()}
    am = {str(k).upper(): [str(x).upper() for x in (v or [])] for k, v in (obj.get("action_mask") or {}).items()}
    obj["nodes"] = nodes;
    obj["edges"] = edges;
    obj["action_mask"] = am
    return obj


def build_expanded_cskg(samples_path: Path, base_path: Path | None, out_path: Path,
                        split="train", min_branch=3, drop_self=True, epsilon=0.15,
                        respect_base=True, topk_observed=None):
    trans, global_tgt, seen_last, info = extract_transitions(samples_path, split=split, drop_self=drop_self)
    base = load_base_cskg(base_path)

    # 节点集合：base.nodes ∪ seen_last ∪ 所有出现过的目标
    nodes = set(base["nodes"])
    nodes.update(seen_last)
    for v in trans.values():
        nodes.update(v.keys())
    nodes = [n for n in sorted(nodes)]

    # 先把 base 的“已知非自环”拿出来做保留（可选）
    base_edges = base.get("edges", {})
    base_nonself = {u: [e["to"] for e in es if e.get("to") and str(e["to"]).upper() != u]
                    for u, es in base_edges.items()}

    edges_out = {}
    action_mask = {}

    # 全局热门目标（用于补齐）
    global_rank = [t for t, _ in global_tgt.most_common()]

    for u in nodes:
        # 观测到的非自环边（按计数降序）
        obs_cnt = trans.get(u, Counter())
        obs_items = [(v, c) for v, c in obs_cnt.items() if (not drop_self or v != u)]
        obs_items.sort(key=lambda x: (-x[1], x[0]))
        if topk_observed and topk_observed > 0:
            obs_items = obs_items[:topk_observed]
        obs_targets = [v for v, _ in obs_items]

        # 先放入 base 中的非自环目标（按出现顺序），避免被统计完全覆盖掉
        keep_targets = []
        if respect_base and u in base_nonself:
            for v in base_nonself[u]:
                if (not drop_self or v != u) and v not in keep_targets:
                    keep_targets.append(v)

        # 合并：优先 base，然后补上观测到的（不重复）
        merged = []
        seen = set()
        for v in keep_targets + obs_targets:
            if v not in seen and (not drop_self or v != u):
                seen.add(v);
                merged.append(v)

        # 若还不足 min_branch，则用全局热门目标补齐
        if len(merged) < min_branch:
            for v in global_rank:
                if v == u:
                    continue
                if v not in seen:
                    seen.add(v);
                    merged.append(v)
                    if len(merged) >= min_branch:
                        break

        # 现在分配概率
        out_list = []
        if obs_items:
            # 观测到的占 1-ε，新增边（含仅来自 base 或补齐）均分 ε
            obs_sum = sum(c for _, c in obs_items)
            obs_prob_mass = max(0.0, 1.0 - float(epsilon))
            # 将 merged 拆分为 obs / added
            obs_set = set(obs_targets)
            added = [v for v in merged if v not in obs_set]
            # obs 概率
            for v, c in obs_items:
                p = (c / obs_sum) * obs_prob_mass
                out_list.append({"to": v, "p": float(p)})
            # added 概率
            if added:
                p_add = float(epsilon) / len(added)
                for v in added:
                    out_list.append({"to": v, "p": float(p_add)})
        else:
            # 没有观测：如果 base 有权重，用 base 归一化；否则均分
            base_es = base_edges.get(u, [])
            if respect_base and base_es:
                # 去自环 + 归一化
                es = [e for e in base_es if str(e.get("to", "")).upper() != u]
                if not es:
                    es = [{"to": v, "p": 1.0} for v in merged]
                s = sum(max(1e-12, float(e.get("p", 0.0))) for e in es)
                out_list = [{"to": str(e["to"]).upper(), "p": float(max(1e-12, float(e.get("p", 0.0))) / s)} for e in
                            es]
            else:
                k = len(merged) if merged else 0
                if k == 0:
                    out_list = []
                else:
                    p = 1.0 / k
                    out_list = [{"to": v, "p": float(p)} for v in merged]

        # 归一化防漂移
        s = sum(e["p"] for e in out_list) or 1.0
        out_list = [{"to": e["to"], "p": float(e["p"] / s)} for e in out_list]
        edges_out[u] = out_list
        action_mask[u] = [e["to"] for e in out_list]

    meta = {
        "expanded_from": str(base_path) if base_path else None,
        "samples": str(samples_path),
        "split_used": split,
        "min_branch": int(min_branch),
        "drop_self": bool(drop_self),
        "epsilon_for_added_edges": float(epsilon),
        "respect_base": bool(respect_base),
        "stats_train": info,
        "nodes": len(nodes)
    }
    out = {"nodes": nodes, "edges": edges_out, "action_mask": action_mask, "meta": meta}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_text = json.dumps(out, ensure_ascii=False, indent=2)
    out_path.write_text(out_text, encoding="utf-8")
    print(f"[build] nodes={len(nodes)}  saved => {out_path}")


def quick_check_coverage(samples_path: Path, cskg_json: Path, split="val"):
    pf = pq.ParquetFile(str(samples_path))
    g = json.loads(Path(cskg_json).read_text(encoding="utf-8"))
    mask = {str(k).upper(): [str(x).upper() for x in (v or [])] for k, v in (g.get("action_mask") or {}).items()}

    cols = ["split", "target", "history", "hist"]
    cols = [c for c in cols if c in pf.schema_arrow.names]
    total = 0;
    miss = 0;
    y_in_allow = 0
    allow_hist = Counter()
    for n, data in read_rows(pf, cols):
        for i in range(n):
            sp = (data.get("split") or ["train"] * n)[i]
            if split != "all" and sp != split: continue
            y = clean_tid((data.get("target") or [None] * n)[i])
            hist = None
            for hc in ("history", "hist"):
                if hc in data:
                    hist = parse_hist_any((data[hc] or [None] * n)[i])
                    if hist: break
            if not hist or not y:
                continue
            last = hist[-1]
            total += 1
            allow = mask.get(last, [])
            k = len(allow)
            allow_hist[k] += 1
            if k == 0:
                miss += 1
            else:
                if y in allow: y_in_allow += 1
    out = {
        "total": total,
        "missing_last_keys": miss,
        "missing_pct": (miss / total if total else 0.0),
        "y_in_allow_ratio": (y_in_allow / total if total else 0.0),
        "allow_size_hist": dict(sorted(allow_hist.items()))
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="change-only 样本 parquet")
    ap.add_argument("--split", default="train", help="build/check 用的 split（train/val/test/all）")
    ap.add_argument("--build", action="store_true", help="从样本构建/扩展 CSKG")
    ap.add_argument("--check", action="store_true", help="仅做覆盖/可用性检查")
    ap.add_argument("--base_cskg", default="", help="可选：已有 CSKG json（作为先验骨架）")
    ap.add_argument("--out", default="", help="输出 CSKG json（用于 --build）")
    ap.add_argument("--min_branch", type=int, default=3)
    ap.add_argument("--drop_self", action="store_true")
    ap.add_argument("--epsilon", type=float, default=0.15)
    ap.add_argument("--respect_base", action="store_true")
    ap.add_argument("--topk_observed", type=int, default=0, help=">0 则只保留观测到的前 K 个出边")
    ap.add_argument("--cskg", default="", help="用于 --check 的 CSKG json 路径")
    args = ap.parse_args()

    samples = Path(args.samples)

    if args.build:
        base = Path(args.base_cskg) if args.base_cskg else None
        if not args.out:
            raise SystemExit("--out 必须指定")
        out = Path(args.out)
        build_expanded_cskg(samples, base, out,
                            split=args.split,
                            min_branch=args.min_branch,
                            drop_self=args.drop_self,
                            epsilon=args.epsilon,
                            respect_base=args.respect_base,
                            topk_observed=(args.topk_observed if args.topk_observed > 0 else None))
    if args.check:
        if not args.cskg:
            raise SystemExit("--cskg 必须指定")
        quick_check_coverage(samples, Path(args.cskg), split=args.split)


if __name__ == "__main__":
    main()
