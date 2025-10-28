#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import ast
import gc
import json
import re
from collections import Counter
from pathlib import Path
from typing import List, Any, Optional

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.data import IterableDataset, DataLoader, get_worker_info

# ----------------- utils -----------------
TID_RE = re.compile(r"T\d{4}(?:\.\d+)?", re.I)


def last_ids_from_X(X: torch.Tensor) -> torch.Tensor:
    """
    从已 padding 的序列张量 X[B, L] 中取每行最后一个非 PAD(0) 的 token id。
    注意：X 必须已经在目标 device 上。
    返回：last_ids[B] (long)
    """
    lengths = (X != 0).sum(dim=1)  # [B]
    idx = (lengths - 1).clamp(min=0).unsqueeze(1)  # [B,1]
    return X.gather(1, idx.long()).squeeze(1)  # [B]


def clean_tid(tok: str) -> str:
    if tok is None: return ""
    s = str(tok).strip().upper().strip("[](){}',\" \t")
    m = TID_RE.search(s)
    return m.group(0) if m else s


def _ensure_int_ids(seq: List[Any], prior: Any) -> List[int]:
    """
    将候选列表统一为 int id：
    - 若元素已是 int，直接返回
    - 若元素是 'Txxxx' 字符串，则尝试用 prior.stoi / prior._id / prior.id_of 做映射
    - 失败的元素会被丢弃
    """
    out: List[int] = []
    # 可用的映射函数（尽量多适配）
    stoi = getattr(prior, "stoi", None)
    _id_fn = getattr(prior, "_id", None)
    id_of = getattr(prior, "id_of", None)

    for v in seq:
        if isinstance(v, int):
            out.append(int(v))
        elif isinstance(v, str):
            v_up = v.strip().upper()
            mapped: Optional[int] = None
            if stoi and isinstance(stoi, dict):
                mapped = stoi.get(v_up, None)
            if mapped is None and callable(_id_fn):
                try:
                    mapped = int(_id_fn(v_up))
                except Exception:
                    mapped = None
            if mapped is None and callable(id_of):
                try:
                    mapped = int(id_of(v_up))
                except Exception:
                    mapped = None
            if mapped is not None:
                out.append(mapped)
        # 其他类型忽略
    return out


def resolve_candidates_from_prior(prior, last_id_or_tok, mode="unigram"):
    """根据 `mode` 返回 unigram 或 bigram 边"""
    cand = prior.get(last_id_or_tok, mode=mode)
    if cand:
        return cand
    # 先识别 CSKGPrior
    if hasattr(prior, "allowed_ids") and callable(getattr(prior, "allowed_ids")):
        return list(prior.allowed_ids(last_id_or_tok))  # 已是 int id 列表

    # 次选：有 itos/_allowed 的对象（把 id -> token，再走 _allowed）
    if hasattr(prior, "itos") and hasattr(prior, "_allowed"):
        try:
            cand_tok, _ = prior._allowed(last_id_or_tok)  # 允许 id 或 token
            # map to ids if stoi 存在
            stoi = getattr(prior, "stoi", None)
            if isinstance(stoi, dict):
                out = []
                seen = set()
                for t in cand_tok:
                    j = stoi.get(str(t).upper(), None)
                    if j is not None and j not in seen:
                        seen.add(j);
                        out.append(j)
                return out
            # 若没有 stoi，就直接返回 token（上层需能接受）
            return list(cand_tok)
        except Exception:
            pass

    # 通用兜底：dict-like / 常见方法名 / 可调用
    if hasattr(prior, "get") and callable(getattr(prior, "get")):
        try:
            cand = prior.get(last_id_or_tok, None)
            return list(cand) if cand is not None else None
        except Exception:
            pass

    for meth in ("allowed_ids", "allow_ids", "candidates_of", "neighbors_of", "allowed"):
        if hasattr(prior, meth) and callable(getattr(prior, meth)):
            try:
                cand = getattr(prior, meth)(last_id_or_tok)
                return list(cand) if cand is not None else None
            except Exception:
                pass

    if callable(prior):
        try:
            cand = prior(last_id_or_tok)
            return list(cand) if cand is not None else None
        except Exception:
            pass
    return None


def parse_hist_any(x):
    if x is None: return []
    if isinstance(x, (list, tuple)):
        out = [clean_tid(t) for t in x]
        return [t for t in out if TID_RE.fullmatch(t)]
    s = str(x).strip()
    # 空格分隔
    if " " in s and not (s.startswith("[") and s.endswith("]")):
        out = [clean_tid(t) for t in s.split()]
        return [t for t in out if TID_RE.fullmatch(t)]
    # JSON / literal
    if s.startswith("[") and s.endswith("]"):
        for loader in (json.loads, ast.literal_eval):
            try:
                arr = loader(s)
                out = [clean_tid(t) for t in arr]
                out = [t for t in out if TID_RE.fullmatch(t)]
                if out: return out
            except Exception:
                pass
    # 兜底：抓取 TID
    found = TID_RE.findall(s)
    if found: return [t.upper() for t in found]
    return []


def to_ids(seq, stoi):
    return [stoi.get(s, stoi.get(str(s).upper(), 1)) for s in seq]  # 1=<UNK>


def last_nonpad(x_ids):
    for v in reversed(x_ids):
        if v not in (0, None): return v
    return 0


# ----------------- dataset -----------------
class ChangeOnlyDataset(IterableDataset):
    def __init__(self, parquet_path, stoi, split="test", min_len=1, max_len=64):
        self.parquet_path = parquet_path
        self.stoi = stoi
        self.split = split
        self.min_len = min_len
        self.max_len = max_len

    def __iter__(self):
        pf = pq.ParquetFile(self.parquet_path)
        cols = ["split", "target", "history", "hist"]
        avail = [c for c in cols if c in pf.schema_arrow.names]
        wi = get_worker_info()
        if wi is None:
            worker_id, num_workers = 0, 1
            start, step = 0, 1
        else:
            worker_id, num_workers = wi.id, wi.num_workers
            start, step = worker_id, num_workers

        for rg in range(start, pf.num_row_groups, step):
            t = pf.read_row_group(rg, columns=avail)
            data = {c: t.column(c).to_pylist() for c in avail}
            n = len(next(iter(data.values()))) if data else 0
            for i in range(n):
                sp = (data.get("split") or ["train"] * n)[i]
                if self.split != "all" and sp != self.split:
                    continue
                y_tok = str((data.get("target") or [None] * n)[i]).upper()
                hist_tok = parse_hist_any((data.get("history") or data.get("hist") or [None] * n)[i])
                if not hist_tok:
                    continue
                L = max(self.min_len, min(len(hist_tok), self.max_len))
                hist_tok = hist_tok[-L:]
                x_ids = to_ids(hist_tok, self.stoi)
                y_id = self.stoi.get(y_tok, 1)
                yield torch.tensor(x_ids, dtype=torch.long), torch.tensor(y_id, dtype=torch.long), hist_tok, y_tok
            del t, data
            gc.collect()


def collate_pad(batch):
    xs, ys, hists, ytoks = zip(*batch)
    L = max(x.size(0) for x in xs)
    X = torch.zeros(len(xs), L, dtype=torch.long)  # PAD=0
    for i, x in enumerate(xs):
        X[i, -x.size(0):] = x
    Y = torch.stack(ys)
    return X, Y, hists, ytoks


# ----------------- model -----------------
class GRUNextTTP(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_layers=2, dropout=0.1, num_classes=None):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.gru = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True, dropout=dropout)
        self.ff = nn.Linear(d_model, num_classes)

    def forward(self, x):
        e = self.emb(x)
        _, h = self.gru(e)
        z = h[-1]
        return self.ff(z)


class CSKGBackoffPrior:
    """
    同时支持一阶/二阶：CSKG (unigram + bigram)
    """

    def __init__(self, cskg_json, itos, temperature=1.0, epsilon=1e-3, topk=None, beta=None):
        # 加载 cskg_json
        g = json.loads(Path(cskg_json).read_text(encoding="utf-8"))

        # 初始化 edge 信息
        self.edges1 = {str(k).upper(): [{"to": str(e["to"]).upper(), "p": float(e.get("p", 0.0))} for e in v]
                       for k, v in (g.get("edges_unigram", {}) or {}).items()}
        self.edges2 = {str(k).upper(): [{"to": str(e["to"]).upper(), "p": float(e.get("p", 0.0))} for e in v]
                       for k, v in (g.get("edges_bigram", {}) or {}).items()}

        self.mask1 = {str(k).upper(): [str(x).upper() for x in (v or [])]
                      for k, v in (g.get("action_mask_unigram", {}) or {}).items()}
        self.mask2 = {str(k).upper(): [str(x).upper() for x in (v or [])]
                      for k, v in (g.get("action_mask_bigram", {}) or {}).items()}

        # 初始化 vocab 和其他参数
        self.itos = [str(t) for t in itos]
        self.stoi = {t.upper(): i for i, t in enumerate(self.itos)}
        self.C = len(self.itos)
        self.temperature = max(1e-6, float(temperature))
        self.epsilon = float(epsilon)
        self.beta = float(beta if beta is not None else 0.7)
        self.topk = topk

    def _allowed1(self, last1: str):
        """unigram 边的支持"""
        key = str(last1).upper()
        if key in self.edges1 and self.edges1[key]:
            cand = [e["to"] for e in self.edges1[key]]
            ps = [max(1e-12, e.get("p", 0.0)) for e in self.edges1[key]]
            if self.topk:
                pairs = sorted(zip(cand, ps), key=lambda x: x[1], reverse=True)[:self.topk]
                cand, ps = zip(*pairs)
            return list(cand), self._soften(ps)
        return [], []

    def _allowed2(self, last2: str, last1: str):
        """bigram 边的支持"""
        key = f"{str(last2).upper()}||{str(last1).upper()}"
        if key in self.edges2 and self.edges2[key]:
            cand = [e["to"] for e in self.edges2[key]]
            ps = [max(1e-12, e.get("p", 0.0)) for e in self.edges2[key]]
            if self.topk:
                pairs = sorted(zip(cand, ps), key=lambda x: x[1], reverse=True)[:self.topk]
                cand, ps = zip(*pairs)
            return list(cand), self._soften(ps)
        return [], []

    def _soften(self, probs):
        """温度缩放 + 归一化"""
        ps = np.asarray([max(1e-12, p) for p in probs], dtype=np.float64)
        logits = np.log(ps) / self.temperature
        logits -= logits.max()
        exps = np.exp(logits)
        ps2 = exps / exps.sum()
        return ps2.tolist()

    def allowed_ids_from_hist(self, hist_tokens):
        """给纯 CSKG 评估用：返回按优先级排序的 int id 列表（bigram 优先，回退一阶；若都有则并集，按混合概率排序）"""
        if not hist_tokens:
            return []
        last1 = hist_tokens[-1]
        cand1, p1 = self._allowed1(last1)
        if len(hist_tokens) >= 2:
            last2 = hist_tokens[-2]
            cand2, p2 = self._allowed2(last2, last1)
        else:
            cand2, p2 = [], []

        mix = {}
        # 一阶
        for t, p in zip(cand1, p1):
            mix[t] = mix.get(t, 0.0) + (1.0 - self.beta) * p
        # 二阶
        for t, p in zip(cand2, p2):
            mix[t] = mix.get(t, 0.0) + self.beta * p

        if mix:
            ranked = sorted(mix.items(), key=lambda x: x[1], reverse=True)
            return [self.stoi.get(t, 1) for t, _ in ranked]
        return []

    def batch_prior(self, hists, device, always_include_target_ids=None):
        """返回 (Pc, allowed_bool)"""
        B = len(hists)
        Pc = torch.full((B, self.C), self.epsilon / self.C, dtype=torch.float32, device=device)
        allowed_bool = torch.zeros((B, self.C), dtype=torch.bool, device=device)

        for i, hist in enumerate(hists):
            if not hist:
                continue
            last1 = hist[-1]
            cand1, p1 = self._allowed1(last1)
            if len(hist) >= 2:
                last2 = hist[-2]
                cand2, p2 = self._allowed2(last2, last1)
            else:
                cand2, p2 = [], []

            mix = {}
            for t, p in zip(cand1, p1):
                mix[t] = mix.get(t, 0.0) + (1.0 - self.beta) * p
            for t, p in zip(cand2, p2):
                mix[t] = mix.get(t, 0.0) + self.beta * p

            if mix:
                Z = sum(mix.values())
                for t, p in mix.items():
                    j = self.stoi.get(t, 1)
                    Pc[i, j] = Pc[i, j] + (1.0 - self.epsilon) * (p / Z)
                    allowed_bool[i, j] = True

            if always_include_target_ids is not None:
                j = int(always_include_target_ids[i])
                Pc[i, j] = max(Pc[i, j], self.epsilon)
                allowed_bool[i, j] = True

        Pc = (Pc / Pc.sum(dim=1, keepdim=True).clamp_min(1e-8)).clamp_min(1e-8)
        return Pc, allowed_bool


def apply_hard_mask(logits: torch.Tensor, allowed_bool: torch.Tensor, margin: float = 50.0):
    row_min = logits.detach().min(dim=1, keepdim=True).values
    fill_val = row_min - margin
    return torch.where(allowed_bool, logits, fill_val)


# ----------------- eval core -----------------
@torch.no_grad()
def eval_mode(model, loader, device, amp=True):
    model.eval()
    tot = 0
    corr = {1: 0, 3: 0, 5: 0}
    corr_nt = {1: 0, 3: 0, 5: 0}
    ntot = 0
    use_cuda = (device == "cuda" and torch.cuda.is_available())
    autocast = torch.amp.autocast if (amp and use_cuda) else torch.cpu.amp.autocast
    for X, Y, hists, ytoks in loader:
        X = X.to(device, non_blocking=True);
        Y = Y.to(device, non_blocking=True)
        with autocast(device_type="cuda" if use_cuda else "cpu"):
            logits = model(X)
            probs = torch.softmax(logits, dim=-1)
            vals, idxs = probs.topk(5, dim=-1)
        B = Y.size(0)
        tot += B
        for k in (1, 3, 5):
            corr[k] += (idxs[:, :k] == Y.unsqueeze(1)).any(dim=1).sum().item()
        # 非自循环
        last_ids = X.gather(1, (X != 0).sum(dim=1, keepdim=True) - 1).squeeze(1)
        mask_nt = (last_ids != Y)
        if mask_nt.any():
            nt = int(mask_nt.sum().item());
            ntot += nt
            idxs_nt = idxs[mask_nt];
            Y_nt = Y[mask_nt]
            for k in (1, 3, 5):
                corr_nt[k] += (idxs_nt[:, :k] == Y_nt.unsqueeze(1)).any(dim=1).sum().item()
    out = {f"top{k}": corr[k] / max(1, tot) for k in (1, 3, 5)}
    out.update({f"top{k}_nonloop": corr_nt[k] / max(1, ntot) for k in (1, 3, 5)})
    out["eval_total"] = tot;
    out["eval_nonloop"] = ntot
    return out


# ----------------- pure CSKG (uses hist → bigram) -----------------
@torch.no_grad()
def eval_pure_cskg(loader, device, prior, amp=False, include_target=False, rank_info=True):
    """
    纯 CSKG：优先用 bigram（(last2,last1)->next），缺失回退 unigram。
    要求 prior 实现 allowed_ids_from_hist(hist_tokens)
    """
    total = 0
    corr1 = corr3 = corr5 = 0
    allow_hist = Counter()
    y_in_allow = 0
    miss = 0
    exp_top1_sum = exp_top3_sum = exp_top5_sum = 0.0

    for X, Y, hists, ytoks in loader:
        # 不需要把 X/Y 挪设备，直接用 hists 即可
        y_list = [int(v.item()) for v in Y]  # 仍用于计数
        for hist, yi in zip(hists, y_list):
            total += 1
            cand_ids = []
            if hasattr(prior, "allowed_ids_from_hist"):
                cand_ids = prior.allowed_ids_from_hist(hist) or []
            if not cand_ids:
                miss += 1;
                allow_hist[0] += 1;
                continue

            # 去重保序
            seen = set();
            allow = []
            for j in cand_ids:
                if isinstance(j, int) and j not in seen:
                    seen.add(j);
                    allow.append(j)

            if include_target and (yi not in seen):
                allow.append(int(yi))

            k = len(allow);
            allow_hist[k] += 1
            if k == 0: continue

            if yi in allow: y_in_allow += 1
            if k > 0 and allow[0] == yi: corr1 += 1
            if yi in allow[:min(3, k)]: corr3 += 1
            if yi in allow[:min(5, k)]: corr5 += 1
            if yi in allow:
                exp_top1_sum += 1.0 / k
                exp_top3_sum += min(3, k) / k
                exp_top5_sum += min(5, k) / k

    out = {
        "top1": (corr1 / total) if total else 0.0,
        "top3": (corr3 / total) if total else 0.0,
        "top5": (corr5 / total) if total else 0.0,
        "eval_total": total,
    }
    if rank_info:
        out.update({
            "allow_size_hist": dict(sorted(allow_hist.items())),
            "y_in_allow_ratio": (y_in_allow / total) if total else 0.0,
            "missing_last_keys": miss,
            "expected_top1_random_tie": (exp_top1_sum / total) if total else 0.0,
            "expected_top3_random_tie": (exp_top3_sum / total) if total else 0.0,
            "expected_top5_random_tie": (exp_top5_sum / total) if total else 0.0,
        })
    return out


@torch.no_grad()
def eval_fused(loader, device, model, prior: CSKGBackoffPrior,
               lam=0.2, tau_m=1.0,
               hard_mask_margin=50.0,
               gate_thresh=None,  # 可与自适应并存；有 gate 时对极低置信仍可强制硬屏蔽
               amp=True,
               lam_adapt=True,  # 新增：是否启用自适应 λ
               alpha=1.5):  # 新增：λ 衰减曲线的指数
    model.eval()
    tot = 0
    corr = {1: 0, 3: 0, 5: 0}
    corr_nt = {1: 0, 3: 0, 5: 0}
    ntot = 0
    use_cuda = (device == "cuda" and torch.cuda.is_available())
    autocast = torch.amp.autocast if (amp and use_cuda) else torch.cpu.amp.autocast

    fused_rows = 0
    rows_empty_prior = 0

    for X, Y, hists, ytoks in loader:
        X = X.to(device, non_blocking=True);
        Y = Y.to(device, non_blocking=True)
        with autocast(device_type="cuda" if use_cuda else "cpu"):
            logits_m = model(X) / max(1e-6, tau_m)
            Pm = torch.softmax(logits_m, dim=-1)
            conf, _ = Pm.max(dim=1)  # [B]

            Pc, allowed = prior.batch_prior(hists, device=device, always_include_target_ids=None)
            logPm = torch.log(Pm.clamp_min(1e-12))
            logPc = torch.log(Pc.clamp_min(1e-12))

            # gate：在极低置信时强制启用融合/屏蔽（可选）
            if gate_thresh is not None:
                use_fuse = (conf < gate_thresh).float().view(-1, 1)
            else:
                use_fuse = torch.ones_like(conf).view(-1, 1)

            # 自适应 λ：低置信 → λ_eff 大；高置信 → λ_eff 小
            if lam_adapt:
                lam_eff = lam * (1.0 - conf).clamp(0, 1).pow(alpha)
                lam_eff = lam_eff.view(-1, 1)
            else:
                lam_eff = torch.full_like(use_fuse, lam)

            # 候选为空的行不融合不屏蔽
            no_allow = (allowed.sum(dim=1) == 0).view(-1, 1)
            use_fuse = use_fuse.masked_fill(no_allow, 0.0)

            # 硬屏蔽（仅在 use_fuse 的样本上）
            if hard_mask_margin is not None and hard_mask_margin > 0:
                masked_logits = apply_hard_mask(logits_m, allowed, margin=float(hard_mask_margin))
                logits_base = torch.where(use_fuse.bool(), masked_logits, logits_m)
            else:
                logits_base = logits_m

            # 最终融合：logits_base + λ_eff * logPc
            logits_fused = logits_base + use_fuse * (lam_eff * logPc)

            probs = torch.softmax(logits_fused, dim=-1)
            _, idxs = probs.topk(5, dim=-1)

        fused_rows += int(use_fuse.sum().item())
        B = Y.size(0);
        tot += B
        for k in (1, 3, 5):
            corr[k] += (idxs[:, :k] == Y.unsqueeze(1)).any(dim=1).sum().item()

        last_ids = X.gather(1, (X != 0).sum(dim=1, keepdim=True) - 1).squeeze(1)
        mask_nt = (last_ids != Y)
        if mask_nt.any():
            nt = int(mask_nt.sum().item());
            ntot += nt
            idxs_nt = idxs[mask_nt];
            Y_nt = Y[mask_nt]
            for k in (1, 3, 5):
                corr_nt[k] += (idxs_nt[:, :k] == Y_nt.unsqueeze(1)).any(dim=1).sum().item()

    out = {f"top{k}": corr[k] / max(1, tot) for k in (1, 3, 5)}
    out.update({f"top{k}_nonloop": corr_nt[k] / max(1, ntot) for k in (1, 3, 5)})
    out["eval_total"] = tot;
    out["eval_nonloop"] = ntot
    out["diag"] = {"fused_rows": fused_rows, "rows_empty_prior": rows_empty_prior}
    return out


def load_vocab(vocab_json: str):
    """
    正确加载 vocab：
    - stoi: {TOKEN(str, 大写): index(int)}
    - itos: [index -> TOKEN(str)]
    """
    obj = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
    stoi_raw = obj["stoi"]
    itos_raw = obj["itos"]

    # 保证 key 为字符串、统一大写；value 为 int
    stoi = {str(k).upper(): int(v) for k, v in stoi_raw.items()}
    itos = [str(t) for t in itos_raw]
    return stoi, itos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--vocab_json", required=True)
    ap.add_argument("--cskg_json", required=True)
    ap.add_argument("--batch_size", type=int, default=8192)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--split_val", default="val")
    ap.add_argument("--split_test", default="test")

    # 网格
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--lam_list", default="0.3,0.5,0.7,0.9,1.1")
    ap.add_argument("--tau_list", default="1.0")
    ap.add_argument("--eps_list", default="1e-4,1e-3,1e-2")
    ap.add_argument("--mask_margins", default="0,30,50")  # 0=不硬屏蔽
    ap.add_argument("--gate_list", default="none,0.55,0.60,0.65,0.70")

    # 单次运行（无需 grid）
    ap.add_argument("--lam", type=float, default=0.7)
    ap.add_argument("--tau_m", type=float, default=1.0)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--mask_margin", type=float, default=50.0)
    ap.add_argument("--gate", type=str, default="0.60")
    ap.add_argument("--lam_adapt", action="store_true", help="启用自适应 λ")
    ap.add_argument("--alpha", type=float, default=1.5, help="自适应 λ 的指数")
    ap.add_argument("--backoff_beta", type=float, default=-1)

    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    stoi, itos = load_vocab(args.vocab_json)

    # dataset loaders
    def make_loader(split):
        ds = ChangeOnlyDataset(args.samples, stoi, split=split, min_len=1, max_len=64)
        return DataLoader(ds, batch_size=args.batch_size, collate_fn=collate_pad,
                          num_workers=args.num_workers, pin_memory=(device == "cuda"))

    val_loader = make_loader(args.split_val)
    test_loader = make_loader(args.split_test)

    # model
    C = len(itos)
    model = GRUNextTTP(vocab_size=C, d_model=128, n_layers=2, dropout=0.1, num_classes=C).to(device)
    sd = torch.load(args.model, map_location=device)
    model.load_state_dict(sd)

    # baselines
    base_val = eval_mode(model, val_loader, device, amp=args.amp)
    print("[BASELINE][val]", json.dumps(base_val, indent=2))

    beta = (args.backoff_beta if args.backoff_beta >= 0 else None)
    prior = CSKGBackoffPrior(args.cskg_json, itos=itos, temperature=1.0, epsilon=1e-3, topk=None)
    pure_val = eval_pure_cskg(val_loader, device, prior, amp=args.amp, include_target=False, rank_info=True)
    print("[PURE-CSKG][val]", json.dumps(pure_val, indent=2))

    # grid search
    if args.grid:
        lam_list = [float(x) for x in args.lam_list.split(",") if x]
        tau_list = [float(x) for x in args.tau_list.split(",") if x]
        eps_list = [float(x) for x in args.eps_list.split(",") if x]
        margins = [float(x) for x in args.mask_margins.split(",") if x]
        gates = []
        for g in args.gate_list.split(","):
            g = g.strip().lower()
            gates.append(None if g in ("", "none", "off") else float(g))

        best = {"score": -1, "cfg": None, "val_metrics": None}
        for lam in lam_list:
            for tau_m in tau_list:
                for eps in eps_list:
                    # 更新 prior 平滑
                    prior.temperature = 1.0  # 先固定 CSKG 温度（如需也可加 grid）
                    prior.epsilon = eps
                    for m in margins:
                        for gate in gates:
                            met = eval_fused(val_loader, device, model, prior,
                                             lam=lam, tau_m=tau_m,
                                             hard_mask_margin=(None if m <= 0 else m),
                                             gate_thresh=gate, amp=args.amp)
                            score = met["top1"]
                            if score > best["score"]:
                                best = {"score": score,
                                        "cfg": dict(lam=lam, tau_m=tau_m, eps=eps,
                                                    mask_margin=(None if m <= 0 else m), gate=gate),
                                        "val_metrics": met}
        print("[GRID][best_val]", json.dumps(best, indent=2))

        # 用 best cfg 在 test 上复现
        prior.epsilon = best["cfg"]["eps"]
        test_met = eval_fused(test_loader, device, model, prior,
                              lam=best["cfg"]["lam"], tau_m=best["cfg"]["tau_m"],
                              hard_mask_margin=best["cfg"]["mask_margin"],
                              gate_thresh=best["cfg"]["gate"], amp=args.amp)
        print("[FUSED][test_with_best_cfg]", json.dumps(test_met, indent=2))
        return

    # 单次运行
    gate = None if (args.gate.strip().lower() in ("", "none", "off")) else float(args.gate)
    prior.epsilon = args.eps
    fused_val = eval_fused(val_loader, device, model, prior,
                           lam=args.lam, tau_m=args.tau_m,
                           hard_mask_margin=(None if args.mask_margin <= 0 else args.mask_margin),
                           gate_thresh=gate, amp=args.amp)
    print("[FUSED][val]", json.dumps(fused_val, indent=2))
    fused_test = eval_fused(test_loader, device, model, prior,
                            lam=args.lam, tau_m=args.tau_m,
                            hard_mask_margin=(None if args.mask_margin <= 0 else args.mask_margin),
                            gate_thresh=gate, amp=args.amp)
    print("[FUSED][test]", json.dumps(fused_test, indent=2))


if __name__ == "__main__":
    main()

# (master) PS C:\Users\24298\PycharmProjects\masterProject> python .\attck_predict\fuse_eval_grid.py --samples .\data\uem\next_ttp_synth_change_only_v2.parquet --model .\models\gru_synth_v2\model_best.pt --vocab_json .\models\gru_synth_v2\vocab.json --cskg_json .\data\uem\cskg_ngram.json --batch_size 8192 --num_workers 2 --amp --lam 0.7 --tau_m 1.0 --eps 1e-3 --mask_margin 0 --gate none
# [BASELINE][val] {
#   "top1": 0.6727036916948446,
#   "top3": 0.9997452406318033,
#   "top5": 1.0,
#   "top1_nonloop": 0.6603383319790205,
#   "top3_nonloop": 0.9997291374258206,
#   "top5_nonloop": 1.0,
#   "eval_total": 43178,
#   "eval_nonloop": 40611
# }
# [PURE-CSKG][val] {
#   "top1": 0.5944230858307471,
#   "top3": 1.0,
#   "top5": 1.0,
#   "eval_total": 43178,
#   "allow_size_hist": {
#     "3": 43178
#   },
#   "y_in_allow_ratio": 1.0,
#   "missing_last_keys": 0,
#   "expected_top1_random_tie": 0.3333333333335255,
#   "expected_top3_random_tie": 1.0,
#   "expected_top5_random_tie": 1.0
# }
# [FUSED][val] {
#   "top1": 0.6745101672147853,
#   "top3": 1.0,
#   "top5": 1.0,
#   "top1_nonloop": 0.6626529757947354,
#   "top3_nonloop": 1.0,
#   "top5_nonloop": 1.0,
#   "eval_total": 43178,
#   "eval_nonloop": 40611,
#   "diag": {
#     "fused_rows": 43178,
#     "rows_empty_prior": 0
#   }
# }
# [FUSED][test] {
#   "top1": 0.6764826736063553,
#   "top3": 0.9999543441537689,
#   "top5": 1.0,
#   "top1_nonloop": 0.6645180122108438,
#   "top3_nonloop": 0.9999513512198681,
#   "top5_nonloop": 1.0,
#   "eval_total": 43806,
#   "eval_nonloop": 41111,
#   "diag": {
#     "fused_rows": 43806,
#     "rows_empty_prior": 0
#   }
# }
