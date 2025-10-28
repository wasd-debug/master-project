#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, os, gc, re, ast, hashlib, random
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq

import torch
from torch import nn
from torch.utils.data import IterableDataset, DataLoader
from torch.utils.data import get_worker_info

# =======================
# Utils
# =======================

TID_RE = re.compile(r"T\d{4}(?:\.\d+)?", re.I)


def clean_tid(tok: str) -> str:
    if tok is None:
        return ""
    s = str(tok).strip().upper()
    if TID_RE.fullmatch(s):
        return s
    s = s.strip("[](){}',\" \t")
    m = TID_RE.search(s)
    return m.group(0) if m else s


def parse_hist_any(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        out = [clean_tid(t) for t in x]
        return [t for t in out if TID_RE.fullmatch(t)]
    s = str(x).strip()
    # JSON / literal list
    if s.startswith("[") and s.endswith("]"):
        try:
            arr = json.loads(s)
            out = [clean_tid(t) for t in arr]
            out = [t for t in out if TID_RE.fullmatch(t)]
            if out:
                return out
        except Exception:
            pass
        try:
            arr = ast.literal_eval(s)
            out = [clean_tid(t) for t in arr]
            out = [t for t in out if TID_RE.fullmatch(t)]
            if out:
                return out
        except Exception:
            pass
    # 抓取所有 TID
    found = TID_RE.findall(s)
    if found:
        return [t.upper() for t in found]
    # 兜底：分词
    out = [clean_tid(t) for t in re.split(r"[\s,]+", s)]
    return [t for t in out if TID_RE.fullmatch(t)]


def stable_hash(*keys) -> int:
    h = hashlib.md5("|".join(str(k) for k in keys).encode()).digest()
    return int.from_bytes(h[:8], "big")


def to_ids(seq, stoi): return [stoi.get(s, 1) for s in seq]  # 1=<UNK>


def last_nonpad(x_ids):
    for v in reversed(x_ids):
        if v not in (0, None): return v
    return 0


def build_vocab_from_parquet(parquet_path, cols=("target",), extra_tokens=()):
    pf = pq.ParquetFile(parquet_path)
    cnt = Counter()
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=list(cols))
        for c in cols:
            for x in t.column(c).to_pylist():
                if x is None: continue
                cnt[str(x)] += 1
        del t
    itos = ["<PAD>", "<UNK>"] + list(dict.fromkeys(list(extra_tokens) + list(cnt.keys())))
    stoi = {t: i for i, t in enumerate(itos)}
    return stoi, itos, cnt


# =======================
# Dataset (synth change-only)
# =======================

class SynthNextTTPDataset(IterableDataset):
    """
    适配 change-only 样本（列：session_id,start_idx,end_idx,history,target,length,split）
    """

    def __init__(self, parquet_path, stoi, split="train",
                 min_len=4, max_len=12, hist_drop=0.0):
        self.parquet_path = parquet_path
        self.stoi = stoi
        self.split = split
        self.min_len = min_len
        self.max_len = max_len
        self.hist_drop = hist_drop

    def __iter__(self):
        pf = pq.ParquetFile(self.parquet_path)
        nrg = pf.num_row_groups
        wi = get_worker_info()
        if wi is None:
            worker_id, num_workers = 0, 1
            start, step = 0, 1
        else:
            worker_id, num_workers = wi.id, wi.num_workers
            start, step = worker_id, num_workers

        cols = ["split", "target", "history"]
        cols = [c for c in cols if c in pf.schema_arrow.names]
        need = set(cols) | {"split", "target", "history"}
        cols = sorted(list(need))

        for rg in range(start, nrg, step):
            t = pf.read_row_group(rg, columns=cols)
            data = {c: t.column(c).to_pylist() for c in cols}
            n = len(data["target"])
            for i in range(n):
                sp = data.get("split", ["train"] * n)[i]
                if sp != self.split:
                    continue
                y_tok = str(data["target"][i])
                hist_tok = parse_hist_any(data.get("history", [""] * n)[i])
                if not hist_tok:
                    continue
                # change-only: 末项!=target 已在上游保证；这里再截窗
                L = random.randint(self.min_len, self.max_len)
                hist_tok = hist_tok[-L:]
                if self.hist_drop > 0:
                    kept = [tok for tok in hist_tok if random.random() > self.hist_drop]
                    hist_tok = kept if kept else hist_tok[-1:]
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


# =======================
# Model
# =======================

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


# =======================
# CSKG helpers
# =======================

class CSKG:
    """
    既支持 action_mask（允许集），也尽量读取 edges 概率（若存在）。
    """

    def __init__(self, cskg_json):
        g = json.loads(Path(cskg_json).read_text(encoding="utf-8"))
        self.nodes = [str(x).strip().upper() for x in g.get("nodes", [])]
        self.action_mask = {}
        raw_am = g.get("action_mask", {})
        for k, v in (raw_am or {}).items():
            kk = str(k).strip().upper()
            self.action_mask[kk] = [str(x).strip().upper() for x in (v or [])]
        # edges: {src: [{"to":X,"p":..,"cnt":..}, ...]}
        self.edges = {}
        raw_edges = g.get("edges", {})
        for s, arr in (raw_edges or {}).items():
            ss = str(s).strip().upper()
            lst = []
            for e in (arr or []):
                to = str(e.get("to", "")).strip().upper()
                p = float(e.get("p", 0.0))
                cnt = int(e.get("cnt", 0))
                lst.append((to, p, cnt))
            # 按概率降序
            lst.sort(key=lambda x: x[1], reverse=True)
            self.edges[ss] = lst

    def allow(self, last_tok):
        key = str(last_tok).strip().upper()
        allow = self.action_mask.get(key, None)
        if allow is None:
            return None
        return list(dict.fromkeys(allow))  # 去重保持顺序

    def ordered_next(self, last_tok):
        """
        返回一个有序列表（用于 CSKG-only 排序）。
        优先用 edges 概率；若无 edges，就用 action_mask 的顺序。
        """
        key = str(last_tok).strip().upper()
        if key in self.edges and self.edges[key]:
            return [to for (to, _p, _c) in self.edges[key]]
        allow = self.allow(key)
        if allow is None:
            return None
        return allow  # 无明确概率，维持给定顺序

    def all_candidates(self):
        s = set(self.nodes)
        for v in self.action_mask.values():
            for x in v: s.add(x)
        for arr in self.edges.values():
            for (to, _p, _c) in arr: s.add(to)
        return sorted(list(s))


class BoolMaskHelper:
    """
    True=允许；False=屏蔽。用于模型+CSKG 组合。
    """

    def __init__(self, cskg: CSKG, stoi, itos, topk=20, always_include_target=True):
        self.cskg = cskg
        self.stoi = {k.upper(): v for k, v in stoi.items()}
        self.itos = itos
        self.C = len(itos)
        self.topk = topk
        self.always_include_target = always_include_target

    def _id(self, tok):
        return self.stoi.get(str(tok).strip().upper(), 1)  # 1=<UNK>

    def bool_row(self, last_tok, target_id=None):
        allow = self.cskg.allow(last_tok)
        row = torch.zeros(self.C, dtype=torch.bool)
        if allow is None:
            row[:] = True  # 无规则：全放行
        else:
            for t in allow[:self.topk]:
                row[self._id(t)] = True
        if self.always_include_target and target_id is not None:
            row[int(target_id)] = True
        return row

    def batch_bool(self, batch_hists, device, target_ids=None):
        rows = []
        for i, hist in enumerate(batch_hists):
            last = hist[-1] if len(hist) else ""
            tid = int(target_ids[i]) if target_ids is not None else None
            rows.append(self.bool_row(last, tid))
        return torch.stack(rows, dim=0).to(device)


def apply_bool_mask_stable(logits: torch.Tensor, allowed_bool: torch.Tensor, margin: float = 50.0):
    row_min = logits.detach().min(dim=1, keepdim=True).values
    fill_val = row_min - margin
    return torch.where(allowed_bool, logits, fill_val)


# =======================
# Evals
# =======================

@torch.no_grad()
def eval_model(model, loader, device="cuda", topk=(1, 3, 5)):
    model.eval()
    tot = 0
    corr = {k: 0 for k in topk}
    corr_nt = {k: 0 for k in topk}
    ntot = 0
    use_cuda = (device == "cuda" and torch.cuda.is_available())
    autocast = torch.cuda.amp.autocast if use_cuda else torch.cpu.amp.autocast
    for (X, Y, hists, ytoks) in loader:
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        with autocast():
            logits = model(X)
            probs = torch.softmax(logits, dim=-1)
            vals, idxs = probs.topk(max(topk), dim=-1)
        tot += Y.size(0)
        for k in topk:
            corr[k] += (idxs[:, :k] == Y.unsqueeze(1)).any(dim=1).sum().item()
        # 非自循环（合成集天然非自循环，这里仍保留逻辑）
        last_ids = X.gather(1, (X != 0).sum(dim=1, keepdim=True) - 1).squeeze(1)
        mask_nt = (last_ids != Y)
        if mask_nt.any():
            ntot += int(mask_nt.sum().item())
            idxs_nt = idxs[mask_nt];
            Y_nt = Y[mask_nt]
            for k in topk:
                corr_nt[k] += (idxs_nt[:, :k] == Y_nt.unsqueeze(1)).any(dim=1).sum().item()
    out = {f"top{k}": corr[k] / max(1, tot) for k in topk}
    out.update({f"top{k}_nonloop": corr_nt[k] / max(1, ntot) for k in topk})
    out["eval_total"] = tot;
    out["eval_nonloop"] = ntot
    return out


@torch.no_grad()
def eval_model_with_mask(model, loader, mask_helper: BoolMaskHelper, device="cuda", topk=(1, 3, 5)):
    model.eval()
    tot = 0
    corr = {k: 0 for k in topk}
    corr_nt = {k: 0 for k in topk}
    ntot = 0

    masked_rows = 0
    allow_size_sum = 0
    allow_hist = Counter()
    pre_illegal_top1 = 0
    pre_illegal_fixed = 0
    top1_changed = 0

    use_cuda = (device == "cuda" and torch.cuda.is_available())
    autocast = torch.cuda.amp.autocast if use_cuda else torch.cpu.amp.autocast

    for (X, Y, hists, ytoks) in loader:
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        with autocast():
            logits_raw = model(X)
            probs_pre = torch.softmax(logits_raw, dim=-1)
            _, idxs_pre = probs_pre.topk(max(topk), dim=-1)
            top1_pre = idxs_pre[:, 0]

            allowed_bool = mask_helper.batch_bool(hists, device, target_ids=Y)
            allow_sizes = allowed_bool.sum(dim=1)
            allow_size_sum += int(allow_sizes.sum().item())
            for s in allow_sizes.tolist(): allow_hist[int(s)] += 1
            masked_rows += int((allow_sizes < logits_raw.size(1)).sum().item())

            logits = apply_bool_mask_stable(logits_raw, allowed_bool)
            probs = torch.softmax(logits, dim=-1)
            vals, idxs = probs.topk(max(topk), dim=-1)
            top1_post = idxs[:, 0]

        tot += Y.size(0)
        for k in topk:
            corr[k] += (idxs[:, :k] == Y.unsqueeze(1)).any(dim=1).sum().item()

        # 非自循环
        last_ids = X.gather(1, (X != 0).sum(dim=1, keepdim=True) - 1).squeeze(1)
        mask_nt = (last_ids != Y)
        if mask_nt.any():
            nt = int(mask_nt.sum().item());
            ntot += nt
            idxs_nt = idxs[mask_nt];
            Y_nt = Y[mask_nt]
            for k in topk:
                corr_nt[k] += (idxs_nt[:, :k] == Y_nt.unsqueeze(1)).any(dim=1).sum().item()

        changed = (top1_post != top1_pre)
        top1_changed += int(changed.sum().item())
        pre_illegal = (~allowed_bool.gather(1, top1_pre.view(-1, 1))).squeeze(1)
        pre_illegal_top1 += int(pre_illegal.sum().item())
        fixed = changed & pre_illegal & (top1_post == Y)
        pre_illegal_fixed += int(fixed.sum().item())

    out = {f"top{k}": corr[k] / max(1, tot) for k in topk}
    out.update({f"top{k}_nonloop": corr_nt[k] / max(1, ntot) for k in topk})
    out["eval_total"] = tot;
    out["eval_nonloop"] = ntot
    out["mask_stats"] = {
        "masked_rows": masked_rows,
        "masked_pct": masked_rows / max(1, tot),
        "avg_allow_size": (allow_size_sum / max(1, tot)),
        "allow_size_hist": dict(sorted(allow_hist.items())),
        "pre_illegal_top1": pre_illegal_top1,
        "pre_illegal_fixed": pre_illegal_fixed,
        "top1_changed": top1_changed,
    }
    return out


@torch.no_grad()
def eval_cskg_only(loader, cskg: CSKG, topk=(1, 3, 5)):
    """
    纯 CSKG：使用 cskg.edges 概率排序；没有概率时按 action_mask 顺序。
    统计：
      - topk（用该“有序列表”做排名）
      - expected_topk_random_tie（若无概率、认为允许集等概率 ⇒ 期望准确率）
      - allow_size 分布、y_in_allow 比例
    """
    tot = 0
    corr_rank = {k: 0 for k in topk}
    # 期望准确率（随机打破并列）：E[ min(k/|A|,1) * 1{y∈A} ]
    exp_acc = {k: 0.0 for k in topk}
    allow_hist = Counter()
    y_in_allow = 0
    missing_key = 0

    for (X, Y, hists, ytoks) in loader:
        B = len(ytoks)
        for i in range(B):
            last = hists[i][-1] if len(hists[i]) else ""
            ytok = str(ytoks[i])
            ordered = cskg.ordered_next(last)
            if ordered is None:
                # 无规则：认为全类均可（这里保守不给分，也可按全类等概率计算期望）
                missing_key += 1
                tot += 1
                continue
            A = ordered
            m = len(A)
            allow_hist[m] += 1
            isin = (ytok in A)
            if isin: y_in_allow += 1
            # 排名命中
            for k in topk:
                if isin and ytok in set(A[:k]):
                    corr_rank[k] += 1
                # 期望准确率（等概率抽取 top1/topk）
                exp_acc[k] += (min(k / m, 1.0) if m > 0 else 0.0) * (1.0 if isin else 0.0)
            tot += 1

    out = {
        f"top{k}": corr_rank[k] / max(1, tot) for k in topk
    }
    out.update({
        f"expected_top{k}_random_tie": float(exp_acc[k] / max(1, tot)) for k in topk
    })
    out["eval_total"] = tot
    out["allow_size_hist"] = dict(sorted(allow_hist.items()))
    out["y_in_allow_ratio"] = y_in_allow / max(1, tot)
    out["missing_last_keys"] = missing_key
    return out


# =======================
# Train
# =======================

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0, ignore_index=0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.ce = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index, reduction="none")

    def forward(self, logits, targets):
        ce = self.ce(logits, targets)
        with torch.no_grad():
            p = torch.softmax(logits, dim=-1).gather(1, targets.view(-1, 1)).squeeze(1).clamp(1e-6, 1 - 1e-6)
        return ((1 - p) ** self.gamma * ce).mean()


def train_model(samples, cskg: CSKG, outdir, epochs=6, batch_size=8192,
                min_len=4, max_len=12, hist_drop=0.1,
                alpha=0.2, focal_gamma=0.0, amp=True,
                num_workers_train=2, num_workers_eval=1, pin_memory=True,
                seed=42, mask_topk=20, mask_mode="none"):
    """
    mask_mode: "none"（纯模型），"hard"（布尔掩码）
    """
    random.seed(seed);
    np.random.seed(seed);
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.enabled = True
        print("device: CUDA ✅ |", torch.cuda.get_device_name(0))
    else:
        print("device: CPU")

    # 词表：目标类 + CSKG 节点/允许集
    extra = cskg.all_candidates()
    stoi, itos, train_cnt = build_vocab_from_parquet(samples, cols=("target",), extra_tokens=extra)
    os.makedirs(outdir, exist_ok=True)
    json.dump({"stoi": stoi, "itos": itos}, open(Path(outdir) / "vocab.json", "w"), ensure_ascii=False, indent=2)

    # 数据集
    train_ds = SynthNextTTPDataset(samples, stoi, split="train",
                                   min_len=min_len, max_len=max_len, hist_drop=hist_drop)
    val_ds = SynthNextTTPDataset(samples, stoi, split="val",
                                 min_len=max_len, max_len=max_len, hist_drop=0.0)
    test_ds = SynthNextTTPDataset(samples, stoi, split="test",
                                  min_len=max_len, max_len=max_len, hist_drop=0.0)

    train_loader = DataLoader(train_ds, batch_size=batch_size, collate_fn=collate_pad,
                              num_workers=num_workers_train, pin_memory=pin_memory, persistent_workers=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, collate_fn=collate_pad,
                            num_workers=num_workers_eval, pin_memory=pin_memory,
                            persistent_workers=(num_workers_eval > 0))
    test_loader = DataLoader(test_ds, batch_size=batch_size, collate_fn=collate_pad,
                             num_workers=num_workers_eval, pin_memory=pin_memory,
                             persistent_workers=(num_workers_eval > 0))

    # 模型
    model = GRUNextTTP(vocab_size=len(itos), d_model=128, n_layers=2, dropout=0.1, num_classes=len(itos)).to(device)

    # 类权重（按训练集频率）
    pf = pq.ParquetFile(samples)
    cnt = Counter();
    N = 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["target", "split"])
        y = t.column("target").to_pylist()
        sp = t.column("split").to_pylist()
        for yy, ss in zip(y, sp):
            if ss != "train": continue
            cnt[stoi.get(str(yy), 1)] += 1;
            N += 1
    K = len(stoi)
    w = np.ones(K, dtype=np.float32)
    for k, c in cnt.items(): w[k] = (N / (max(1, len(cnt)) * c)) ** alpha
    w[0] = 0.0
    class_weights = torch.tensor(w, dtype=torch.float32).to(device)

    loss_fn = FocalLoss(weight=class_weights, gamma=focal_gamma,
                        ignore_index=0) if focal_gamma > 0 else nn.CrossEntropyLoss(weight=class_weights,
                                                                                    ignore_index=0)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler('cuda', enabled=(amp and device == 'cuda'))
    if mask_mode == "hard":
        mask_helper = BoolMaskHelper(cskg, stoi, itos, topk=mask_topk, always_include_target=True)
    else:
        mask_helper = None

    # 训练
    for ep in range(1, epochs + 1):
        model.train();
        step = 0;
        opt.zero_grad(set_to_none=True)
        for (X, Y, hists, ytoks) in train_loader:
            X = X.to(device, non_blocking=True);
            Y = Y.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=(amp and device == 'cuda')):
                logits = model(X)
                if mask_helper is not None:
                    allowed = mask_helper.batch_bool(hists, device, target_ids=Y)
                    logits = apply_bool_mask_stable(logits, allowed)
                loss = loss_fn(logits, Y)
            scaler.scale(loss).backward()
            scaler.step(opt);
            scaler.update();
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0: print(f"[ep{ep}] step={step} loss={loss.item():.4f}")

        # 验证
        if mask_helper is None:
            val_metrics = eval_model(model, val_loader, device=device)
        else:
            val_metrics = eval_model_with_mask(model, val_loader, mask_helper, device=device)
        print(f"[ep{ep}] val:", val_metrics)
        torch.cuda.empty_cache() if device == "cuda" else None

    # 测试
    if mask_helper is None:
        test_metrics = eval_model(model, test_loader, device=device)
    else:
        test_metrics = eval_model_with_mask(model, test_loader, mask_helper, device=device)
    json.dump(test_metrics, open(Path(outdir) / "test_metrics.json", "w"), indent=2)
    print("[DONE] test:", test_metrics)
    return model, (stoi, itos), (train_loader, val_loader, test_loader)


# =======================
# CLI
# =======================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="合成 change-only 样本（next_ttp_synth_change_only.parquet）")
    ap.add_argument("--cskg_json", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=8192)
    ap.add_argument("--min_len", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=12)
    ap.add_argument("--hist_drop", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--focal_gamma", type=float, default=0.0)
    ap.add_argument("--num_workers_train", type=int, default=2)
    ap.add_argument("--num_workers_eval", type=int, default=1)
    ap.add_argument("--pin_memory", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--mask_topk", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 载入 CSKG
    cskg = CSKG(args.cskg_json)

    # 1) 纯 CSKG（不训练模型）
    # 为了公允，使用 TEST split 做评估
    stoi_tmp, itos_tmp, _ = build_vocab_from_parquet(args.samples, cols=("target",), extra_tokens=cskg.all_candidates())
    test_ds = SynthNextTTPDataset(args.samples, stoi_tmp, split="test",
                                  min_len=args.max_len, max_len=args.max_len, hist_drop=0.0)
    test_loader = DataLoader(test_ds, batch_size=8192, collate_fn=collate_pad,
                             num_workers=args.num_workers_eval, pin_memory=args.pin_memory,
                             persistent_workers=(args.num_workers_eval > 0))
    cskg_only = eval_cskg_only(test_loader, cskg, topk=(1, 3, 5))
    json.dump(cskg_only, open(Path(args.outdir) / "cskg_only_metrics.json", "w"), indent=2)
    print("[CSKG-only] test:", cskg_only)

    # 2) 纯模型
    model1, vocab, loaders = train_model(
        samples=args.samples, cskg=cskg, outdir=str(Path(args.outdir) / "pure_model"),
        epochs=args.epochs, batch_size=args.batch_size,
        min_len=args.min_len, max_len=args.max_len, hist_drop=args.hist_drop,
        alpha=args.alpha, focal_gamma=args.focal_gamma, amp=args.amp,
        num_workers_train=args.num_workers_train, num_workers_eval=args.num_workers_eval, pin_memory=args.pin_memory,
        mask_topk=args.mask_topk, mask_mode="none"
    )

    # 3) 模型 + CSKG（硬掩码）
    model2, vocab2, loaders2 = train_model(
        samples=args.samples, cskg=cskg, outdir=str(Path(args.outdir) / "model_plus_cskg"),
        epochs=args.epochs, batch_size=args.batch_size,
        min_len=args.min_len, max_len=args.max_len, hist_drop=args.hist_drop,
        alpha=args.alpha, focal_gamma=args.focal_gamma, amp=args.amp,
        num_workers_train=args.num_workers_train, num_workers_eval=args.num_workers_eval, pin_memory=args.pin_memory,
        mask_topk=args.mask_topk, mask_mode="hard"
    )


if __name__ == "__main__":
    main()
