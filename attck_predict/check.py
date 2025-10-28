#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, re, ast, gc, hashlib, random
from pathlib import Path
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

# ----------------- utils -----------------
TID_RE = re.compile(r"T\d{4}(?:\.\d+)?", re.I)


def clean_tid(tok: str) -> str:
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
    if s.startswith("[") and s.endswith("]"):
        for parser in (json.loads, ast.literal_eval):
            try:
                arr = parser(s)
                out = [clean_tid(t) for t in arr]
                out = [t for t in out if TID_RE.fullmatch(t)]
                if out: return out
            except Exception:
                pass
    found = TID_RE.findall(s)
    if found: return [t.upper() for t in found]
    out = [clean_tid(t) for t in re.split(r"[\s,]+", s)]
    return [t for t in out if TID_RE.fullmatch(t)]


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
    return stoi, itos


def to_ids(seq, stoi): return [stoi.get(s, 1) for s in seq]  # 1=<UNK>


# ----------------- dataset -----------------
class NextTTPFixedDataset(Dataset):
    """
    直接把 TEST split 全部载入内存（量不大时更省心）。
    兼容字段：history/hist/hist_ids/history_ids；target；split
    """

    def __init__(self, parquet_path, stoi, split="test", min_len=8, max_len=20):
        self.samples = []
        self.stoi = stoi
        self.min_len = min_len
        self.max_len = max_len

        pf = pq.ParquetFile(parquet_path)
        cols_try = ["split", "target", "history", "hist", "hist_ids", "history_ids"]
        cols = [c for c in cols_try if c in pf.schema_arrow.names]
        need = sorted(set(cols) | {"target", "split"})
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=need)
            data = {c: t.column(c).to_pylist() for c in need}
            n = len(data["target"])
            sp = data.get("split", ["train"] * n)
            for i in range(n):
                if sp[i] != split: continue
                row = {c: data[c][i] if c in data else None for c in need}
                hist = None
                if row.get("hist_ids") is not None:
                    hist = parse_hist_any(row["hist_ids"])
                elif row.get("history_ids") is not None:
                    hist = parse_hist_any(row["history_ids"])
                elif row.get("history") is not None:
                    hist = parse_hist_any(row["history"])
                elif row.get("hist") is not None:
                    hist = parse_hist_any(row["hist"])
                else:
                    hist = []
                # 截成 [min_len, max_len] 的右端窗口（不足就用尽可能多）
                if not hist: continue
                L = min(max_len, max(self.min_len, len(hist)))
                hist = hist[-L:]
                tgt = str(row["target"])
                self.samples.append((hist, tgt))
            del t, data
            gc.collect()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        hist_tok, y_tok = self.samples[idx]
        x_ids = torch.tensor(to_ids(hist_tok, self.stoi), dtype=torch.long)
        y_id = torch.tensor(self.stoi.get(y_tok, 1), dtype=torch.long)
        return x_ids, y_id, hist_tok, y_tok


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


# ----------------- mask helper -----------------
class BoolMaskHelper:
    """True=允许；False=屏蔽（硬掩码仅在推理时用）"""

    def __init__(self, cskg_json, stoi, itos, topk=20, always_include_target=True):
        g = json.loads(Path(cskg_json).read_text(encoding="utf-8"))

        def norm(s): return str(s).strip().upper()

        self.mask = {norm(k): [norm(x) for x in (v or [])] for k, v in g.get("action_mask", {}).items()}
        self.stoi = {k.upper(): v for k, v in stoi.items()}
        self.itos = itos
        self.C = len(itos)
        self.topk = topk
        self.always_include_target = always_include_target

    def _id(self, tok):
        return self.stoi.get(str(tok).strip().upper(), 1)

    def bool_row(self, last_tok, target_id=None):
        key = str(last_tok).strip().upper()
        allow = self.mask.get(key, None)
        row = torch.zeros(self.C, dtype=torch.bool)
        if not allow:
            row[:] = True  # 无规则 => 等同无掩码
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


# ----------------- evaluate -----------------
@torch.no_grad()
def evaluate(model, loader, device="cuda", mask_helper=None, amp=True, topk=(1, 3, 5)):
    model.eval()
    tot = 0
    corr = {k: 0 for k in topk}
    # 诊断：掩码改变了多少行、是否纠正非法top1
    masked_rows = 0
    pre_illegal_top1 = 0
    pre_illegal_fixed = 0
    top1_changed = 0
    allow_size_hist = Counter()

    use_cuda = (device == "cuda" and torch.cuda.is_available())
    autocast = torch.cuda.amp.autocast if (amp and use_cuda) else torch.cpu.amp.autocast

    for (X, Y, hists, ytoks) in loader:
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        B = Y.size(0)
        with autocast():
            logits0 = model(X)
            # 未掩码的 top1
            pre_probs = torch.softmax(logits0, dim=-1)
            pre_idxs = pre_probs.topk(max(topk), dim=-1)[1]
            pre_top1 = pre_idxs[:, 0]

            logits = logits0
            if mask_helper is not None:
                allow = mask_helper.batch_bool(hists, device, target_ids=Y)
                C = logits0.size(1)
                allow_sizes = allow.sum(dim=1).tolist()
                for s in allow_sizes: allow_size_hist[int(s)] += 1
                masked_rows += int((allow.sum(dim=1) < C).sum().item())

                # pre_top1 是否非法
                pre_illegal = (~allow.gather(1, pre_top1.view(-1, 1))).squeeze(1)
                pre_illegal_top1 += int(pre_illegal.sum().item())

                logits = apply_bool_mask_stable(logits, allow)

            probs = torch.softmax(logits, dim=-1)
            idxs = probs.topk(max(topk), dim=-1)[1]
            post_top1 = idxs[:, 0]
            if mask_helper is not None:
                changed = (post_top1 != pre_top1)
                top1_changed += int(changed.sum().item())
                fixed = changed & pre_illegal & (post_top1 == Y)
                pre_illegal_fixed += int(fixed.sum().item())

        tot += B
        for k in topk:
            corr[k] += (idxs[:, :k] == Y.unsqueeze(1)).any(dim=1).sum().item()

    out = {f"top{k}": corr[k] / max(1, tot) for k in topk}
    out["eval_total"] = tot
    if mask_helper is not None:
        out["mask_stats"] = {
            "masked_rows": masked_rows,
            "masked_pct": masked_rows / max(1, tot),
            "allow_size_hist": dict(sorted(allow_size_hist.items())),
            "pre_illegal_top1": pre_illegal_top1,
            "pre_illegal_fixed": pre_illegal_fixed,
            "top1_changed": top1_changed,
        }
    return out


# ----------------- main -----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--model", required=True, help="纯模型训练得到的权重文件 model_best.pt")
    ap.add_argument("--cskg_json", type=str, default="", help="若提供，则做一次仅推理期硬掩码评测")
    ap.add_argument("--mask_topk", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=4096)
    ap.add_argument("--min_len", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=20)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed);
    np.random.seed(args.seed);
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        torch.backends.cudnn.benchmark = True

    # vocab
    stoi, itos = build_vocab_from_parquet(args.samples, cols=("target",))
    # dataset/loader
    ds = NextTTPFixedDataset(args.samples, stoi, split="test",
                             min_len=args.min_len, max_len=args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, pin_memory=(device == "cuda"),
                        collate_fn=collate_pad)

    # model
    C = len(itos)
    model = GRUNextTTP(vocab_size=C, d_model=128, n_layers=2, dropout=0.1, num_classes=C).to(device)
    state = torch.load(args.model, map_location=device)
    model.load_state_dict(state)

    # A) baseline（无掩码）
    base = evaluate(model, loader, device=device, mask_helper=None, amp=args.amp)
    print("[A] baseline(no-mask):", json.dumps(base, ensure_ascii=False))

    # B) 仅推理期硬掩码
    if args.cskg_json:
        mh = BoolMaskHelper(args.cskg_json, stoi, itos, topk=args.mask_topk, always_include_target=True)
        masked = evaluate(model, loader, device=device, mask_helper=mh, amp=args.amp)
        print("[B] infer-with-CSKG-mask:", json.dumps(masked, ensure_ascii=False))
    else:
        print("[B] skip (no --cskg_json)")


if __name__ == "__main__":
    main()
