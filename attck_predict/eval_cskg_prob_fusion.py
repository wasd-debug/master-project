#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, re, ast, gc, math
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

# ---- (与上相同的一些工具/数据集/模型，省略重复注释) ----
TID_RE = re.compile(r"T\d{4}(?:\.\d+)?", re.I)


def clean_tid(tok):
    if tok is None: return ""
    s = str(tok).strip().upper().strip("[](){}',\" \t")
    m = TID_RE.search(s);
    return m.group(0) if m else s


def parse_hist_any(x):
    if x is None: return []
    if isinstance(x, (list, tuple)):
        out = [clean_tid(t) for t in x];
        return [t for t in out if TID_RE.fullmatch(t)]
    s = str(x).strip()
    if s.startswith("[") and s.endswith("]"):
        for parser in (json.loads, ast.literal_eval):
            try:
                arr = parser(s)
                out = [clean_tid(t) for t in arr];
                out = [t for t in out if TID_RE.fullmatch(t)]
                if out: return out
            except Exception:
                pass
    found = TID_RE.findall(s)
    if found: return [t.upper() for t in found]
    out = [clean_tid(t) for t in re.split(r"[\s,]+", s)]
    return [t for t in out if TID_RE.fullmatch(t)]


def build_vocab_from_parquet(parquet_path, cols=("target",), extra_tokens=()):
    pf = pq.ParquetFile(parquet_path);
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


def to_ids(seq, stoi): return [stoi.get(s, 1) for s in seq]


class TTPSimpleDS(Dataset):
    def __init__(self, parquet_path, stoi, split="val", min_len=8, max_len=20):
        self.stoi = stoi;
        self.data = []
        pf = pq.ParquetFile(parquet_path)
        cols_try = ["split", "target", "history", "hist", "hist_ids", "history_ids"]
        cols = [c for c in cols_try if c in pf.schema_arrow.names]
        need = sorted(set(cols) | {"split", "target"})
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=need)
            data = {c: t.column(c).to_pylist() for c in need}
            n = len(data["target"])
            for i in range(n):
                if data.get("split", ["train"] * n)[i] != split: continue
                row = {c: data[c][i] if c in data else None for c in need}
                hist = None
                for k in ("hist_ids", "history_ids", "history", "hist"):
                    if row.get(k) is not None: hist = parse_hist_any(row[k]); break
                if not hist: continue
                L = min(max_len, max(min_len, len(hist)))
                hist = hist[-L:]
                self.data.append((hist, str(row["target"])))
            del t, data;
            gc.collect()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        hist, y = self.data[idx]
        x_ids = torch.tensor(to_ids(hist, self.stoi), dtype=torch.long)
        y_id = torch.tensor(self.stoi.get(y, 1), dtype=torch.long)
        return x_ids, y_id, hist, y


def collate_pad(batch):
    xs, ys, hists, ytoks = zip(*batch)
    L = max(x.size(0) for x in xs)
    X = torch.zeros(len(xs), L, dtype=torch.long)
    for i, x in enumerate(xs): X[i, -x.size(0):] = x
    Y = torch.stack(ys)
    return X, Y, hists, ytoks


class GRUNextTTP(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_layers=2, dropout=0.1, num_classes=None):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.gru = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True, dropout=dropout)
        self.ff = nn.Linear(d_model, num_classes)

    def forward(self, x):
        e = self.emb(x);
        _, h = self.gru(e);
        z = h[-1];
        return self.ff(z)


# ---- CSKG 转移概率 -> log prob 矩阵 ----
class CSKGLogProb:
    def __init__(self, cskg_json, stoi, itos, eps=1e-3):
        g = json.loads(Path(cskg_json).read_text(encoding="utf-8"))
        self.C = len(itos)
        self.stoi = {k.upper(): v for k, v in stoi.items()}
        self.eps = eps
        # 读取 edges
        self.P = {}  # last_tok -> dict(next_id -> prob)
        for last, arr in g.get("edges", {}).items():
            last_u = str(last).upper()
            mp = {}
            s = 0.0
            for e in arr:
                nxt = str(e["to"]).upper()
                p = float(e.get("p", 0.0))
                nid = self.stoi.get(nxt, None)
                if nid is None: continue
                mp[nid] = p;
                s += p
            # 归一化 + epsilon 平滑
            if s <= 0:
                # 若没有边，退化成均匀分布
                base = np.ones(self.C, dtype=np.float32) / self.C
            else:
                base = np.full(self.C, eps, dtype=np.float32)
                for k, v in mp.items():
                    base[k] += (1.0 - eps * self.C) * (v / s)
                base = base / base.sum()
            self.P[last_u] = base
        # 若 key 缺失：全均匀
        self.uniform = np.ones(self.C, dtype=np.float32) / self.C

    def batch_logp(self, batch_hists, device):
        rows = []
        for hist in batch_hists:
            last = str(hist[-1]).upper() if len(hist) else ""
            vec = self.P.get(last, self.uniform)
            rows.append(torch.tensor(np.log(vec + 1e-8), dtype=torch.float32))
        return torch.stack(rows, 0).to(device)


@torch.no_grad()
def eval_fusion(model, loader, device, cskg_lp, alphas=(0.25, 0.5, 1, 2, 3), amp=True, topk=(1, 3, 5)):
    use_cuda = (device == "cuda" and torch.cuda.is_available())
    autocast = torch.cuda.amp.autocast if (amp and use_cuda) else torch.cpu.amp.autocast
    results = {}
    for a in alphas:
        tot = 0;
        corr = {k: 0 for k in topk}
        for (X, Y, hists, _) in loader:
            X = X.to(device);
            Y = Y.to(device)
            with autocast():
                logits = model(X)  # [B,C]
                logp = cskg_lp.batch_logp(hists, device)  # [B,C]
                score = logits + a * logp
                idxs = torch.softmax(score, dim=-1).topk(max(topk), dim=-1)[1]
            tot += Y.size(0)
            for k in topk:
                corr[k] += (idxs[:, :k] == Y.unsqueeze(1)).any(dim=1).sum().item()
        results[a] = {f"top{k}": corr[k] / max(1, tot) for k in topk}
    # 取最优 alpha
    best_alpha = max(results.items(), key=lambda kv: kv[1]["top1"])[0]
    return best_alpha, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cskg_json", required=True)
    ap.add_argument("--batch_size", type=int, default=4096)
    ap.add_argument("--min_len", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=20)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--grid", type=str, default="0.25,0.5,1,2,3")
    ap.add_argument("--eps", type=float, default=1e-3)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    stoi, itos = build_vocab_from_parquet(args.samples, cols=("target",))
    val_ds = TTPSimpleDS(args.samples, stoi, split="val", min_len=args.min_len, max_len=args.max_len)
    test_ds = TTPSimpleDS(args.samples, stoi, split="test", min_len=args.min_len, max_len=args.max_len)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_pad)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_pad)

    C = len(itos)
    model = GRUNextTTP(vocab_size=C, d_model=128, n_layers=2, dropout=0.1, num_classes=C).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))

    cskg_lp = CSKGLogProb(args.cskg_json, stoi, itos, eps=args.eps)
    alphas = [float(x) for x in args.grid.split(",") if x]

    # 先在 VAL 搜 alpha
    a_best, grid_val = eval_fusion(model, val_loader, device, cskg_lp, alphas, amp=args.amp)
    print("[VAL][grid prob-fusion]", json.dumps(grid_val, ensure_ascii=False))
    print("[VAL][best alpha]", a_best)

    # 用最优 alpha 跑 TEST
    a_best_test, grid_test = eval_fusion(model, test_loader, device, cskg_lp, (a_best,), amp=args.amp)
    print("[TEST][alpha=", a_best, "]", json.dumps(grid_test[a_best], ensure_ascii=False))


if __name__ == "__main__":
    main()
