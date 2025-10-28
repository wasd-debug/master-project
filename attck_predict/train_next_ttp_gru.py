import argparse
import contextlib
import gc
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path
import ast
import re

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.data import IterableDataset, DataLoader
from torch.utils.data import get_worker_info


# ---------- helpers ----------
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


def to_ids(seq, stoi): return [stoi.get(s, 1) for s in seq]  # 1=<UNK>


TID_RE = re.compile(r"T\d{4}(?:\.\d+)?", re.I)


def clean_tid(tok: str) -> str:
    """把 'T1110'] / " T1498," / ['T1046'] 这类脏 token 清成 TXXXX(.XXX)"""
    if tok is None:
        return ""
    s = str(tok).strip().upper()
    # 快路：完全匹配 TID
    if TID_RE.fullmatch(s):
        return s
    # 去常见外壳：引号/括号/逗号
    s = s.strip("[](){}',\" \t")
    # 在中间兜底找一个 TID
    m = TID_RE.search(s)
    return m.group(0) if m else s


def parse_hist_any(x) -> list[str]:
    """把任何历史表示（list/json/字面量/字符串）解析成 TID 列表"""
    if x is None:
        return []
    # 已经是 list/tuple
    if isinstance(x, (list, tuple)):
        out = [clean_tid(t) for t in x]
        return [t for t in out if TID_RE.fullmatch(t)]
    s = str(x).strip()
    # JSON 风格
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
    # 直接从字符串里抓 TID
    found = TID_RE.findall(s)
    if found:
        return [t.upper() for t in found]
    # 最后兜底：空格/逗号切分
    out = [clean_tid(t) for t in re.split(r"[\s,]+", s)]
    return [t for t in out if TID_RE.fullmatch(t)]


def best_effort_history(row) -> list[str]:
    """优先用 *_ids，其次用 history/hist，最终都交给 parse_hist_any 清洗"""
    for k in ("hist_ids", "history_ids"):
        if k in row and row[k] is not None:
            return parse_hist_any(row[k])
    for k in ("history", "hist"):
        if k in row and row[k] is not None:
            return parse_hist_any(row[k])
    return []


def last_nonpad(x_ids):
    for v in reversed(x_ids):
        if v not in (0, None): return v
    return 0


def stable_rand01(*keys):
    h = hashlib.md5("|".join(str(k) for k in keys).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def strip_tail_run_keep1(hist, y):
    if not hist: return hist
    j = len(hist) - 1
    while j >= 0 and hist[j] == y:
        j -= 1
    # j 为最后一个 != y 的位置；尾段长度 = len(hist)-1-j
    tail_len = len(hist) - 1 - j
    if j < 0:
        # 全是 y：仍然保留 1 个（不可避免地引入自环，但后续 selfloop_drop 会随机丢弃一部分）
        return [y]
    else:
        keep_tail = [y] if tail_len > 0 else []
        return hist[:j + 1] + keep_tail


# ---------- Dataset ----------
class NextTTPDataset(IterableDataset):

    def __init__(self, parquet_path, stoi, split="train",
                 min_len=8, max_len=20, hist_drop=0.0,
                 selfloop_drop=0.5, prior_keep_map=None, prediction_mode="next_step"):
        self.parquet_path = parquet_path
        self.stoi = stoi
        self.split = split
        self.min_len = min_len
        self.max_len = max_len
        self.hist_drop = hist_drop
        self.selfloop_drop = selfloop_drop
        self.prior_keep_map = prior_keep_map or {}  # e.g. {"T1498":0.6}
        self.prediction_mode = prediction_mode

    def __iter__(self):
        pf = pq.ParquetFile(self.parquet_path)
        nrg = pf.num_row_groups

        # ---- 按 DataLoader worker 分片，避免每个 worker 都读全量 ----
        wi = get_worker_info()
        if wi is None:
            worker_id, num_workers = 0, 1
            start, step = 0, 1
        else:
            worker_id, num_workers = wi.id, wi.num_workers
            start, step = worker_id, num_workers

        print(f"[Dataset] row_groups={nrg}, worker_id={worker_id}, num_workers={num_workers}, "
              f"range=({start}:{nrg}:{step})")

        cols = ["split", "target", "session_id", "end_event_index", "ts_end_ms",
                "hist_ids", "history_ids", "history", "hist"]
        cols = [c for c in cols if c in pf.schema_arrow.names]
        need = set(cols) | {"split", "target"}
        cols = sorted(list(need))

        processed_rows = 0  # 样本计数（不是 row group 计数）

        # 可选：给每个 worker 稍微扰动一下随机性（不会影响可重复性，因为下游你用 stable_rand01）
        random.seed((worker_id + 1) * 9973)

        for rg in range(start, nrg, step):
            t = pf.read_row_group(rg, columns=cols)
            data = {c: t.column(c).to_pylist() for c in cols}
            n = len(data["target"])
            for i in range(n):
                sp = data.get("split", ["train"] * n)[i]
                if sp != self.split:
                    continue
                y_tok = str(data["target"][i])

                keep_p = (self.prior_keep_map or {}).get(y_tok, 1.0)
                if keep_p < 1.0 and stable_rand01("keep", y_tok, i, rg) > keep_p:
                    continue

                # 取行 → 解析历史（保留原始末项用于 next_change 判断）
                row = {c: data[c][i] if c in data else None for c in cols}
                hist_tok_raw = best_effort_history(row)
                if not hist_tok_raw:
                    continue

                y_tok = str(data["target"][i])

                # —— next_change 模式：原始历史末项若等于 y，直接丢弃该样本（我们只学“变化”） ——
                if getattr(self, "prediction_mode", "next_step") == "next_change":
                    if len(hist_tok_raw) > 0 and hist_tok_raw[-1] == y_tok:
                        continue

                # 你已有的“把历史末尾等于 target 的连续段剔除”（避免自泄漏）
                hist_tok = list(hist_tok_raw)
                j = len(hist_tok) - 1
                while j >= 0 and str(hist_tok[j]) == y_tok:
                    j -= 1
                hist_tok = hist_tok[:j + 1]
                if not hist_tok:
                    continue  # 全是自循环，跳过

                # 随机历史长度截断
                L = random.randint(self.min_len, self.max_len)
                hist_tok = hist_tok[-L:]

                # 历史 token dropout
                if self.hist_drop > 0:
                    kept = [tok for tok in hist_tok if random.random() > self.hist_drop]
                    hist_tok = kept if kept else hist_tok[-1:]

                # 数值化
                x_ids = to_ids(hist_tok, self.stoi)
                y_id = self.stoi.get(y_tok, 1)

                # 自循环丢弃（最后一个历史ID==目标ID时，以概率丢弃）
                if self.selfloop_drop > 0 and last_nonpad(x_ids) == y_id:
                    if random.random() < self.selfloop_drop:
                        continue

                yield torch.tensor(x_ids, dtype=torch.long), torch.tensor(y_id, dtype=torch.long), hist_tok, y_tok

                processed_rows += 1
                if processed_rows % 10000 == 0:
                    print(f"[Dataset w{worker_id}] processed samples: {processed_rows}")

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


# ---------- Model ----------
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


# ---------- Losses ----------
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


@torch.no_grad()
def evaluate(model, loader, device="cuda",
             mask_helper=None,  # BoolMaskHelper 或 旧的加法式 MaskHelper
             pri_bias=None,
             topk=(1, 3, 5),
             amp=True,
             only_nonloop=False,
             mask_strict=False):
    """
    评估 + 全量掩码诊断：
      - 支持布尔掩码(推荐)与加法掩码两种方式
      - 统计掩码覆盖、允许集合大小分布、-inf/负数、非法Top1被纠正等
    """
    model.eval()
    tot = 0
    corr = {k: 0 for k in topk}
    corr_nt = {k: 0 for k in topk}
    ntot = 0

    # 掩码诊断计数
    masked_rows = 0
    allow_size_sum = 0
    allow_size_n = 0
    allow_size_hist = Counter()
    mask_nonzero_rows = 0
    mask_with_inf = 0
    mask_with_negative = 0
    pre_illegal_top1 = 0
    pre_illegal_fixed = 0
    top1_changed = 0

    # AMP
    use_cuda = (device == "cuda" and torch.cuda.is_available())
    autocast = torch.cuda.amp.autocast if (amp and use_cuda) else torch.cpu.amp.autocast

    batch_idx = 0
    for (X, Y, hists, ytoks) in loader:
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        B = Y.size(0)

        with autocast():
            logits_raw = model(X)  # [B, C]
            if pri_bias is not None:
                logits_raw = logits_raw - pri_bias

            # 预先算未掩码 top1（用于“掩码是否纠错”的统计）
            probs_pre = torch.softmax(logits_raw, dim=-1)
            _, idxs_pre = probs_pre.topk(max(topk), dim=-1)
            top1_pre = idxs_pre[:, 0]

            # 构造掩码并应用
            logits = logits_raw
            C = logits_raw.size(1)
            allowed_bool = None  # [B, C] True=允许

            if mask_helper is not None:
                # Bool 掩码
                if hasattr(mask_helper, "batch_bool"):
                    allowed_bool = mask_helper.batch_bool(
                        hists, device,
                        target_ids=(None if mask_strict else Y)
                    )
                    allow_sizes = allowed_bool.sum(dim=1)
                    allow_size_sum += int(allow_sizes.sum().item())
                    allow_size_n += B
                    for s in allow_sizes.tolist():
                        allow_size_hist[int(s)] += 1
                    masked_rows += int((allow_sizes < C).sum().item())

                    # 真正替换（数值稳定，不依赖 dtype）
                    logits = apply_bool_mask_stable(logits, allowed_bool)

                    # 统计“未掩码 top1 是否非法”
                    pre_illegal = (~allowed_bool.gather(1, top1_pre.view(-1, 1))).squeeze(1)
                    pre_illegal_top1 += int(pre_illegal.sum().item())

                # 加法掩码
                elif hasattr(mask_helper, "batch_mask"):
                    M = mask_helper.batch_mask(
                        hists, device,
                        target_ids=(None if mask_strict else Y)
                    )
                    logits = logits + M
                    allowed_bool = (M == 0)
                    allow_sizes = allowed_bool.sum(dim=1)
                    allow_size_sum += int(allow_sizes.sum().item())
                    allow_size_n += B
                    for s in allow_sizes.tolist():
                        allow_size_hist[int(s)] += 1
                    masked_rows += int((allow_sizes < C).sum().item())

                    mask_nonzero_rows += int((M != 0).any(dim=1).sum().item())
                    mask_with_inf += int((~torch.isfinite(M)).any(dim=1).sum().item())
                    mask_with_negative += int((M < 0).any(dim=1).sum().item())

                    pre_illegal = (~allowed_bool.gather(1, top1_pre.view(-1, 1))).squeeze(1)
                    pre_illegal_top1 += int(pre_illegal.sum().item())

                # softmax & topk
            probs = torch.softmax(logits, dim=-1)
            _, idxs = probs.topk(max(topk), dim=-1)
            top1_post = idxs[:, 0]

            # —— 可选：只评“非自循环”子集 —— #
        last_ids = X.gather(1, (X != 0).sum(dim=1, keepdim=True) - 1).squeeze(1)
        mask_nt = (last_ids != Y)

        if only_nonloop:
            if mask_nt.any():
                idxs = idxs[mask_nt]
                Y_eval = Y[mask_nt]
                B_eval = Y_eval.size(0)
            else:
                continue  # 本 batch 无非自循环样本
        else:
            Y_eval = Y
            B_eval = Y.size(0)

        # 统计 top-k
        tot += B_eval
        for k in topk:
            corr[k] += (idxs[:, :k] == Y_eval.unsqueeze(1)).any(dim=1).sum().item()

        # 同时保留“非自循环指标”（便于对比）
        if mask_nt.any():
            nt = int(mask_nt.sum().item())
            ntot += nt
            idxs_nt = idxs[mask_nt] if not only_nonloop else idxs  # already masked
            Y_nt = Y[mask_nt] if not only_nonloop else Y_eval
            for k in topk:
                corr_nt[k] += (idxs_nt[:, :k] == Y_nt.unsqueeze(1)).any(dim=1).sum().item()

        # 掩码是否改变了 top1 / 是否把非法 top1 改正为真值
        if mask_helper is not None:
            changed = (top1_post != top1_pre)
            top1_changed += int(changed.sum().item())
            if allowed_bool is not None:
                fixed = changed & pre_illegal & (top1_post == Y)
                pre_illegal_fixed += int(fixed.sum().item())

        # 输出指标
    out = {f"top{k}": corr[k] / max(1, tot) for k in topk}
    out_nt = {f"top{k}_nonloop": corr_nt[k] / max(1, ntot) for k in topk}
    out.update(out_nt)
    out["eval_total"] = tot
    out["eval_nonloop"] = ntot

    # 掩码统计
    mask_stats = {}
    if mask_helper is not None:
        avg_allow = (allow_size_sum / allow_size_n) if allow_size_n > 0 else float("nan")
        mask_stats.update({
            "masked_rows": masked_rows,
            "masked_pct": masked_rows / max(1, tot),
            "avg_allow_size": avg_allow,
            "allow_size_hist": dict(sorted(allow_size_hist.items())),
            "pre_illegal_top1": pre_illegal_top1,
            "pre_illegal_fixed": pre_illegal_fixed,
            "top1_changed": top1_changed,
        })
        if "mask_nonzero_rows" in locals():
            mask_stats.update({
                "mask_nonzero_rows": mask_nonzero_rows,
                "mask_with_inf_rows": mask_with_inf,
                "mask_with_negative_rows": mask_with_negative,
            })
    out["mask_stats"] = mask_stats

    # 控制台摘要
    print(f"Evaluation completed. Total={tot}, nonloop={ntot} | "
          f"top1={out.get('top1', 0):.4f}, top3={out.get('top3', 0):.4f}, top5={out.get('top5', 0):.4f}")
    if mask_helper is not None:
        ms = out["mask_stats"]
        print("Mask summary: "
              f"masked_rows={ms.get('masked_rows', 0)}/{tot} ({ms.get('masked_pct', 0) * 100:.2f}%), "
              f"avg_allow={ms.get('avg_allow_size', float('nan')):.2f}, "
              f"pre_illegal_top1={ms.get('pre_illegal_top1', 0)}, "
              f"fixed={ms.get('pre_illegal_fixed', 0)}, "
              f"top1_changed={ms.get('top1_changed', 0)}")
        if "mask_nonzero_rows" in ms:
            print(f"Additive-mask stats: nonzero_rows={ms['mask_nonzero_rows']}, "
                  f"with_inf={ms['mask_with_inf_rows']}, with_negative={ms['mask_with_negative_rows']}")

    return out


# ---------- CSKG mask helper ----------
class MaskHelper:
    def __init__(self, cskg_json, stoi, itos, topk=20, always_include_target=True, soft=None):
        """
        soft: None => 硬掩码(非法类别 = -inf)
              负值(如 -4.0) => 软掩码(非法类别加上负偏置)
        """
        g = json.loads(Path(cskg_json).read_text(encoding="utf-8"))
        raw = g.get("action_mask", {})

        # 统一规范化：去空格 + 大写
        def norm_tok(t):
            return str(t).strip().upper()

        self.mask = {norm_tok(k): [norm_tok(x) for x in v] for k, v in raw.items()}
        self.topk = topk
        self.always_include_target = always_include_target
        self.soft = soft  # None / -4.0

        # 为了鲁棒：建立一个大小写无关的 stoi 查询
        self.stoi_raw = stoi
        self._stoi_upper = {k.upper(): v for k, v in stoi.items()}
        self.itos = itos
        self.C = len(itos)

    def _id(self, tok):
        if tok in self.stoi_raw:
            return self.stoi_raw[tok]
        u = tok.upper()
        return self._stoi_upper.get(u, 1)  # 1=<UNK>

    def mask_vec(self, last_tok, target_id=None):
        # 归一化 last
        key = str(last_tok).strip().upper()
        allow = self.mask.get(key, None)

        if self.soft is None:
            m = torch.full((self.C,), float("-inf"))
        else:
            m = torch.full((self.C,), float(self.soft))

        if not allow:
            # 未知 last → 不做限制
            m[:] = 0.0
        else:
            for t in allow[:self.topk]:
                m[self._id(t)] = 0.0

        if self.always_include_target and target_id is not None:
            m[int(target_id)] = 0.0

        # 若全是 -inf（理论不会发生，但兜底）
        if not torch.isfinite(m).any():
            m[:] = 0.0
        return m

    def batch_mask(self, batch_hists, device, target_ids=None):
        vecs = []
        for i, hist in enumerate(batch_hists):
            last = hist[-1] if len(hist) else ""
            tid = int(target_ids[i]) if target_ids is not None else None
            vecs.append(self.mask_vec(last, tid))
        return torch.stack(vecs, dim=0).to(device)


class BoolMaskHelper:
    def __init__(self, cskg_json, stoi, itos, topk=20, always_include_target=True, strict=False):
        import json
        from pathlib import Path
        g = json.loads(Path(cskg_json).read_text(encoding="utf-8"))

        def norm(s): return str(s).strip().upper()

        self.mask = {norm(k): [norm(x) for x in (v or [])] for k, v in g.get("action_mask", {}).items()}
        self.stoi = {k.upper(): v for k, v in stoi.items()}
        self.itos = itos
        self.C = len(itos)
        self.topk = topk
        self.always_include_target = always_include_target

        # 诊断计数器
        self.strict = strict
        self.hit_cnt = 0
        self.miss_cnt = 0
        self.miss_examples = {}

    def _id(self, tok):
        return self.stoi.get(str(tok).strip().upper(), 1)  # 1=<UNK>

    def bool_row(self, last_tok, target_id=None):
        key = str(last_tok).strip().upper()
        allow = self.mask.get(key, None)

        if allow is None:
            # MISS 时保守策略：只放行自环（如果 last 是合法 TID），以及真标签
            row = torch.zeros(self.C, dtype=torch.bool)
            last_id = self._id(last_tok)
            if last_id not in (0, 1):  # 0=<PAD>, 1=<UNK>
                row[last_id] = True
            else:
                # 实在无从识别，才全放行（应极少见）
                row[:] = True
        else:
            row = torch.zeros(self.C, dtype=torch.bool)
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

    def summary(self):
        total = self.hit_cnt + self.miss_cnt
        return {
            "hits": self.hit_cnt, "miss": self.miss_cnt,
            "hit_rate": (self.hit_cnt / total) if total else None,
            "miss_examples": self.miss_examples
        }


def apply_bool_mask_stable(logits: torch.Tensor, allowed_bool: torch.Tensor, margin: float = 50.0):
    """
    logits: [B, C]（可能是 fp16/bf16/fp32）
    allowed_bool: [B, C]，True=允许；False=屏蔽
    margin: 比当前行最小值再低一些，确保被压下去
    """
    # 行最小值（不传梯度更稳，也可不 detach）
    row_min = logits.detach().min(dim=1, keepdim=True).values
    fill_val = row_min - margin
    # 不允许的位置用 fill_val 替换
    return torch.where(allowed_bool, logits, fill_val)


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--min_len", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=20)
    ap.add_argument("--hist_drop", type=float, default=0.1)
    ap.add_argument("--selfloop_drop", type=float, default=0.6)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--focal_gamma", type=float, default=0.0)
    ap.add_argument("--prior_debias", type=float, default=0.3)
    ap.add_argument("--keep_map_json", type=str, default="")
    ap.add_argument("--cskg_json", type=str, default="")
    ap.add_argument("--mask_topk", type=int, default=20)
    # —— 新增评估/任务控制开关 ——
    ap.add_argument("--eval_only_nonloop", action="store_true",
                    help="只在 last!=target 的子集上计算主指标（更贴近“预测变化”）")
    ap.add_argument("--eval_mask_strict", action="store_true",
                    help="评估时启用严格掩码：不补放真标签，用于自检CSKG是否‘给答案’")
    ap.add_argument("--prediction_mode", choices=["next_step", "next_change"], default="next_step",
                    help="next_step=预测下一步（现状）；next_change=仅保留下一步发生变化的样本")

    # GPU/AMP/Loader 优化参数
    ap.add_argument("--num_workers_train", type=int, default=4)
    ap.add_argument("--num_workers_eval", type=int, default=2)
    ap.add_argument("--pin_memory", action="store_true")
    ap.add_argument("--amp", action="store_true", help="开启混合精度训练/推理")
    ap.add_argument("--grad_accum", type=int, default=1, help="梯度累积步数")
    ap.add_argument("--dataparallel", action="store_true", help="多卡用 DataParallel 包一层")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_disable_mask", action="store_true")
    ap.add_argument("--eval_disable_prior", action="store_true")
    ap.add_argument("--init_weight", type=str, default="", help="可选：从该权重热启动")
    ap.add_argument("--mask_soft", type=float, default=-3.0, help="非法类的软惩罚（负数）。<0 启用加法掩码，=0 关闭掩码")
    ap.add_argument("--mask_dropout", type=float, default=0.3, help="训练期按比例随机关闭掩码（防止依赖）")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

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

    os.makedirs(args.outdir, exist_ok=True)

    # 词表 & 训练集频率
    extra = []
    if args.cskg_json and Path(args.cskg_json).exists():
        g = json.loads(Path(args.cskg_json).read_text(encoding="utf-8"))
        nodes = g.get("nodes", [])
        # action_mask 里的所有目的节点也一起纳入
        am = g.get("action_mask", {})
        allow_flat = []
        for v in am.values():
            allow_flat.extend(v or [])
        extra = list(dict.fromkeys(nodes + allow_flat))

    stoi, itos, train_cnt = build_vocab_from_parquet(
        args.samples, cols=("target",), extra_tokens=extra
    )
    json.dump({"stoi": stoi, "itos": itos}, open(Path(args.outdir) / "vocab.json", "w"),
              ensure_ascii=False, indent=2)

    keep_map = {}
    if args.keep_map_json and Path(args.keep_map_json).exists():
        keep_map = json.loads(Path(args.keep_map_json).read_text(encoding="utf-8"))

    # 数据集
    train_ds = NextTTPDataset(args.samples, stoi, split="train",
                              min_len=args.min_len, max_len=args.max_len,
                              hist_drop=args.hist_drop, selfloop_drop=args.selfloop_drop,
                              prior_keep_map=keep_map, prediction_mode=args.prediction_mode)
    val_ds = NextTTPDataset(args.samples, stoi, split="val",
                            min_len=args.max_len, max_len=args.max_len,
                            hist_drop=0.0, selfloop_drop=0.0, prediction_mode=args.prediction_mode)
    test_ds = NextTTPDataset(args.samples, stoi, split="test",
                             min_len=args.max_len, max_len=args.max_len,
                             hist_drop=0.0, selfloop_drop=0.0, prediction_mode=args.prediction_mode)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, collate_fn=collate_pad,
                              num_workers=args.num_workers_train, pin_memory=args.pin_memory,
                              persistent_workers=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate_pad,
                            num_workers=args.num_workers_eval, pin_memory=args.pin_memory,
                            persistent_workers=(args.num_workers_eval > 0))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, collate_fn=collate_pad,
                             num_workers=args.num_workers_eval, pin_memory=args.pin_memory,
                             persistent_workers=(args.num_workers_eval > 0))

    # 模型
    model = GRUNextTTP(vocab_size=len(itos), d_model=128, n_layers=2, dropout=0.1, num_classes=len(itos)).to(device)
    if args.dataparallel and torch.cuda.device_count() > 1:
        print(f"Using DataParallel on {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    # ---- 热启动（可选）----
    if args.init_weight and Path(args.init_weight).exists():
        sd = torch.load(args.init_weight, map_location=device)
        target_model = model.module if isinstance(model, nn.DataParallel) else model
        missing, unexpected = target_model.load_state_dict(sd, strict=False)
        print(f"[init] loaded weights from {args.init_weight} | missing={len(missing)} unexpected={len(unexpected)}")

    # 类权重
    pf = pq.ParquetFile(args.samples)
    cnt = Counter()
    N = 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["target", "split"])
        y = t.column("target").to_pylist()
        sp = t.column("split").to_pylist() if "split" in t.schema.names else ["train"] * len(y)
        for yy, ss in zip(y, sp):
            if ss != "train": continue
            cnt[stoi.get(str(yy), 1)] += 1;
            N += 1
    K = len(stoi)
    w = np.ones(K, dtype=np.float32)
    for k, c in cnt.items():
        w[k] = (N / (max(1, len(cnt)) * c)) ** args.alpha
    w[0] = 0.0
    class_weights = torch.tensor(w, dtype=torch.float32).to(device)

    # 损失
    if args.focal_gamma > 0:
        loss_fn = FocalLoss(weight=class_weights, gamma=args.focal_gamma, ignore_index=0)
    else:
        loss_fn = nn.CrossEntropyLoss(weight=class_weights, ignore_index=0)

    # 先验去偏
    # --- prior debias (fixed) ---
    pri_bias = None
    if args.prior_debias > 0:
        pad_idx, unk_idx = 0, 1
        K = len(stoi)
        valid_ids = [i for i in range(K) if i not in (pad_idx, unk_idx)]
        tot = sum(cnt.get(i, 0) for i in valid_ids)
        if tot > 0:
            prior = np.zeros(K, dtype=np.float32)
            for i in valid_ids:
                prior[i] = cnt.get(i, 0) / tot
            logp = np.log(np.maximum(prior, 1e-8))
            logp[pad_idx] = 0.0;
            logp[unk_idx] = 0.0
            mu = logp[valid_ids].mean() if valid_ids else 0.0
            logp[valid_ids] -= mu
            pri_bias = torch.tensor(args.prior_debias * logp, dtype=torch.float32, device=device)
            print(f"[prior] min/max={float(pri_bias.min()):.4f}/{float(pri_bias.max()):.4f} "
                  f"| pad={float(pri_bias[pad_idx]):.4f} unk={float(pri_bias[unk_idx]):.4f}")

    # CSKG 掩码
    mask_helper = None
    if args.cskg_json and Path(args.cskg_json).exists() and args.mask_soft < 0:
        mask_helper = MaskHelper(args.cskg_json, stoi, itos, topk=args.mask_topk,
                                 always_include_target=True, soft=args.mask_soft)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler('cuda', enabled=(args.amp and device == 'cuda'))
    autocast = (lambda: torch.amp.autocast('cuda')) if (args.amp and device == 'cuda') else contextlib.nullcontext

    best = {"val_top1": 0.0}

    for ep in range(1, args.epochs + 1):
        model.train()
        step = 0
        seen_samples = 0
        opt.zero_grad(set_to_none=True)
        # 添加epoch开始日志
        print(f"[ep{ep}] Starting epoch training...")
        for batch_idx, (X, Y, hists, ytoks) in enumerate(train_loader):
            seen_samples += Y.size(0)
            X = X.to(device, non_blocking=True)
            Y = Y.to(device, non_blocking=True)
            if device == "cuda" and step % 100 == 0:
                torch.cuda.synchronize()
            with autocast():
                logits = model(X)
                if pri_bias is not None:
                    logits = logits - pri_bias

                # 训练期：以概率 mask_dropout 关闭掩码
                use_mask = (mask_helper is not None) and (random.random() > args.mask_dropout)
                if use_mask:
                    M = mask_helper.batch_mask(hists, device, target_ids=Y)  # [B, C]
                    logits = logits + M

                loss = loss_fn(logits, Y) / max(1, args.grad_accum)

            scaler.scale(loss).backward()
            if (step + 1) % args.grad_accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            # 添加训练进度日志
            if batch_idx % 50 == 0:
                print(f"[ep{ep}] batch {batch_idx}: loss={loss.item() * args.grad_accum:.4f} | seen={seen_samples}")

            step += 1

        # 验证（同样可用 AMP + 掩码 + 先验去偏）
        print(f"[ep{ep}] Starting validation...")
        val_metrics = evaluate(model, val_loader, device=device,
                               mask_helper=None if args.eval_disable_mask else mask_helper,
                               pri_bias=None if args.eval_disable_prior else pri_bias,
                               amp=args.amp,
                               only_nonloop=args.eval_only_nonloop,
                               mask_strict=args.eval_mask_strict)
        print(f"[ep{ep}] val:", val_metrics)
        should_save = False
        if val_metrics["top1"] > best["val_top1"]:
            best["val_top1"] = val_metrics["top1"]
            should_save = True
        elif ep == 1:  # 第一个epoch无论如何都保存一次
            should_save = True

        if should_save:
            # DataParallel 包装时要拿 .module
            to_save = model.module if isinstance(model, nn.DataParallel) else model
            torch.save(to_save.state_dict(), Path(args.outdir) / "model_best.pt")
            json.dump(val_metrics, open(Path(args.outdir) / "val_best.json", "w"), indent=2)

        torch.cuda.empty_cache() if device == "cuda" else None

    # 测试
    # 重新构建单卡模型载入权重（即便训练时用了 DataParallel）
    single_model = GRUNextTTP(vocab_size=len(itos), d_model=128, n_layers=2, dropout=0.1, num_classes=len(itos)).to(
        device)
    single_model.load_state_dict(torch.load(Path(args.outdir) / "model_best.pt", map_location=device))
    test_metrics = evaluate(model, val_loader, device=device,
                               mask_helper=None if args.eval_disable_mask else mask_helper,
                               pri_bias=None if args.eval_disable_prior else pri_bias,
                               amp=args.amp,
                               only_nonloop=args.eval_only_nonloop,
                               mask_strict=args.eval_mask_strict)
    json.dump(test_metrics, open(Path(args.outdir) / "test_metrics.json", "w"), indent=2)
    print("[DONE] test:", test_metrics)


if __name__ == "__main__":
    main()
# 155569
#  python .\attck_predict\train_next_ttp_gru.py --samples .\data\uem\next_ttp_synth_change_only_v2.parquet --outdir .\models\gru_synth_v2 --epochs 4 --batch_size 8192 --hist_drop 0.1 --selfloop_drop 0.3 --alpha 0.5 --prior_debias 0 --num_workers_train 2 --num_workers_eval 1 --amp
# 0.67左右
