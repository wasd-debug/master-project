#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import os, re, json, yaml, argparse, glob
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import matplotlib.pyplot as plt


def _canonicalize_runs(runs):
    """
    runs: list[(name, Path)]
    返回:
      canon_by_dir: {abs_dir: canonical_name}  # 同一训练目录只保留第一个名字
      dir_by_name: {name: abs_dir}
    """
    canon_by_dir = {}
    dir_by_name = {}
    for name, rd in runs:
        key = str(Path(rd).resolve())
        dir_by_name[name] = key
        if key not in canon_by_dir:
            canon_by_dir[key] = name  # 第一个出现者做“代表”
    return canon_by_dir, dir_by_name


def _dedup_series(series, tol=1e-9):
    """
    series: list[(xs, ys, label)]
    去掉数值完全重合（容差 tol）的曲线；只保留第一条，其余丢弃。
    """
    kept = []
    for xs, ys, label in series:
        dup = False
        for xs0, ys0, _ in kept:
            if len(ys) == len(ys0) and all(abs(a - b) <= tol for a, b in zip(ys, ys0)):
                dup = True
                break
        if not dup:
            kept.append((xs, ys, label))
    return kept


# ---------------- EMA ----------------
def ema(values, alpha: float):
    """Exponential Moving Average; alpha in (0,1]. alpha=0 -> no smoothing."""
    if alpha <= 0 or len(values) == 0:
        return values
    out = []
    m = None
    for v in values:
        m = v if m is None else alpha * v + (1 - alpha) * m
        out.append(m)
    return out


# ---------- Policy ----------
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


# ---------- IO ----------
def load_jsonl(p):
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_vocab(run_dir: Path):
    vocab = json.load(open(run_dir / "vocab.json", "r", encoding="utf-8"))
    tid_itos, plat_itos, seg_itos, act_itos = vocab["tid_itos"], vocab["plat_itos"], vocab["seg_itos"], vocab[
        "act_itos"]
    tid_stoi = {s: i for i, s in enumerate(tid_itos)}
    plat_stoi = {s: i for i, s in enumerate(plat_itos)}
    seg_stoi = {s: i for i, s in enumerate(seg_itos)}
    act_stoi = {s: i for i, s in enumerate(act_itos)}
    return (tid_itos, plat_itos, seg_itos, act_itos), (tid_stoi, plat_stoi, seg_stoi, act_stoi)


def load_mask(path):
    if not path or not os.path.exists(path): return {}, False
    m = json.load(open(path, "r", encoding="utf-8"))
    return {k: list(v) for k, v in m.items()}, True


def load_soft_prior(path):
    if not path or not os.path.exists(path): return {}, False
    sp = json.load(open(path, "r", encoding="utf-8"))
    return {tid: {a: float(p) for a, p in d.items()} for tid, d in sp.items()}, True


def load_costs(catalog_yaml):
    if not catalog_yaml or not os.path.exists(catalog_yaml): return {}
    cat = yaml.safe_load(open(catalog_yaml, "r", encoding="utf-8"))
    costs = {}
    for a in cat.get("actions", []):
        # cost: {op, risk}
        op = float(a.get("cost", {}).get("op", 0.0))
        risk = float(a.get("cost", {}).get("risk", 0.0))
        costs[a["id"]] = op + risk
    return costs


def masked_logits(logits, tid, allow_map, act_stoi):
    if not allow_map: return logits
    allow = allow_map.get(tid, None)
    if not allow: return logits
    idxs = [act_stoi[a] for a in allow if a in act_stoi]
    if not idxs: return logits
    mask = torch.full_like(logits, float("-inf"))
    mask[idxs] = 0.0
    return logits + mask


def list_epochs(run_dir: Path, max_epochs: int = 0):
    pats = glob.glob(str(run_dir / "policy_ep*.pt"))
    ep_nums = []
    for p in pats:
        m = re.search(r"policy_ep(\d+)\.pt$", p)
        if m: ep_nums.append(int(m.group(1)))
    ep_nums = sorted(set(ep_nums))
    if max_epochs and len(ep_nums) > 0:
        ep_nums = [e for e in ep_nums if e <= max_epochs]
    return ep_nums


def read_train_log(run_dir: Path):
    log_path = run_dir / "train_log.csv"
    rows = []
    if not os.path.exists(log_path):
        return rows
    with open(log_path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 2: continue
            rec = dict(zip(header, parts))
            for k in ["epoch", "loss_ce", "loss_cql", "loss_kl", "cost", "lambda"]:
                if k in rec:
                    try:
                        rec[k] = float(rec[k])
                    except:
                        pass
            rows.append(rec)
    return rows


# ---------- Prior helper ----------
def build_prior_vec(tid: str, act_itos, act_stoi, allow_map, soft_prior, device="cpu", eps=1e-6, uniform_fallback=True):
    """
    基于允许集 + 软先验构造 q(a|s)，只在允许集上分布并归一；缺失回退到允许集均匀/全均匀。
    """
    A = len(act_itos)
    q = torch.full((A,), eps, dtype=torch.float32, device=device)

    allow = allow_map.get(tid, None) if allow_map else None
    sp = soft_prior.get(tid, {}) if soft_prior else {}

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


# ---------- Eval one run/epoch ----------
def eval_one_epoch(run_name, run_dir: Path, epoch: int, test_path: str,
                   hard_mask_path: str, soft_prior_path: str, catalog_yaml: str,
                   mask_for_decision: bool,
                   soft_mask_for_decision: bool = False, eta_soft: float = 0.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (tid_itos, plat_itos, seg_itos, act_itos), (tid_stoi, plat_stoi, seg_stoi, act_stoi) = load_vocab(run_dir)

    n_tid, n_plat, n_seg, n_act = len(tid_itos), len(plat_itos), len(seg_itos), len(act_itos)
    policy = PolicyNet(n_tid, n_plat, n_seg, n_act, hidden=128).to(device)
    ckpt = torch.load(run_dir / f"policy_ep{epoch}.pt", map_location=device)
    policy.load_state_dict(ckpt["state_dict"]);
    policy.eval()

    allow_map, hard_used = load_mask(hard_mask_path)
    soft_prior, sp_used = load_soft_prior(soft_prior_path)
    costs = load_costs(catalog_yaml)
    rows = load_jsonl(test_path)

    n = 0
    policy_violations = 0
    dataset_violations = 0
    sum_cost = 0.0
    sum_benefit = 0.0

    with torch.no_grad():
        for r in rows:
            s = r["s"]
            T = torch.tensor([tid_stoi[s["tid"]]], dtype=torch.long, device=device)
            P = torch.tensor([plat_stoi.get(s.get("platform", "linux"), 0)], dtype=torch.long, device=device)
            G = torch.tensor([seg_stoi.get(s.get("seg", "dmz"), 0)], dtype=torch.long, device=device)
            D = torch.tensor([[float(s.get("depth", 0))]], dtype=torch.float32, device=device)

            logits = policy(T, P, G, D).squeeze(0)  # [A]

            # ---- 决策期：硬掩码 ----
            logits_dec = masked_logits(logits.clone(), s["tid"], allow_map, act_stoi) \
                if (mask_for_decision and allow_map) else logits

            # ---- 决策期：软掩码（logit 偏置）----
            if soft_mask_for_decision and sp_used:
                q_vec = build_prior_vec(
                    tid=s["tid"], act_itos=act_itos, act_stoi=act_stoi,
                    allow_map=allow_map if allow_map else {}, soft_prior=soft_prior,
                    device=logits_dec.device, eps=1e-6, uniform_fallback=True
                )
                logits_dec = logits_dec + float(eta_soft) * torch.log(q_vec + 1e-8)

            # 选动作
            a_idx = int(torch.argmax(logits_dec).item())
            a_id = act_itos[a_idx]

            # 统计违例（策略/数据）
            if allow_map:
                allow = allow_map.get(s["tid"], [])
                if allow and (a_id not in allow):
                    policy_violations += 1
                gt = r["a"]
                if allow and (gt not in allow):
                    dataset_violations += 1

            # 成本与收益
            sum_cost += float(costs.get(a_id, 0.0))
            if sp_used and (s["tid"] in soft_prior) and (a_id in soft_prior[s["tid"]]):
                sum_benefit += float(soft_prior[s["tid"]][a_id])
            else:
                sum_benefit += 1.0
            n += 1

    ratio = (sum_benefit / max(1e-8, sum_cost)) if sum_cost > 0 else float('inf')
    pv_rate = policy_violations / max(1, n)
    dv_rate = dataset_violations / max(1, n)

    return {
        "run": run_name,
        "epoch": epoch,
        "n_steps": n,
        "policy_violation_rate": pv_rate,
        "dataset_violation_rate": dv_rate,
        "benefit_sum": sum_benefit,
        "cost_sum": sum_cost,
        "cost_benefit_ratio": ratio,
        "hard_mask_used": hard_used,
        "soft_prior_used": sp_used,
        "decision_mask_applied": bool(mask_for_decision),
        "soft_decision_bias_applied": bool(soft_mask_for_decision),
        "eta_soft": float(eta_soft) if soft_mask_for_decision else 0.0
    }


# ---------- CSV & PLOTS ----------
def save_csv(rows, path):
    if not rows: return
    keys = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            vals = []
            for k in keys:
                v = r.get(k, "")
                if isinstance(v, float):
                    vals.append(f"{v:.6f}")
                else:
                    vals.append(str(v))
            f.write(",".join(vals) + "\n")


def plot_ratio(all_rows, out_png, alpha):
    plt.figure()
    runs = sorted(set(r["run"] for r in all_rows))
    for name in runs:
        rows = sorted([r for r in all_rows if r["run"] == name], key=lambda x: x["epoch"])
        xs = [r["epoch"] for r in rows]
        ys = [r["cost_benefit_ratio"] for r in rows]
        ys = ema(ys, alpha)
        plt.plot(xs, ys, label=name)
    plt.xlabel("Epoch");
    plt.ylabel("Cost-Benefit Ratio")
    plt.title("Cost-Benefit Ratio over Epochs (EMA)")
    plt.legend();
    plt.tight_layout()
    plt.savefig(out_png, dpi=200);
    plt.close()


def plot_violations(all_rows, out_png, alpha):
    # 收集三类曲线：每个 name 各两条（policy / dataset）
    policy_series = []
    dataset_series = []

    runs = sorted(set(r["run"] for r in all_rows))
    for name in runs:
        rows = sorted([r for r in all_rows if r["run"] == name], key=lambda x: x["epoch"])
        xs = [r["epoch"] for r in rows]
        pv = ema([r["policy_violation_rate"] for r in rows], alpha)
        dv = ema([r["dataset_violation_rate"] for r in rows], alpha)
        policy_series.append((xs, pv, f"{name} policy"))
        dataset_series.append((xs, dv, f"{name} dataset"))

    # 去重（相同序列只画一次）
    policy_series = _dedup_series(policy_series, tol=1e-9)
    dataset_series = _dedup_series(dataset_series, tol=1e-9)

    # 画图
    import matplotlib.pyplot as plt
    plt.figure()
    for xs, ys, label in policy_series:
        plt.plot(xs, ys, label=label)
    for xs, ys, label in dataset_series:
        plt.plot(xs, ys, linestyle="--", label=label)

    plt.xlabel("Epoch")
    plt.ylabel("Violation Rate")
    plt.title("Violation Rates over Epochs (EMA)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()



def plot_train_losses(train_logs_by_run, out_png, alpha):
    plt.figure()
    for name, rows in train_logs_by_run.items():
        rows = sorted(rows, key=lambda x: x.get("epoch", 0))
        xs = [r.get("epoch", 0) for r in rows]
        ce = [r.get("loss_ce", None) for r in rows]
        cql = [r.get("loss_cql", None) for r in rows]
        kl = [r.get("loss_kl", None) for r in rows]

        def _clean(vs):
            return [float(v) if v is not None else None for v in vs]

        ce, cql, kl = _clean(ce), _clean(cql), _clean(kl)

        ce_cql_same = False
        if all(v is not None for v in ce) and all(v is not None for v in cql):
            max_diff = max(abs(a - b) for a, b in zip(ce, cql))
            ce_cql_same = (max_diff < 1e-4)

        if ce_cql_same:
            y = ema(cql, alpha)
            plt.plot(xs, y, label=f"{name} CE/CQL")
        else:
            if all(v is not None for v in ce):
                plt.plot(xs, ema(ce, alpha), label=f"{name} CE")
            if all(v is not None for v in cql):
                plt.plot(xs, ema(cql, alpha), label=f"{name} CQL")

        kl_vals = [v for v in kl if v is not None]
        if kl_vals and max(abs(v) for v in kl_vals) > 1e-9:
            plt.plot(xs, ema(kl, alpha), label=f"{name} KL")

    plt.xlabel("Epoch");
    plt.ylabel("Loss")
    plt.title("Training Losses over Epochs (EMA)")
    plt.legend();
    plt.tight_layout()
    plt.savefig(out_png, dpi=200);
    plt.close()


def plot_cost_lambda(train_logs_by_run, out_png, alpha):
    plt.figure()
    for name, rows in train_logs_by_run.items():
        rows = sorted(rows, key=lambda x: x.get("epoch", 0))
        xs = [r.get("epoch", 0) for r in rows]
        cost = [r.get("cost", None) for r in rows]
        lam = [r.get("lambda", None) for r in rows]
        if any(v is not None for v in cost):
            ys = [float(v) if v is not None else None for v in cost]
            plt.plot(xs, ema(ys, alpha), label=f"{name} E[cost]")
        if any(v is not None for v in lam):
            ys = [float(v) if v is not None else None for v in lam]
            plt.plot(xs, ema(ys, alpha), label=f"{name} lambda")
    plt.xlabel("Epoch");
    plt.ylabel("Value")
    plt.title("Training Expected Cost and Lambda (EMA)")
    plt.legend();
    plt.tight_layout()
    plt.savefig(out_png, dpi=200);
    plt.close()


def write_md_report(all_rows, out_md):
    by_run = defaultdict(list)
    for r in all_rows:
        by_run[r["run"]].append(r)
    lines = []
    lines.append("# Evaluation Summary\n")
    lines.append("| Run | Last Epoch | Ratio | Policy Viol. | Dataset Viol. | Hard Mask | Soft Bias | η |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, rows in by_run.items():
        rows = sorted(rows, key=lambda x: x["epoch"])
        last = rows[-1]
        lines.append(
            f"| {name} | {last['epoch']} | {last['cost_benefit_ratio']:.3f} | "
            f"{last['policy_violation_rate']:.3f} | {last['dataset_violation_rate']:.3f} | "
            f"{'Yes' if last['decision_mask_applied'] else 'No'} | "
            f"{'Yes' if last.get('soft_decision_bias_applied', False) else 'No'} | "
            f"{last.get('eta_soft', 0.0):.2f} |"
        )
    if len(by_run) == 2:
        names = list(by_run.keys())
        a = sorted(by_run[names[0]], key=lambda x: x["epoch"])[-1]
        b = sorted(by_run[names[1]], key=lambda x: x["epoch"])[-1]
        rel = (a["cost_benefit_ratio"] - b["cost_benefit_ratio"]) / max(1e-8, b["cost_benefit_ratio"])
        lines.append(f"\n**Relative improvement in ratio ({a['run']} vs {b['run']}): {rel * 100:.2f}%**\n")
    Path(out_md).write_text("\n".join(lines), encoding="utf-8")


# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--run", action="append", required=True,
                    help="格式 name=run_dir，可重复多次。例如 CQL_with_CSKG=cmdp/runs/CQL_with_CSKG")
    ap.add_argument("--hard_mask", default="")
    ap.add_argument("--soft_prior", default="")
    ap.add_argument("--catalog", default="cskg_overlay_pkg/configs/actions_catalog.yaml")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--max_epochs", type=int, default=0)
    ap.add_argument("--mask_for_decision_runs", default="",
                    help="逗号分隔的 run 名集合；这些 run 在决策时应用硬掩码")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="EMA 平滑系数 α∈[0,1]；0 表示不平滑。推荐 0.1~0.3")
    ap.add_argument("--soft_mask_for_decision_runs", default="",
                    help="逗号分隔 run 名；这些 run 在决策时按 soft prior 做 logit 偏置")
    ap.add_argument("--eta_soft", type=float, default=0.5,
                    help="软掩码强度 η，logits += η * log q(a|s)")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    runs = []
    for r in args.run:
        if "=" not in r:
            raise ValueError("--run 需要 name=dir 形式")
        name, d = r.split("=", 1)
        runs.append((name.strip(), Path(d.strip())))
    mask_names = set([s.strip() for s in args.mask_for_decision_runs.split(",") if s.strip()])
    soft_mask_names = set([s.strip() for s in args.soft_mask_for_decision_runs.split(",") if s.strip()])

    canon_by_dir, dir_by_name = _canonicalize_runs(runs)

    # 训练日志：同一训练目录只画一次（避免 HardKG / Soft+HardKG 重复）
    train_logs_by_run = {}
    for name, rd in runs:
        abs_key = str(Path(rd).resolve())
        if canon_by_dir[abs_key] == name:  # 仅代表名保留
            train_logs_by_run[name] = read_train_log(rd)

    # 逐 epoch 评测
    all_rows = []
    for name, rd in runs:
        epochs = list_epochs(rd, max_epochs=args.max_epochs)
        if not epochs:
            raise RuntimeError(f"{name}: 在 {rd} 下未找到 policy_ep*.pt")
        per_run = []
        for ep in epochs:
            row = eval_one_epoch(
                run_name=name, run_dir=rd, epoch=ep, test_path=args.test,
                hard_mask_path=args.hard_mask, soft_prior_path=args.soft_prior, catalog_yaml=args.catalog,
                mask_for_decision=(name in mask_names),
                soft_mask_for_decision=(name in soft_mask_names),
                eta_soft=args.eta_soft
            )
            per_run.append(row);
            all_rows.append(row)
        save_csv(per_run, outdir / f"results_{name}.csv")

    save_csv(all_rows, outdir / "results_merged.csv")

    # 画图（EMA）
    plot_ratio(all_rows, outdir / "ratio_curve.png", args.ema)
    plot_violations(all_rows, outdir / "violation_curves.png", args.ema)
    plot_train_losses(train_logs_by_run, outdir / "train_losses.png", args.ema)
    plot_cost_lambda(train_logs_by_run, outdir / "cost_lambda.png", args.ema)

    # 摘要
    write_md_report(all_rows, outdir / "report.md")
    print(f"[OK] wrote CSV & plots to: {outdir} (EMA alpha={args.ema})")


if __name__ == "__main__":
    main()

# python cmdp\eval_curve.py --test cmdp\dataset\C_synth\test.jsonl
# --run NoKG=cmdp\runs\CQL_no_CSKG --run HardKG=cmdp\runs\CQL_with_CSKG
# --run SoftPlusHardKG=cmdp\runs\CQL_with_CSKG --hard_mask cskg_overlay_pkg\configs\next_mask_unigram.json
# --soft_prior cskg_overlay_pkg\configs\next_soft_prior.json --catalog cskg_overlay_pkg\configs\actions_catalog.yaml
# --mask_for_decision_runs HardKG,SoftPlusHardKG --soft_mask_for_decision_runs SoftPlusHardKG
# --eta_soft 0.5 --max_epochs 100 --ema 0.2 --outdir cmdp\plots\NoKG_vs_HardKG_vs_SoftHardKG
