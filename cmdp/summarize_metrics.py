#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import csv
import math
from collections import defaultdict, OrderedDict
from pathlib import Path

import matplotlib.pyplot as plt


def read_merged(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            rr = {k: (float(v) if v.replace('.', '', 1).isdigit() else v) for k, v in r.items()}
            rows.append(rr)
    return rows


def ema(seq, alpha):
    if alpha <= 0: return seq
    out = [];
    m = None
    for v in seq:
        m = v if m is None else alpha * v + (1 - alpha) * m
        out.append(m)
    return out


def summarize(rows, cost_limit=0.65, start_epoch=20, viol_thres=1e-9):
    by_run = defaultdict(list)
    for r in rows: by_run[r["run"]].append(r)
    for k in by_run: by_run[k] = sorted(by_run[k], key=lambda x: x["epoch"])

    table = []
    for name, rs in by_run.items():
        n = len(rs)
        # per-epoch values
        ep = [int(r["epoch"]) for r in rs]
        ratio = [float(r["cost_benefit_ratio"]) for r in rs]
        pv = [float(r["policy_violation_rate"]) for r in rs]
        cps = [float(r["cost_sum"]) / float(r["n_steps"]) for r in rs]

        # masks
        tail = [i for i, e in enumerate(ep) if e >= start_epoch]
        feas = [i for i in range(n) if pv[i] <= viol_thres and cps[i] <= cost_limit]

        def avg(idxs, arr):
            if not idxs: return float("nan")
            s = sum(arr[i] for i in idxs);
            return s / len(idxs)

        def std(idxs, arr):
            if not idxs: return float("nan")
            m = avg(idxs, arr)
            v = sum((arr[i] - m) ** 2 for i in idxs) / len(idxs)
            return math.sqrt(v)

        tail_avg = avg(tail, ratio)
        tail_std = std(tail, ratio)
        feas_avg = avg(feas, ratio)
        feas_rate = len(feas) / n if n > 0 else float("nan")
        ttc = min([ep[i] for i in feas], default=None)
        over_mean = avg(range(n), [max(0.0, cps[i] - cost_limit) for i in range(n)])

        table.append(OrderedDict([
            ("run", name),
            ("last_epoch", ep[-1]),
            ("ratio_last", ratio[-1]),
            ("ratio_tail_avg", tail_avg),
            ("ratio_tail_std", tail_std),
            ("ratio_feasible_avg", feas_avg),
            ("feasible_rate", feas_rate),
            ("time_to_feasible", ttc if ttc is not None else -1),
            ("cost_overlimit_mean", over_mean),
        ]))
    return table, by_run


def write_md(table, out_md, start_epoch, cost_limit, viol_thres):
    lines = []
    lines.append(f"# Offline Evaluation (E≥{start_epoch}, cost_limit={cost_limit}, viol≤{viol_thres})\n")
    lines.append(
        "| Run | Last | Ratio(last) | Ratio(avg E≥{0}) | Std(E≥{0}) | Ratio(avg feasible) | Feasible% | First Feasible | Mean Overlimit |".format(
            start_epoch))
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in table:
        lines.append(
            "| {run} | {last_epoch:.0f} | {ratio_last:.3f} | {ratio_tail_avg:.3f} | {ratio_tail_std:.3f} | {ratio_feasible_avg:.3f} | {feasible_rate:.1%} | {time_to_feasible} | {cost_overlimit_mean:.3f} |".format(
                **r))
    Path(out_md).write_text("\n".join(lines), encoding="utf-8")


def plot_ratio_with_avgs(by_run, out_png, start_epoch=20, ema_alpha=0.2):
    plt.figure()
    for name, rs in by_run.items():
        ep = [int(r["epoch"]) for r in rs]
        rt = [float(r["cost_benefit_ratio"]) for r in rs]
        plt.plot(ep, ema(rt, ema_alpha), label=name)

        # tail 平均线
        tail_idx = [i for i, e in enumerate(ep) if e >= start_epoch]
        if tail_idx:
            avg = sum(rt[i] for i in tail_idx) / len(tail_idx)
            plt.axhline(avg, linestyle="--", linewidth=1.2, label=f"{name} avg≥{start_epoch} ({avg:.3f})")

    plt.xlabel("Epoch");
    plt.ylabel("Cost-Benefit Ratio")
    plt.title("Cost-Benefit Ratio (EMA) with Tail Averages")
    plt.legend();
    plt.tight_layout();
    plt.savefig(out_png, dpi=220);
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--start_epoch", type=int, default=20)
    ap.add_argument("--cost_limit", type=float, default=0.65)
    ap.add_argument("--viol_thres", type=float, default=1e-9)
    ap.add_argument("--ema", type=float, default=0.2)
    args = ap.parse_args()

    outdir = Path(args.outdir);
    outdir.mkdir(parents=True, exist_ok=True)
    rows = read_merged(args.merged)
    table, by_run = summarize(rows, cost_limit=args.cost_limit, start_epoch=args.start_epoch,
                              viol_thres=args.viol_thres)

    write_md(table, out_md=outdir / "summary.md",
             start_epoch=args.start_epoch, cost_limit=args.cost_limit, viol_thres=args.viol_thres)
    plot_ratio_with_avgs(by_run, out_png=outdir / "ratio_with_avgs.png",
                         start_epoch=args.start_epoch, ema_alpha=args.ema)

    print("[OK] wrote:", outdir / "summary.md", "and", outdir / "ratio_with_avgs.png")


if __name__ == "__main__":
    main()
# python .\cmdp\summarize_metrics.py --merged .\cmdp\plots\NoKG_vs_HardKG_vs_SoftHardKG\results_merged.csv --outdir .\cmdp\plots\NoKG_vs_HardKG_vs_SoftHardKG --start_epoch 20 --cost_limit 0.65 --viol_thres 1e-9 --ema 0.2