#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json, argparse
from pathlib import Path


def load_summary(run_dir):
    p = Path(run_dir) / "fqe_summary.json"
    if not p.exists(): return None
    return json.load(open(p, "r", encoding="utf-8"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="list of run dirs")
    args = ap.parse_args()
    for r in args.runs:
        s = load_summary(r)
        if s:
            print(f"{Path(r).name}: CBR={s['CBR_mean']:.4f}  VR_step={s['VR_step_mean']:.4f}  n={s['n_episodes']}")
        else:
            print(f"{r}: summary not found")
# A组 CMDP+CSKG + CQL+Lagrange
# python cmdp\train_offline_cql.py --cfg cmdp\configs\with_cskg.yaml
# python cmdp\fqe_eval.py --cfg cmdp\configs\with_cskg.yaml --run_dir cmdp\runs\A_cmdp_cskg_cql

# B组 纯 CMDP + CQL+Lagrange
# python cmdp\train_offline_cql.py --cfg cmdp\configs\no_cskg.yaml
# python cmdp\fqe_eval.py --cfg cmdp\configs\no_cskg.yaml --run_dir cmdp\runs\B_cmdp_only_cql

# 并列汇总
# python cmdp\summarize.py --runs cmdp\runs\A_cmdp_cskg_cql cmdp\runs\B_cmdp_only_cql

# 调参建议
# alpha_cql 越大越“保守”，能有效抑制出分布动作的过高 Q；若训练不稳先降到 0.5 试试
# cost.limit 建议和你 allowlist 的 op + risk 尺度对齐；当 λ 长期飙升，说明上限过严或策略空间（被硬掩码限制后）难以满足
