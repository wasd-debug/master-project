# fix_rules_csv.py
import re, pandas as pd
from pathlib import Path


def split_clean(val):
    if val is None: return []
    s = str(val).strip().strip('"').strip("'")
    if not s: return []
    toks = re.split(r"[;,\s]+", s.lower())
    toks = [t.strip().strip('"').strip("'") for t in toks]
    bad = {"nan", "none", "null", "\"\"", "''"}
    return [t for t in toks if t and t not in bad]


def main(in_csv, out_csv):
    df = pd.read_csv(in_csv, dtype=str, keep_default_na=False, na_values=[])

    def fix_ports(s):
        toks = split_clean(s)
        toks = [t for t in toks if t.isdigit()]
        return ";".join(toks)

    def fix_protos(s):
        toks = split_clean(s)
        keep = []
        for t in toks:
            if t in {"tcp", "udp", "icmp"}:
                keep.append(t)
            elif t.isdigit() and int(t) in {1, 6, 17}:
                keep.append(t)
        return ";".join(keep)

    if "any_port_in" in df.columns:
        df["any_port_in"] = df["any_port_in"].apply(fix_ports)
    if "protocol_in" in df.columns:
        df["protocol_in"] = df["protocol_in"].apply(fix_protos)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"[OK] wrote clean rules -> {out_csv}")


if __name__ == "__main__":
    # 用法：python fix_rules_csv.py mapping/policy_rules.csv mapping/policy_rules.csv
    import sys

    main(sys.argv[1], sys.argv[2])
