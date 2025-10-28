import json
import torch
from pathlib import Path

# 载入你训练时保存的词表和 CSKG
vocab = json.loads(Path(r"..\models\next_ttp_baseline\vocab.json").read_text(encoding="utf-8"))
stoi, itos = vocab["stoi"], vocab["itos"]
cskg = json.loads(Path(r"..\data\uem\cskg_masks.json").read_text(encoding="utf-8"))
am = {k.strip().upper(): [t.strip().upper() for t in v] for k, v in cskg["action_mask"].items()}


def mask_vec(last_tok, soft=None, always_include_target=False, target_id=None):
    C = len(itos)
    last = last_tok.strip().upper()
    allow = am.get(last, None)
    if soft is None:
        m = torch.full((C,), float("-inf"))
    else:
        m = torch.full((C,), float(soft))
    if not allow:
        m[:] = 0.0
    else:
        for t in allow:
            m[stoi.get(t, 1)] = 0.0
    if always_include_target and target_id is not None:
        m[target_id] = 0.0
    return m


for last in ["T1498", "T1110", "T1046", "T1071"]:
    m = mask_vec(last, soft=None, always_include_target=True, target_id=stoi.get(last, 1))
    print(last, "min=", torch.min(m).item(), "max=", torch.max(m).item(),
          "| neg=", int((m < 0).sum().item()), " inf=", int((~torch.isfinite(m)).sum().item()))
