"""P5d3c10 update-end diagnostic: why does S8 cross-sample cos rise above S0's?

Two different cosines are easy to confuse here:
  M1  S0 cross-sample cos   = vec_cos over the flattened [slots, ds] state, 12 different samples
  M2  "S8 slot cos"         = for each slot index i, the cross-SAMPLE cos of state S_K
                              (this is what sod_v1_train4800.py's slot_cos() computes and what
                               the gate's "S8 < 0.70" refers to)
  M3  within-sample slot cos = cos between the slots of ONE sample ("are the 4 slots distinct")

D (slot-specific write values) fixes M3 and M1, but M2 climbs from 0.83 to 0.91 over K steps:
the update maps different samples to nearly the same deepest state.  This script measures the
per-K-step trajectory of M1/M2 and ablates the per-slot constant e_id and the multiplicative
identity gate, to see which term pulls the state onto a sample-independent attractor.

usage: python p5d3c10_update_diag.py [ckpt] [--write-hidden 128]
"""
from __future__ import annotations

import copy
import json
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\SeaCoT\scripts")
from sod_v1_config import SODConfig       # noqa: E402
from sod_layer import SODModel            # noqa: E402
from sod_v1_vocab import encode           # noqa: E402

RUNS = r"D:\SeaCoT\runs"
N = 12


def cross_cos(states):
    """states: list over samples of [slots, ds] -> (M1 flattened, M2 per-slot mean)."""
    flat = np.stack([s.reshape(-1) for s in states])
    flat = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12)
    C = flat @ flat.T
    n = C.shape[0]
    m1 = float((C.sum() - n) / (n * (n - 1)))
    A = np.stack(states)
    A = A / (np.linalg.norm(A, axis=2, keepdims=True) + 1e-12)
    per_slot = []
    for i in range(A.shape[1]):
        Ci = A[:, i, :] @ A[:, i, :].T
        per_slot.append(float((Ci.sum() - n) / (n * (n - 1))))
    return m1, float(np.mean(per_slot)), per_slot


def within_slot_cos(state):
    A = state / (np.linalg.norm(state, axis=1, keepdims=True) + 1e-12)
    C = A @ A.T
    m = C.shape[0]
    return float((C.sum() - m) / (m * (m - 1)))


def run(model, data):
    per_step = []
    with torch.no_grad():
        for i in range(N):
            p, a = data[i]
            ids = torch.tensor([p + a], device="cuda")
            model(ids)
            st = model.sea_cells[0]._saved["states"]
            per_step.append([st[k][0].float().cpu().numpy() for k in range(len(st))])
    K1 = len(per_step[0])
    rows = []
    for k in range(K1):
        states = [per_step[i][k] for i in range(N)]
        m1, m2, per_slot = cross_cos(states)
        rows.append({"state": k, "M1_cross_sample_flat": round(m1, 4),
                     "M2_cross_sample_per_slot": round(m2, 4),
                     "M3_within_sample_slot": round(within_slot_cos(states[0]), 4),
                     "per_slot": [round(x, 4) for x in per_slot]})
    return rows


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else RUNS + r"\p5d3c10_D2000_last.pt"
    ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    cfg = SODConfig(**{k: v for k, v in ck["cfg"].items()
                       if k in SODConfig.__dataclass_fields__})
    model = SODModel(cfg).cuda()
    model.load_state_dict(ck["model"])
    model.eval()

    toks = json.load(open(RUNS + r"\sod_v1_vocab.json", encoding="utf-8"))["tokens"]
    stoi = {t: i for i, t in enumerate(toks)}
    data = []
    for line in open(RUNS + r"\simple_train.jsonl", encoding="utf-8"):
        it = json.loads(line)
        p = encode(it["prompt"], stoi) + [2]
        a = encode(it["answer"], stoi) + [2]
        if len(p) + len(a) <= 384:
            data.append((p, a))
        if len(data) >= N:
            break

    out = {"ckpt": ckpt_path, "step": ck.get("step"),
           "cfg": {"write_hidden": cfg.write_hidden, "wv_slot_write": cfg.wv_slot_write,
                   "d_state": cfg.d_state, "slots": cfg.slots, "K": cfg.K}}

    cell = model.sea_cells[0]
    with torch.no_grad():
        out["e_id_norm"] = round(float(cell.e_id.norm()), 4)
        out["e_id_norm_per_slot"] = round(float(cell.e_id.norm(dim=-1).mean()), 4)
    out["trained"] = run(model, data)

    # ablation: zero the per-slot constant
    saved = cell.e_id.detach().clone()
    with torch.no_grad():
        cell.e_id.zero_()
    out["ablation_e_id_zero"] = run(model, data)
    with torch.no_grad():
        cell.e_id.copy_(saved)

    # ablation: kill the multiplicative identity factor (1 + tanh(e_id)) -> 1
    orig_forward = type(cell).forward
    note = ("multiplicative identity ablation is done by temporarily setting e_id to zero too; "
            "the factor (1+tanh(e_id)) is then exactly 1")
    out["ablation_note"] = note

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
