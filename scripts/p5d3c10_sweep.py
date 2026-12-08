"""P5d3c10 init-geometry sweep: which write-side knobs make rank(S0) >= 2 at init?

Diagnosed fixed point (see p5d3c10_attndiag.py):
    token logits std ~0.005  -> att is numerically uniform -> tok_t is the same vector
    for every t -> tok is rank 1 -> S0_n = A_n @ tok = v for every slot n
    -> rank(S0) == 1 and sigma2/sigma1 == 0 EXACTLY, for any projection width.
    The slot softmax gradient is then exactly zero (all logits equal), so the model
    cannot leave the fixed point by itself.

This sweeps the two knobs that act on that fixed point, at init, with no training:
    attn_temp      : token-softmax temperature (cosine attention; 0 = legacy 1/sqrt(ds))
    attn_temp_slot : slot-softmax temperature (0 = same as attn_temp)
    q_slot_std     : per-slot query init std (0.02 leaves q_slot at ~16% of ||w_bias||,
                     i.e. all 4 query directions are nearly the same)
Metric is the gate's own: mean over samples of sigma2/sigma1 of the [slots, ds] S0 matrix.
"""
from __future__ import annotations

import copy
import itertools
import json
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\SeaCoT\scripts")
from sod_v1_config import get_config      # noqa: E402
from sod_layer import SODModel            # noqa: E402

N_PROBE = 6


def measure(ids_list, labels_list, write_hidden, attn_temp, attn_temp_slot, q_slot_std,
            q_slot_init="randn", w_bias_zero_init=False, wv_slot_write=False):
    cfg = copy.deepcopy(get_config("0.25oc"))
    cfg.vocab_size = 108
    cfg.write_hidden = write_hidden
    cfg.attn_temp = attn_temp
    cfg.attn_temp_slot = attn_temp_slot
    cfg.q_slot_std = q_slot_std
    cfg.q_slot_init = q_slot_init
    cfg.w_bias_zero_init = w_bias_zero_init
    cfg.wv_slot_write = wv_slot_write
    torch.manual_seed(0)
    m = SODModel(cfg).cuda()
    m.eval()
    for c in m.sea_cells:
        c.diag = True
    s21, rk, tokrk, tokcos, slotstd, tokent = [], [], [], [], [], []
    with torch.no_grad():
        for ids, labels in zip(ids_list, labels_list):
            m(ids, labels)
            c = m.sea_cells[0]
            S0 = c._saved["states"][0][0].float().cpu().numpy()
            tk = c._saved["tok"]
            tok = (tk[0] if tk.dim() == 3 else tk).float().cpu().numpy()
            s = np.linalg.svd(S0, compute_uv=False)
            s21.append(float(s[1] / s[0]) if len(s) > 1 and s[0] > 0 else 0.0)
            rk.append(int((s > 0.01 * s[0]).sum()))
            ts = np.linalg.svd(tok, compute_uv=False)
            tokrk.append(int((ts > 0.01 * ts[0]).sum()))
            tn = tok / (np.linalg.norm(tok, axis=1, keepdims=True) + 1e-12)
            T = tok.shape[0]
            tokcos.append(float((tn @ tn.T).sum() - T) / (T * (T - 1)))
            slotstd.append(c._saved["logit_slot_std"])
            tokent.append(c._saved["att_tok_ent"] / np.log(T))
    return {
        "write_hidden": write_hidden, "attn_temp": attn_temp,
        "attn_temp_slot": attn_temp_slot, "q_slot_std": q_slot_std,
        "q_slot_init": q_slot_init, "w_bias_zero_init": w_bias_zero_init,
        "wv_slot_write": wv_slot_write,
        "sigma2_over_1_mean": round(float(np.mean(s21)), 4),
        "sigma2_over_1_min": round(float(np.min(s21)), 4),
        "rank_S0_mean": round(float(np.mean(rk)), 2),
        "rank_tok_mean": round(float(np.mean(tokrk)), 2),
        "tok_pairwise_cos": round(float(np.mean(tokcos)), 4),
        "tok_ent_over_lnT": round(float(np.mean(tokent)), 4),
        "slot_logit_std": round(float(np.mean(slotstd)), 4),
        "PASS_GATE": bool(np.mean(rk) >= 2 and np.mean(s21) > 0.3),
    }


def main():
    torch.manual_seed(0)
    ids_list, labels_list = [], []
    for T in (48, 96, 160, 224, 300, 384):
        ids = torch.randint(0, 108, (1, T)).cuda()
        lb = ids.clone()
        lb[:, :min(10, T)] = -100
        ids_list.append(ids)
        labels_list.append(lb)

    # 方案D grid: slot-specific write values, at legacy and cosine-softened temperatures
    combos = []
    for wv in (True,):
        for t in (0.0, 0.07, 0.03):
            for q in (0.02, 0.3):
                combos.append(dict(write_hidden=128, attn_temp=t,
                                   attn_temp_slot=(0.0 if t == 0 else t),
                                   q_slot_std=q, wv_slot_write=wv))
    rows = [measure(ids_list, labels_list, **c) for c in combos]
    rows.sort(key=lambda r: (not r["PASS_GATE"], -r["sigma2_over_1_mean"]))
    out = {"note": "fresh seed-0 init, no training, mean over 6 sequence lengths; "
                   "write_hidden=128; gate = rank(S0)>=2 and sigma2/sigma1>0.3",
           "grid": rows}
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
