"""P5d3c10 attention-collapse diagnostic (v2), model-driven.

The write path is
    att = softmax(Qt Kt^T * s)        # token attention
    tok = att @ Vt                    # [B, T, ds]
    A   = softmax(Q_slot tok^T * s)   # slot attention
    S0  = A @ tok                     # [B, slots, ds]
If `att` is near-uniform, tok_t is the same vector for every t, so S0_n = mean(tok) for
every n and rank(S0) = 1 no matter how wide wq_t/wk_t is.  This reads the stats stored by
SeaCell.write (sod_layer.py) for a fresh seed-0 init, over several variants.

usage:  python p5d3c10_attndiag.py [--variants baseline,A,B,C]
"""
from __future__ import annotations

import copy
import json
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\SeaCoT\scripts")
from sod_v1_config import get_config      # noqa: E402
from sod_layer import SODModel            # noqa: E402

VARIANTS = {
    "baseline": dict(write_hidden=0, attn_temp=0.0, note="P3b single-layer 384->64, 1/sqrt(ds)"),
    "A": dict(write_hidden=128, attn_temp=0.0, note="P5d3c10 方案A: 384->128->64, 1/sqrt(ds)"),
    "B": dict(write_hidden=128, attn_temp=0.0, d_state=128, note="方案B: d_state 128, 384->128->128"),
    "C": dict(write_hidden=128, attn_temp=0.07, note="方案C: 方案A + cosine attention tau=0.07"),
}


def rank1(matrix):
    s = np.linalg.svd(np.asarray(matrix, dtype=np.float64), compute_uv=False)
    if s[0] <= 0:
        return 0, [0.0]
    return int((s > 0.01 * s[0]).sum()), [round(float(x / s[0]), 4) for x in s[:6]]


def analyse(name, spec, ids, labels):
    cfg = copy.deepcopy(get_config("0.25oc"))
    cfg.vocab_size = 108
    cfg.write_hidden = spec.get("write_hidden", 0)
    cfg.attn_temp = spec.get("attn_temp", 0.0)
    if spec.get("d_state"):
        cfg.d_state = spec["d_state"]
    torch.manual_seed(0)
    m = SODModel(cfg).cuda()
    m.eval()
    for c in m.sea_cells:
        c.diag = True
    with torch.no_grad():
        m(ids, labels)
    cell = m.sea_cells[0]
    sv = cell._saved
    tok = sv["tok"]
    tok = (tok[0] if tok.dim() == 3 else tok).float().cpu().numpy()
    S0 = sv["states"][0][0].float().cpu().numpy()
    T = int(tok.shape[0])
    lnT = float(np.log(T))
    rk_tok, sv_tok = rank1(tok)
    rk_s0, sv_s0 = rank1(S0)
    tokn = tok / (np.linalg.norm(tok, axis=1, keepdims=True) + 1e-12)
    tok_cos = float((tokn @ tokn.T).sum() - T) / (T * (T - 1))
    return {
        "variant": name,
        "note": spec.get("note", ""),
        "d_state": cfg.d_state, "write_hidden": cfg.write_hidden, "attn_temp": cfg.attn_temp,
        "params_M": round(sum(p.numel() for p in m.parameters()) / 1e6, 2),
        "T": T,
        "token_attn": {"logit_std": round(sv["logit_tok_std"], 5),
                       "entropy_over_lnT": round(sv["att_tok_ent"] / lnT, 4),
                       "max_weight": round(sv["att_tok_max"], 4)},
        "slot_attn": {"logit_std": round(sv["logit_slot_std"], 5),
                      "entropy_over_lnT": round(sv["A_write_ent"] / lnT, 4),
                      "max_weight": round(sv["A_write_max"], 4),
                      "q_bias_ratio": round(sv["q_bias_ratio"], 4)},
        "tok": {"rank_gt_1pct": rk_tok, "sv_top6": sv_tok,
                "pairwise_cos_over_tokens": round(tok_cos, 4)},
        "S0": {"rank_gt_1pct": rk_s0, "sv_top6": sv_s0},
        "VERDICT_rank_s0_ge2": bool(rk_s0 >= 2),
        "VERDICT_sigma2_over_1": round(sv_s0[1] if len(sv_s0) > 1 else 0.0, 4),
    }


def main():
    want = sys.argv[1].split(",") if len(sys.argv) > 1 else list(VARIANTS)
    torch.manual_seed(0)
    ids = torch.randint(0, 108, (1, 96)).cuda()
    labels = ids.clone()
    labels[:, :10] = -100
    out = {"note": "one sample, T=96, sea cell 0 (layer 2), fresh seed-0 init, eval mode",
           "runs": [analyse(k, VARIANTS[k], ids, labels) for k in want]}
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
