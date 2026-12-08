"""P5d3c10 write-path diagnostic: why is rank(S0) stuck at 1?

Measures, on a fresh seed-0 model (write_hidden per argv):
  A. per-parameter grad norms on the write path for 4 loss variants
     (CE only / +L_write / +L_contrast / full), with and without grad checkpointing
  B. the geometry of the write: slot-attention logits std, pairwise ||A_n - A_m||,
     entropy / ln T, max weight, ||q_slot|| / ||w_bias(H.mean)||
  C. S0 as a matrix: whether the 4 slots are the same vector (spectrum), and whether
     S0 ~ mean(tok) (cos(S0_n, mean(tok)) per slot)
No training. Read-only on scripts/, writes nothing.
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


def write_params(cell):
    out = {}
    for name, p in cell.named_parameters():
        if name.split(".")[0] in ("wq_t", "wk_t", "wv_t", "q_slot", "w_bias"):
            out[name] = p
    return out


def build(write_hidden, grad_checkpoint=True, seed=0):
    cfg = copy.deepcopy(get_config("0.25oc"))
    cfg.vocab_size = 108
    cfg.write_hidden = write_hidden
    cfg.grad_checkpoint = grad_checkpoint
    torch.manual_seed(seed)
    m = SODModel(cfg).cuda()
    m.train()
    return m, cfg


def grads_after(model, ids, labels, variant, queue):
    """variant: ce | ce_lw | ce_lc | full"""
    model.zero_grad(set_to_none=True)
    loss, _ = model(ids, labels)
    lw, ent, div = model.sea_losses()
    lc = torch.zeros((), device="cuda")
    cell = model.sea_cells[0]
    st = cell._saved["states"]
    v0 = st[0][0].float().mean(0)
    v8 = st[-1][0].float().mean(0)
    v0 = v0 / (v0.norm() + 1e-12)
    v8 = v8 / (v8.norm() + 1e-12)
    for q0, q8 in queue:
        tau, m = 0.1, 0.3
        lc = lc + tau * torch.nn.functional.softplus((v0 @ q0 - m) / tau)
        lc = lc + tau * torch.nn.functional.softplus((v8 @ q8 - m) / tau)
    if variant == "ce":
        total = loss
    elif variant == "ce_lw":
        total = loss + 0.5 * lw
    elif variant == "ce_lc":
        total = loss + 0.2 * lc
    else:
        total = loss + 0.5 * lw + 0.1 * (ent - 1.95) ** 2 + 0.1 * div + 0.2 * lc
    total.backward()
    return total


def main():
    write_hidden = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    ids = torch.randint(0, 108, (1, 48)).cuda()
    labels = ids.clone()
    labels[:, :10] = -100

    report = {"write_hidden": write_hidden}

    # ---------- B/C geometry on a fresh model ----------
    model, cfg = build(write_hidden)
    model.eval()
    for c in model.sea_cells:
        c.diag = True
    with torch.no_grad():
        model(ids, labels)
        cell = model.sea_cells[0]
        A = cell._saved["A_write"]                 # [1, slots, T]
        tok = cell._saved["tok"]                   # [1, T, ds]
        S0 = cell._saved["states"][0]              # [1, slots, ds]
        a = A[0]                                   # [slots, T]
        T = a.shape[-1]
        ent = (-(a.clamp_min(1e-12).log() * a).sum(-1))
        pair = [float((a[i] - a[j]).norm()) for i in range(a.shape[0]) for j in range(i + 1, a.shape[0])]
        s0 = S0[0].float().cpu().numpy()
        sv = np.linalg.svd(s0, compute_uv=False)
        tk = cell._saved["tok"]
        tk = tk[0] if tk.dim() == 3 else tk
        tokm = tk.float()
        tok_mean = tokm.mean(0)
        cos_to_mean = [round(float(torch.nn.functional.cosine_similarity(
                           S0[0][i].float(), tok_mean, dim=0)), 4) for i in range(s0.shape[0])]
        tok_sv = np.linalg.svd(tokm.cpu().numpy(), compute_uv=False)
        H_proxy = None
        report["geometry"] = {
            "T": int(T),
            "A_row_entropy": [round(float(x), 4) for x in ent],
            "ln_T": round(float(np.log(T)), 4),
            "A_entropy_over_lnT": round(float(ent.mean()) / float(np.log(T)), 4),
            "A_max_weight": round(float(a.max()), 4),
            "A_pairwise_L2": [round(x, 5) for x in pair],
            "S0_singular_normalised": [round(float(x / sv[0]), 4) for x in sv],
            "S0_rank_gt_1pct": int((sv > 0.01 * sv[0]).sum()),
            "cos_S0slot_to_mean_tok": [round(x, 4) for x in cos_to_mean],
            "tok_rank_gt_1pct": int((tok_sv > 0.01 * tok_sv[0]).sum()),
            "q_slot_norm": round(float(cell.q_slot.norm()), 4),
        }
        # w_bias output norm on this batch (needs H): recompute cheaply by hooking write input
        hs = []
        h = cell.register_forward_hook(lambda m, i, o: hs.append(i[0].detach()))
        model(ids, labels)
        h.remove()
        wb = cell.w_bias(hs[0].mean(dim=1))
        report["geometry"]["w_bias_out_norm"] = round(float(wb.norm()), 4)
        report["geometry"]["q_bias_ratio"] = round(float(cell.q_slot.norm() / wb.norm()), 4)

    # ---------- A. gradients ----------
    model.train()
    with torch.no_grad():
        model(ids, labels)
        st = model.sea_cells[0]._saved["states"]
        v0 = st[0][0].float().mean(0)
        v8 = st[-1][0].float().mean(0)
        v0 = (v0 / (v0.norm() + 1e-12)).detach()
        v8 = (v8 / (v8.norm() + 1e-12)).detach()
        # an anchor that mimics "another sample": perturb the direction
        q0 = torch.roll(v0, 7)
        q8 = torch.roll(v8, 7)
    queue = [(q0, q8)]
    grads = {}
    for gc in (True, False):
        m2, _ = build(write_hidden, grad_checkpoint=gc)
        cell = m2.sea_cells[0]
        wps = write_params(cell)
        row = {}
        for variant in ("ce", "ce_lw", "ce_lc", "full"):
            grads_after(m2, ids, labels, variant, queue)
            row[variant] = {k: (None if p.grad is None else float(p.grad.norm()))
                            for k, p in wps.items()}
        grads["grad_checkpoint=%s" % gc] = row
    report["grad_norms"] = grads

    # ---------- verdicts ----------
    g = grads["grad_checkpoint=True"]["full"]
    wv = g.get("wv_t.weight") or 1e-30
    report["ratios_vs_wv_t"] = {k: (None if v is None else round(v / wv, 6)) for k, v in g.items()}
    report["q_slot_grad_zero"] = (g.get("q_slot") or 0.0) == 0.0
    report["w_bias_grad_zero"] = (g.get("w_bias.weight") or 0.0) == 0.0
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
