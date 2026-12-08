"""Decompose the cross-sample cos degeneration for P5d2c1 (diagnostic only).

For a given ckpt, compute mean pairwise cross-sample cos at S0/S4/S8 under:
  raw               : flattened [8x128] state (same definition as P5c1/P5d2b)
  ungated           : state / (1+tanh(e_id))  -> the post-RMSNorm state
  slotnorm          : each slot row normalised before flattening
  ungated_slotnorm  : both
Also dump the shared per-dimension scales that can create a common component
across samples: rmsnorm.weight, rmsnorm_s0.weight, (1+tanh(e_id)), and the
per-slot state norms at S8.

Usage: python scripts/p5d2c1_cosdiag.py [--n 120]
Output: runs/p5d2c1_cosdiag.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
CKPTS = [("p5c1_init", "ckpt_p5c1.pt"), ("p5d2b", "ckpt_p5d2b.pt"),
         ("p5d2c1", "ckpt_p5d2c1.pt")]


def cross_cos(rows):
    M = np.stack(rows)
    C = M @ M.T
    n = C.shape[0]
    return float((C.sum() - n) / (n * (n - 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = [json.loads(x) for x in open(os.path.join(DATA, "dev.jsonl"), encoding="utf-8")]

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    out = {}
    for tag, fn in CKPTS:
        p = os.path.join(RUNS, fn)
        if not os.path.exists(p):
            continue
        ck = torch.load(p, map_location="cuda")
        sq.sea.load_state_dict(ck["sea"], strict=False)
        cfg = ck.get("config", {})
        sq.set_update(write_mode=cfg.get("write_mode", "token_soft"),
                      update_mode=cfg.get("update_mode", "p5c1"),
                      use_rmsnorm=cfg.get("use_rmsnorm", True))
        sq.sea.qk_norm = bool(cfg.get("qk_norm", True))
        sq.sea.use_s0_norm = bool(cfg.get("use_s0_norm", True))
        sq.sea.eval()
        gate = (1.0 + torch.tanh(sq.sea.e_id)).float()          # [8,128]
        store = {k: {v: [] for v in ("raw", "ungated", "slotnorm", "ungated_slotnorm")}
                 for k in (0, 4, 8)}
        slot_norms = []
        with torch.no_grad():
            for it in dev[:args.n]:
                text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                               tokenize=False, add_generation_prompt=True)
                ids = torch.tensor([tok.encode(text, add_special_tokens=False)],
                                   device=sq.device)
                sq.disable_sea()
                sq.capture_hidden = True
                sq.forward(ids, attention_mask=torch.ones_like(ids))
                H = sq.captured_H
                sq.capture_hidden = False
                sq.captured_H = None
                Hf = H.float()
                mask = torch.ones(Hf.shape[:2], dtype=torch.bool, device=Hf.device)
                S0s = sq.sea.write_state(Hf, mask)
                _, _, states = sq.sea._recur(S0s, collect_states=True, n_steps=8)
                for k in (0, 4, 8):
                    S = states[k][0].float()                        # [8,128]
                    ung = S / gate
                    sn = S / (S.norm(dim=-1, keepdim=True) + 1e-12)
                    ugn = ung / (ung.norm(dim=-1, keepdim=True) + 1e-12)
                    for v, x in (("raw", S), ("ungated", ung),
                                 ("slotnorm", sn), ("ungated_slotnorm", ugn)):
                        f = x.reshape(-1)
                        store[k][v].append((f / (f.norm() + 1e-12)).cpu().numpy())
                    if k == 8:
                        slot_norms.append(S.norm(dim=-1).cpu().numpy())
        sn_mean = np.stack(slot_norms).mean(axis=0)
        svd = {}
        for k in (0, 4, 8):
            M = np.stack(store[k]["raw"])
            M = M - M.mean(axis=0, keepdims=True)
            s = np.linalg.svd(M, compute_uv=False)
            e = s ** 2
            svd["S%d" % k] = {"top1_share": round(float(e[0] / e.sum()), 4),
                              "eff_dim": round(float(e.sum() ** 2 / (e ** 2).sum()), 1)}
        out[tag] = {
            "checkpoint": fn, "n": min(args.n, len(dev)),
            "cross_sample_cos": {"S%d_%s" % (k, v): round(cross_cos(store[k][v]), 5)
                                 for k in (0, 4, 8) for v in store[k]},
            "svd": svd,
            "gamma": {
                "rmsnorm_w_std": round(float(sq.sea.rmsnorm.weight.std()), 5),
                "rmsnorm_w_absmax": round(float(sq.sea.rmsnorm.weight.abs().max()), 5),
                "rmsnorm_s0_w_std": round(float(sq.sea.rmsnorm_s0.weight.std()), 5),
                "rmsnorm_s0_w_absmax": round(float(sq.sea.rmsnorm_s0.weight.abs().max()), 5),
            },
            "gate": {"std": round(float(gate.std()), 5),
                     "absmax": round(float(gate.abs().max()), 5),
                     "min": round(float(gate.min()), 5)},
            "slot_norm_S8_mean": [round(float(x), 3) for x in sn_mean],
            "slot_norm_ratio_max_min": round(float(sn_mean.max() / max(sn_mean.min(), 1e-9)), 3),
        }
        print(tag, json.dumps(out[tag]["cross_sample_cos"]), flush=True)
    json.dump(out, open(os.path.join(RUNS, "p5d2c1_cosdiag.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("saved runs/p5d2c1_cosdiag.json", flush=True)


if __name__ == "__main__":
    main()
