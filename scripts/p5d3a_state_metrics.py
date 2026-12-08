"""P5d3a state metrics: rank(S_k) on the [8,128] matrix + per-slot mean pairwise cos.

Definitions (fixed by the P5d3a spec):
  rank(S8): per sample, SVD of the [8,128] state, count singular values >
            1% * max singular value (at most 8). Report mean/std over dev items.
  mean_pairwise_cos(S0): for EACH of the 8 slots separately, compute the cross-sample
            mean pairwise cosine, then average over the 8 slots (NOT on the flattened
            [8x128] vector).
The flattened cross-sample cos used by P5c1/P5d2b/P5d2c1 is also reported for continuity.

Usage: python scripts/p5d3a_state_metrics.py [--n 120]
Output: runs/p5d3a_state_metrics.json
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


def flat_cos(mats):
    M = np.stack([m.reshape(-1) for m in mats])
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    return float((C.sum() - n) / (n * (n - 1)))


def slot_cos(mats):
    """mats: list of [8,128]. Per-slot cross-sample cos, averaged over slots."""
    A = np.stack(mats)                       # [n,8,128]
    A = A / (np.linalg.norm(A, axis=2, keepdims=True) + 1e-12)
    per_slot = []
    n = A.shape[0]
    for i in range(A.shape[1]):
        C = A[:, i, :] @ A[:, i, :].T
        per_slot.append(float((C.sum() - n) / (n * (n - 1))))
    return float(np.mean(per_slot)), [round(x, 4) for x in per_slot]


def rank_of(mat, frac=0.01):
    s = np.linalg.svd(mat, compute_uv=False)
    if s[0] <= 0:
        return 0
    return int((s > frac * s[0]).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--ckpts", default="p5c1:ckpt_p5c1.pt,p5d2c1:ckpt_p5d2c1.pt,"
                                      "p5d3a_frozen_write:ckpt_p5d3a_frozen_write.pt")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = [json.loads(x) for x in open(os.path.join(DATA, "dev.jsonl"), encoding="utf-8")]
    dev = dev[:args.n]

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    out = {}
    for spec in [s for s in args.ckpts.split(",") if s.strip()]:
        tag, fn = spec.split(":")
        p = os.path.join(RUNS, fn)
        if not os.path.exists(p):
            print("skip missing", fn, flush=True)
            continue
        ck = torch.load(p, map_location="cuda")
        sq.sea.load_state_dict(ck["sea"], strict=False)
        cfg = ck.get("config", {})
        sq.set_update(write_mode=cfg.get("write_mode", "token_soft"),
                      update_mode=cfg.get("update_mode", "p5c1"),
                      use_rmsnorm=cfg.get("use_rmsnorm", True))
        sq.sea.qk_norm = bool(cfg.get("qk_norm", False))
        sq.sea.use_s0_norm = bool(cfg.get("use_s0_norm", False))
        sq.sea.eval()
        st = {0: [], 4: [], 8: []}
        with torch.no_grad():
            for it in dev:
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
                S0 = sq.sea.write_state(Hf, mask)
                _, _, states = sq.sea._recur(S0, collect_states=True, n_steps=8)
                for k in (0, 4, 8):
                    st[k].append(states[k][0].float().cpu().numpy())
        entry = {"checkpoint": fn, "n": len(dev),
                 "qk_norm": sq.sea.qk_norm, "use_s0_norm": sq.sea.use_s0_norm}
        for k in (0, 4, 8):
            sc, per = slot_cos(st[k])
            entry["S%d" % k] = {
                "flat_cross_cos": round(flat_cos(st[k]), 5),
                "slot_cross_cos_mean": round(sc, 5),
                "slot_cross_cos_per_slot": per,
                "rank_mean": round(float(np.mean([rank_of(m) for m in st[k]])), 3),
                "rank_std": round(float(np.std([rank_of(m) for m in st[k]])), 3),
                "rank_hist": [int((np.array([rank_of(m) for m in st[k]]) == r).sum())
                              for r in range(1, 9)],
            }
        out[tag] = entry
        print(tag, json.dumps({k: {kk: entry[k][kk] for kk in
                                   ("flat_cross_cos", "slot_cross_cos_mean", "rank_mean")}
                               for k in ("S0", "S4", "S8")}, ensure_ascii=False), flush=True)
    json.dump(out, open(os.path.join(RUNS, "p5d3a_state_metrics.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved runs/p5d3a_state_metrics.json", flush=True)


if __name__ == "__main__":
    main()
