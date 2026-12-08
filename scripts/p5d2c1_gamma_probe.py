"""Counterfactual gamma sweep on ckpt_p5d2c1: does routing sharpness restore state diversity?

For gamma in {ckpt, 2, 4, 8, 16, 32}, recompute S0/S4/S8 (no training) and measure
cross-sample cos + mean routing entropy/top1 over the first 120 dev items.
Diagnostic only; output runs/p5d2c1_gamma_probe.json.
"""
from __future__ import annotations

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


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = [json.loads(x) for x in open(os.path.join(DATA, "dev.jsonl"), encoding="utf-8")][:120]
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d2c1.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sq.sea.qk_norm = True
    sq.sea.use_s0_norm = True
    sq.sea.eval()
    gamma0 = float(sq.sea.qk_gamma.detach())

    Hs = []
    with torch.no_grad():
        for it in dev:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
            sq.disable_sea()
            sq.capture_hidden = True
            sq.forward(ids, attention_mask=torch.ones_like(ids))
            H = sq.captured_H
            sq.capture_hidden = False
            sq.captured_H = None
            mask = torch.ones(H.shape[:2], dtype=torch.bool, device=H.device)
            Hs.append((H.float(), mask))

    def run(gamma):
        sq.sea.qk_gamma.data.fill_(gamma)
        rows = {0: [], 4: [], 8: []}
        ent, top1 = [], []
        with torch.no_grad():
            for Hf, mask in Hs:
                S0 = sq.sea.write_state(Hf, mask)
                _, Es, st = sq.sea._recur(S0, collect_states=True, n_steps=8)
                for k in rows:
                    v = st[k][0].float().reshape(-1)
                    rows[k].append((v / (v.norm() + 1e-12)).cpu().numpy())
                for E in Es:
                    p = E[0].double()
                    ent.append(float((-(p.clamp_min(1e-30).log() * p).sum(-1)).mean()))
                    top1.append(float(p.max(dim=-1).values.mean()))
        out = {}
        for k, vs in rows.items():
            M = np.stack(vs)
            C = M @ M.T
            n = C.shape[0]
            out["S%d" % k] = round(float((C.sum() - n) / (n * (n - 1))), 5)
        return {"gamma": gamma, "cross_sample_cos": out,
                "H_E_mean": round(float(np.mean(ent)), 4),
                "top1_mean": round(float(np.mean(top1)), 4)}

    res = [run(g) for g in (gamma0, 2.0, 4.0, 8.0, 16.0, 32.0)]
    sq.sea.qk_gamma.data.fill_(gamma0)
    json.dump({"ckpt": "ckpt_p5d2c1.pt", "n": len(Hs), "gamma_ckpt": gamma0,
               "sweep": res},
              open(os.path.join(RUNS, "p5d2c1_gamma_probe.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
