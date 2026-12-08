"""P5d3c2 startup health check (no training): spectra + injection scale + A_r cos.

On ckpt_p5c1, dev 50:
  - W_o / W_v^r top-1 / top-5 singular-value shares and spectrum
  - ||tanh(a_r) * R|| / ||H|| (original P5c1 readout AND the P5d3b-style mixed readout)
  - cross-sample cos of A_r (token-mean)
Then choose the startup strategy:
  W_o top-1 <0.9        -> lambda_rank = 0.05 constant
  0.9 <= top-1 <= 0.97  -> lambda_rank 0.01 -> 0.05 warmup over 500 steps
  W_o top-1 >0.97       -> gentle W_o re-init (sigma_2..5 = 0.3*sigma_1) + warmup,
                           with a dev-50 acc check before training (revert if -2pp)
Output: runs/p5d3c2_startup_spectrum.json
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
N = 50


def spectrum(w):
    s = torch.linalg.svdvals(w.detach().float()).cpu().numpy()
    e = s ** 2
    return {"shape": list(w.shape),
            "sv_top5": [round(float(x), 4) for x in s[:5]],
            "share_top5": [round(float(x), 5) for x in (e[:5] / e.sum())],
            "top1_share": round(float(e[0] / e.sum()), 5)}


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = [json.loads(x) for x in open(os.path.join(DATA, "dev.jsonl"), encoding="utf-8")][:N]
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5c1.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    out = {"checkpoint": "ckpt_p5c1.pt", "n": N}

    # --- spectra (checkpoint property, independent of flags) ---
    spec_o = spectrum(sq.sea.wo_r.weight)
    spec_v = spectrum(sq.sea.wv_r.weight)
    out["W_o"] = spec_o
    out["W_v_r"] = spec_v

    # re-init proposal
    s_o = torch.linalg.svdvals(sq.sea.wo_r.weight.detach().float())
    sig = s_o.clone()
    sig[1:5] = 0.3 * sig[0]
    e2 = sig ** 2
    out["W_o_reinit_proposal"] = {
        "rule": "sigma_2..5 = 0.3*sigma_1, rest unchanged",
        "top1_share_after": round(float(e2[0] / e2.sum()), 5),
        "sv_top5_after": [round(float(x), 3) for x in sig[:5]]}

    # --- injection scale + A_r cos on the dev subset ---
    gate = float(torch.sigmoid(sq.sea.alpha_r))
    out["gate"] = round(gate, 6)

    def measure(native):
        sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
        sq.sea.qk_norm = not native
        sq.sea.use_s0_norm = not native
        sq.sea.readout_mix = not native
        sq.sea.readout_normR = False
        sq.sea.eval()
        if not native:
            with torch.no_grad():
                sq.sea.wq_r_mix.weight.zero_()
                sq.sea.wq_r_mix.weight[:, :sq.sea.d_model] = sq.sea.wq_r.weight
        ratios, ars, ents = [], [], []
        with torch.no_grad():
            for it in dev:
                text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                               tokenize=False, add_generation_prompt=True)
                ids = torch.tensor([tok.encode(text, add_special_tokens=False)],
                                   device=sq.device)
                sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
                sq.forward(ids)
                sq.disable_sea()
                R = sq.last_R[0].float()
                # recompute H from the captured hidden
                sq.capture_hidden = True
                sq.disable_sea()
                sq.forward(ids)
                H = sq.captured_H.float()
                sq.captured_H = None
                sq.capture_hidden = False
                ratios.append(float((gate * R).norm(dim=-1).mean()
                                    / (H.norm(dim=-1).mean() + 1e-12)))
                if native:
                    Q = sq.sea.wq_r(H)
                    A = torch.softmax(torch.einsum("btd,bnd->btn", Q, sq.last_S)
                                      * sq.sea.scale, dim=-1)
                else:
                    Sp = sq.sea._pool_scale(sq.last_S).unsqueeze(1).expand(-1, H.shape[1], -1)
                    Q = sq.sea.wq_r_mix(torch.cat([H, Sp], dim=-1))
                    A = torch.softmax(torch.einsum("btd,bnd->btn", Q, sq.last_S)
                                      * sq.sea.scale, dim=-1)
                p = A[0].double()
                ents.append(float((-(p.clamp_min(1e-30).log() * p).sum(-1)).mean()))
                ars.append(A[0].mean(dim=0).cpu().numpy())      # token-mean over slots
        M = np.stack(ars)
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        C = M @ M.T
        n = C.shape[0]
        return {"inject_norm_ratio_mean": round(float(np.mean(ratios)), 5),
                "A_r_token_mean_cross_cos": round(float((C.sum() - n) / (n * (n - 1))), 5),
                "A_r_entropy_mean": round(float(np.mean(ents)), 5)}

    out["p5c1_native"] = measure(True)
    out["p5d3b_init_mix"] = measure(False)

    top1 = spec_o["top1_share"]
    if top1 < 0.9:
        strat = {"name": "constant", "lambda_rank": 0.05, "warmup_steps": 0,
                 "reinit_W_o": False}
    elif top1 <= 0.97:
        strat = {"name": "warmup", "lambda_rank_start": 0.01, "lambda_rank": 0.05,
                 "warmup_steps": 500, "reinit_W_o": False}
    else:
        strat = {"name": "reinit+warmup", "lambda_rank_start": 0.01, "lambda_rank": 0.05,
                 "warmup_steps": 500, "reinit_W_o": True}
    out["startup_strategy"] = strat
    out["strategy_reason"] = ("W_o top-1 = %.4f -> %s" % (top1, strat["name"]))
    json.dump(out, open(os.path.join(RUNS, "p5d3c2_startup_spectrum.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
