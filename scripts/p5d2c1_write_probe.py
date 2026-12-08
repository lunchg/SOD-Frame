"""Where does input dependence die? Probe the token_soft write stage on P5c1 vs P5d2c1.

For each ckpt and the first 60 dev items, recompute the write internals and report:
  - row entropy of the token self-attention S_tok (normalised by log T)
  - row entropy of the slot attention A over tokens (normalised by log T)
  - cross-sample cos of token_repr (mean over tokens), and of S0
  - ||q_slot||, ||w_bias(mean_h)||, ||Q|| (input-dependence of the slot queries)
Output: runs/p5d2c1_write_probe.json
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
CKPTS = [("p5c1_init", "ckpt_p5c1.pt"), ("p5d2c1", "ckpt_p5d2c1.pt")]
N = 60


def pairwise_cos(rows):
    M = np.stack(rows)
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    return float((C.sum() - n) / (n * (n - 1)))


def row_ent(p):
    return float((-(p.clamp_min(1e-30).log() * p).sum(-1)).mean())


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = [json.loads(x) for x in open(os.path.join(DATA, "dev.jsonl"), encoding="utf-8")][:N]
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
        sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
        sq.sea.qk_norm = bool(cfg.get("qk_norm", True))
        sq.sea.use_s0_norm = bool(cfg.get("use_s0_norm", True))
        sq.sea.eval()
        tr_rows, s0_rows = [], []
        ent_tok, ent_slot, ent_slot_frac = [], [], []
        qn, bn, qqn = [], [], []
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
                sea = sq.sea
                Kw = sea.wk_w(Hf)
                Qt = sea.wq_t(Hf)
                Kt = sea.wk_t(Hf)
                Vt = sea.wv_t(Hf)
                S_tok = torch.einsum("btd,bsd->bts", Qt, Kt) * sea.scale
                Pm = torch.softmax(S_tok, dim=-1)
                token_repr = torch.einsum("bts,bsd->btd", Pm, Vt)       # [1,T,128]
                mean_h = sea._mean_h(Hf, mask)
                Q = sea.q_slot.unsqueeze(0) + sea.w_bias(mean_h).unsqueeze(1)
                scores = torch.einsum("bnd,btd->bnt", Q, token_repr) * sea.scale
                A = torch.softmax(scores, dim=-1)                       # [1,8,T]
                S0 = torch.einsum("bnt,btd->bnd", A, token_repr)
                if sea.use_s0_norm:
                    S0 = sea.rmsnorm_s0(S0)
                T = Hf.shape[1]
                ent_tok.append(row_ent(Pm[0]) / np.log(T))
                ent_slot.append(row_ent(A[0]) / np.log(T))
                tr = token_repr[0].mean(dim=0)
                tr_rows.append(torch.nn.functional.normalize(tr, dim=0).cpu().numpy())
                s0_rows.append(torch.nn.functional.normalize(
                    S0[0].reshape(-1), dim=0).cpu().numpy())
                qn.append(float(sea.q_slot.norm()))
                bn.append(float(sea.w_bias(mean_h).norm()))
                qqn.append(float(Q.norm(dim=-1).mean()))
        out[tag] = {
            "checkpoint": fn, "n": len(dev),
            "tok_attn_entropy_frac": round(float(np.mean(ent_tok)), 4),
            "slot_attn_entropy_frac": round(float(np.mean(ent_slot)), 4),
            "cross_sample_cos_token_repr": round(pairwise_cos(tr_rows), 5),
            "cross_sample_cos_S0": round(pairwise_cos(s0_rows), 5),
            "q_slot_norm": round(float(np.mean(qn)), 4),
            "w_bias_mean_h_norm": round(float(np.mean(bn)), 4),
            "Q_norm_mean": round(float(np.mean(qqn)), 4),
        }
        print(tag, json.dumps(out[tag], ensure_ascii=False), flush=True)
    json.dump(out, open(os.path.join(RUNS, "p5d2c1_write_probe.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
