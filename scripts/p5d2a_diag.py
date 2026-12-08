"""P5d2a: diagnose step-1 saturation and verify the QK-Norm / S0-RMSNorm fix (forward only)."""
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
KMAX = 8


def stats(logits, E):
    lg = logits[0].float()                    # [N,N]
    p = E[0].double()
    ent_rows = (-(p.clamp_min(1e-30).log() * p).sum(-1))
    return {"logit_var": float(lg.var()), "logit_range": float(lg.max() - lg.min()),
            "logit_absmax": float(lg.abs().max()),
            "H": float(ent_rows.mean()), "top1": float(p.max(dim=-1).values.mean()),
            "row_ent_p50": float(torch.quantile(ent_rows, 0.5))}


def main():
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=KMAX, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5c1.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode=cfg.get("write_mode", "token_soft"),
                  update_mode=cfg.get("update_mode", "p5c1"),
                  use_rmsnorm=cfg.get("use_rmsnorm", True))
    sq.sea.eval()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = [json.loads(x) for x in open(os.path.join(DATA, "dev.jsonl"), encoding="utf-8")]

    Hs = []
    with torch.no_grad():
        for it in dev:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device="cuda")
            sq.disable_sea(); sq.capture_hidden = True
            sq.forward(ids, attention_mask=torch.ones_like(ids))
            Hs.append(sq.captured_H)
            sq.capture_hidden = False; sq.captured_H = None

    def measure():
        s0_norms, q_norms, k_norms, stats1 = [], [], [], []
        with torch.no_grad():
            for H in Hs:
                mask = torch.ones(H.shape[:2], dtype=torch.bool, device=H.device)
                S0 = sq.sea.write_state(H.float(), mask)
                s0_norms.append(float(S0.norm()))
                Q = torch.einsum("bnd,nde->bne", S0, sq.sea.wq_slot)
                Kk = torch.einsum("bnd,nde->bne", S0, sq.sea.wk_slot)
                V = torch.einsum("bnd,nde->bne", S0, sq.sea.wv_slot)
                q_norms.append(float(Q.norm(dim=-1).mean()))
                k_norms.append(float(Kk.norm(dim=-1).mean()))
                if sq.sea.qk_norm:
                    Qn = Q / (Q.norm(dim=-1, keepdim=True) + 1e-6)
                    Kn = Kk / (Kk.norm(dim=-1, keepdim=True) + 1e-6)
                    logits = sq.sea.qk_gamma * torch.einsum("bnd,bmd->bnm", Qn, Kn)
                else:
                    logits = torch.einsum("bnd,bmd->bnm", Q, Kk) * sq.sea.scale
                E = torch.softmax(logits, dim=-1)
                stats1.append(stats(logits, E))
        return {"S0_norm_mean": round(float(np.mean(s0_norms)), 2),
                "S0_norm_max": round(float(np.max(s0_norms)), 2),
                "Q_norm_mean": round(float(np.mean(q_norms)), 3),
                "K_norm_mean": round(float(np.mean(k_norms)), 3),
                "step1": {k: round(float(np.mean([s[k] for s in stats1])), 4)
                          for k in stats1[0]}}

    before = measure()
    # fix rules
    use_s0 = before["S0_norm_mean"] > 100 or before["S0_norm_max"] > 100
    use_qk = (before["Q_norm_mean"] > 10 or before["K_norm_mean"] > 10
              or before["step1"]["logit_range"] > 10)
    sq.sea.use_s0_norm = bool(use_s0)
    sq.sea.qk_norm = bool(use_qk)
    if not use_s0 and not use_qk and before["step1"]["logit_range"] > 10:
        sq.sea.qk_norm = True
        sq.sea.qk_gamma.data.fill_(1.0 / (128 ** 0.5))
    after = measure()
    accept = (after["step1"]["logit_range"] < 10 and after["step1"]["H"] > 1.0
              and after["step1"]["top1"] < 0.6)

    rep = {
        "generated": "2026-11-29 (Asia/Shanghai) P5d2a",
        "checkpoint": "ckpt_p5c1.pt", "split": "dev", "n": len(Hs),
        "before": before, "fix": {"use_s0_norm": bool(use_s0), "qk_norm": bool(use_qk),
                                   "qk_gamma": float(sq.sea.qk_gamma.detach()),
                                   "rule": "S0>100 -> RMSNorm; Q/K>10 or range>10 -> cosine QK-Norm"},
        "after": after,
        "acceptance": {"logit_range_lt_10": after["step1"]["logit_range"] < 10,
                       "H_gt_1": after["step1"]["H"] > 1.0,
                       "top1_lt_0.6": after["step1"]["top1"] < 0.6,
                       "pass": accept},
    }
    json.dump(rep, open(os.path.join(RUNS, "p5d2a_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
