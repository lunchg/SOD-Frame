"""P2 step 1: single training step memory smoke (B=1, T=384, bf16, forward+backward).

Measures CUDA peak after reset_peak_memory_stats. Writes runs/p2_mem_smoke.json.
No optimizer step on the backbone (frozen); only sea + distill projection are trainable.
"""
import json
import os
import time

import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

SNAP = (r"D:\SeaCoT\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
OUT = r"D:\SeaCoT\runs"
T_TOTAL = 384


def main():
    torch.manual_seed(0)
    os.makedirs(OUT, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", insert_layer=12,
                 n_slots=8, d_slot=128, K=4, local_files_only=True)
    sq.install_hook()
    proj = torch.nn.Linear(896, 896).to("cuda")
    nn_eye = torch.eye(896)
    with torch.no_grad():
        proj.weight.copy_(nn_eye)
        proj.bias.zero_()

    msgs = [{"role": "user", "content": "请一步一步计算 37+58-19+44 的值，只回答最终数字。"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p_ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    prompt_len = p_ids.shape[1]
    answer_len = T_TOTAL - prompt_len
    if answer_len <= 0:
        raise SystemExit("prompt too long for T=384")
    # deterministic synthetic answer tokens (any valid ids); memory shape is what matters
    ans_ids = ((torch.arange(answer_len, device="cuda") * 37 + 11) % 150000).long().unsqueeze(0)
    ids = torch.cat([p_ids, ans_ids], dim=1)
    am = torch.ones_like(ids)
    labels = ids.clone()
    labels[:, :prompt_len] = -100
    pm = torch.zeros_like(ids, dtype=torch.bool)
    pm[:, :prompt_len] = True

    opt = torch.optim.AdamW(list(sq.trainable_parameters()) + list(proj.parameters()),
                            lr=1e-3)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    # teacher (no_grad, detached to CPU)
    sq.disable_sea()
    sq.capture_hidden = True
    with torch.no_grad():
        sq.forward(ids, attention_mask=am)
        H_teacher = sq.captured_H[0, prompt_len - 1].detach().cpu()
    sq.capture_hidden = False
    sq.captured_H = None

    # student
    sq.enable_sea(pm)
    out = sq.forward(ids, attention_mask=am, labels=labels)
    ce = out.loss
    r = sq.last_R[0, prompt_len - 1]
    distill = F.mse_loss(proj(r.float()), H_teacher.float().to(r.device))
    loss = ce + 1.0 * distill
    loss.backward()
    grad_norm = 0.0
    for p in sq.trainable_parameters():
        if p.grad is not None:
            grad_norm += float(p.grad.detach().norm() ** 2)
    grad_norm = grad_norm ** 0.5
    torch.nn.utils.clip_grad_norm_(sq.trainable_parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t0) * 1000
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2

    rep = {
        "generated": "2026-11-29 (Asia/Shanghai) P2-step1",
        "stage": "P2 memory smoke",
        "config": {"B": 1, "T": T_TOTAL, "prompt_len": prompt_len, "dtype": "bf16",
                   "device": "cuda", "insert_layer": 12, "K": 4},
        "peak_mem_mb": round(peak, 1),
        "threshold_mb": 3500,
        "under_threshold": bool(peak < 3500),
        "step_ms": round(step_ms, 2),
        "loss": {"ce": float(ce.detach()), "distill": float(distill.detach()),
                 "total": float(loss.detach())},
        "sea_grad_norm": grad_norm,
        "alpha_r": float(sq.sea.alpha_r.detach()),
        "gate": sq.sea.gate_value(),
        "wo_r_norm": float(sq.sea.wo_r.weight.detach().norm()),
        "decision": ("T=384 without checkpointing" if peak < 3500
                     else "re-evaluate: checkpoint layers 13-24 or T=256"),
        "backbone_frozen": all(not p.requires_grad for p in sq.model.parameters()),
    }
    json.dump(rep, open(os.path.join(OUT, "p2_mem_smoke.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
