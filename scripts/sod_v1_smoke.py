"""SOD V1.0 DT 0.25OC smoke: memory / CE-drop / P4 admission (10 steps, no test)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\SeaCoT\scripts")
from sod_v1_config import get_config, describe          # noqa: E402
from sod_layer import SODModel                          # noqa: E402

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
DATA = r"D:\SeaCoT\runs"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def vec_cos(mats):
    M = np.stack([m.reshape(-1) for m in mats])
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    return float((C.sum() - n) / (n * (n - 1)))


def slot_cos(mats):
    A = np.stack(mats)
    A = A / (np.linalg.norm(A, axis=2, keepdims=True) + 1e-12)
    n = A.shape[0]
    vals = []
    for i in range(A.shape[1]):
        C = A[:, i, :] @ A[:, i, :].T
        vals.append(float((C.sum() - n) / (n * (n - 1))))
    return float(np.mean(vals))


def main():
    cfg = get_config("0.25oc")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    items = load_jsonl(os.path.join(DATA, "simple_train.jsonl"))[:64]
    batch = []
    for it in items:
        text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                       tokenize=False, add_generation_prompt=True)
        p = tok(text, add_special_tokens=False).input_ids
        a = tok(it["answer"], add_special_tokens=False).input_ids + [tok.eos_token_id]
        if len(p) + len(a) <= 384:
            batch.append((p, a))
    print("smoke items:", len(batch), flush=True)

    torch.manual_seed(0)
    model = SODModel(cfg).cuda()
    model.train()
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)
    print("params: %.2fM  sea cells: %d" % (n_par / 1e6, len(model.sea_cells)), flush=True)

    torch.cuda.reset_peak_memory_stats()
    ces = []
    for step in range(10):
        p, a = batch[step % len(batch)]
        ids = torch.tensor([p + a], device="cuda")
        labels = torch.tensor([[-100] * len(p) + a], device="cuda")
        loss, _ = model(ids, labels)
        lw, ent, div = model.sea_losses()
        total = loss + cfg.lambda_write * lw + 0.1 * (ent - cfg.ent_target) ** 2 \
            + cfg.lambda_div * div
        total.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        ces.append(float(loss.detach()))
        print("step %d ce %.4f lw %.3f ent %.3f div %.3f" %
              (step + 1, ces[-1], float(lw), float(ent), float(div)), flush=True)
    peak = torch.cuda.max_memory_allocated() / 1e9

    # ---- P4 admission metrics on 16 samples (eval mode) ----
    model.eval()
    per_cell = []
    with torch.no_grad():
        S0s, S8s, rels = [], [], []
        for i in range(16):
            p, a = batch[i % len(batch)]
            ids = torch.tensor([p + a], device="cuda")
            model(ids)
            c = model.sea_cells[0]
            st = c._saved["states"]
            S0s.append(st[0][0].float().cpu().numpy())
            S8s.append(st[-1][0].float().cpu().numpy())
            rels.append(float((st[-1][0] - st[0][0]).norm()
                              / (st[0][0].norm() + 1e-12)))
    m = {"S0_cross_cos": round(vec_cos(S0s), 4),
         "S8_slot_cos": round(slot_cos(S8s), 4),
         "K_rel_change": round(float(np.mean(rels)), 4)}
    ce0 = ces[0]
    ce_drop = (ce0 - ces[-1]) / ce0
    out = {"preset": "0.25oc", "config": describe("0.25oc"), "params_M": round(n_par / 1e6, 2),
           "peak_mem_GB": round(peak, 3), "ce_first": round(ce0, 4),
           "ce_last": round(ces[-1], 4), "ce_drop_frac": round(ce_drop, 4), "ce_curve": ces,
           "p4": m,
           "checks": {"oom_ok": bool(peak < 3.5),
                      "ce_drop_ok": bool(ce_drop >= 0.20),
                      "s0_cos_ok": bool(m["S0_cross_cos"] < 0.85),
                      "s8_slot_ok": bool(m["S8_slot_cos"] < 0.70),
                      "k_rel_ok": bool(m["K_rel_change"] > 0.10)},
           "samples": len(batch)}
    out["all_pass"] = all(out["checks"].values())
    json.dump(out, open(os.path.join(RUNS, "sod_v1_smoke.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    L = ["# SOD V1.0 DT · 0.25OC 冒烟\n",
         "> 2026-11-30｜d_model 384 / 6 层 / 每 3 层插 1 个海流块（2 个）/ d_state 64 / slots 4 / K=4｜"
         "关 SSP 流式、全量驻留 + Gradient Checkpointing\n",
         "| 项 | 值 |", "|---|---:|",
         "| 参数量 | %.2fM |" % (n_par / 1e6),
         "| 峰值显存 | **%.3f GB**（阈值 <3.5） |" % peak,
         "| CE 首/末 | %.4f → %.4f（降 %.1f%%，阈值 ≥20%%） |" % (ce0, ces[-1], 100 * ce_drop),
         "| S0 跨样本 cos | **%.3f**（阈值 <0.85） |" % m["S0_cross_cos"],
         "| S8 槽间 cos | **%.3f**（阈值 <0.70） |" % m["S8_slot_cos"],
         "| K=4 rel change | **%.3f**（阈值 >0.10） |" % m["K_rel_change"],
         "", "**总判定：%s**\n" % ("全过" if out["all_pass"] else "有项不过（见上表）")]
    open(os.path.join(RUNS, "sod_v1_smoke.md"), "w", encoding="utf-8").write("\n".join(L))
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
