# -*- coding: utf-8 -*-
"""
P0.86 显存越界审计：peak 4631.7 MB > 4096 MiB 的根因 + 五档降显存对照

五条探针（全部只读，不改训练逻辑）：
  1) 三数分解 alloc/rsvd/peak/peak_rsvd/hw + ratio = peak_rsvd/hw
  2) 越界判定 mem_get_info 与 device_properties 对比
  3) 逐张量归因（mode A 的第 100 步做一次）
  4) 分阶段峰值 fwd / bwd / opt
  5) 四档配置各 20–100 步：A 现状 / B grad_ckpt / C batch=1 / D batch=1+grad_ckpt

预注册判据：
  V1  peak_reserved/total > 1.00        → PAGING_CONFIRMED
  V2  memory_allocated() > total_memory → PAGING_CONFIRMED（更硬）
  V3  Python 张量总和 < peak/3          → ALLOCATOR_DOMINANT
  V4  bwd − fwd ≥ 1 GB                  → BACKWARD_DOMINANT（grad_ckpt 首选）
  V5  opt − bwd ≥ 0.5 GB                → OPTIMIZER_DOMINANT（8-bit AdamW 首选）
  V6  D 档 peak ≤ 3000 MB 且 ms/step ≤ 2500 → 降档可换回速度

用法： py -3.11 scripts/v2_p0_86_vram_audit.py
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RUNS = os.path.join(os.path.dirname(HERE), "runs")

import sod_layer as SL                      # noqa: E402
import v2_p0_74_train_batched as T          # noqa: E402

GB, MB = 1e9, 1e6


def census(topn=15):
    sz = []
    for o in gc.get_objects():
        try:
            if torch.is_tensor(o) and o.is_cuda:
                sz.append((o.numel() * o.element_size(), tuple(o.shape), str(o.dtype)))
        except Exception:
            pass
    sz.sort(key=lambda x: -x[0])
    return {"n": len(sz), "sum_GB": round(sum(s for s, _, _ in sz) / GB, 3),
            "top15_sum_MB": round(sum(s for s, _, _ in sz[:topn]) / MB, 1),
            "max_MB": round(sz[0][0] / MB, 1) if sz else 0.0,
            "top": [{"MB": round(s / MB, 2), "shape": list(sh), "dtype": dt} for s, sh, dt in sz[:topn]]}


def build(dev, batch, chunk, grad_ckpt, data, max_len=512):
    tokens, stoi = T.load_vocab()
    cfg = copy.deepcopy(T.get_config("0.25oc"))
    cfg.vocab_size = len(tokens)
    cfg.no_sea, cfg.sea_all, cfg.matrix_sea = False, True, True
    cfg.affine_state = cfg.persist_state = True
    cfg.write_mode, cfg.causal_write = "inst", True
    cfg.grad_checkpoint = grad_ckpt
    rows = T.read_jsonl(os.path.join(RUNS, "v2_p0_68_kv_train.jsonl"))
    data = T.build_train(rows, stoi, max_len)
    torch.manual_seed(0)
    model = SL.SODModel(cfg).cuda()
    model.train()
    return model, cfg, data, tokens, stoi


def run_mode(name, batch, chunk, grad_ckpt, steps, data, model, dev, probes=False):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    rng = random.Random(0)
    batches = T.make_batches(data, batch, rng)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    rec = {"mode": name, "batch": batch, "chunk": chunk, "grad_ckpt": grad_ckpt,
           "steps": steps, "series": [], "phase": None, "census": None,
           "hw_GB": round(torch.cuda.get_device_properties(0).total_memory / GB, 3),
           "error": None}
    t0 = time.time()
    step = 0
    try:
        for bidx in batches:
            if step >= steps:
                break
            ids, lb = T.collate(bidx, data, dev)
            for c in model.sea_cells:
                c._cum_in = None
            ts = time.perf_counter()

            def fwd():
                sts, parts = None, []
                for s0 in range(0, ids.shape[1], chunk):
                    for c in model.sea_cells:
                        c._cum_in = None if s0 == 0 else getattr(c, "_cum_out", None)
                    lg, sts = model(ids[:, s0:s0 + chunk], None, state_in=sts, return_state=True)
                    parts.append(lg)
                logits = torch.cat(parts, dim=1)
                return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                       lb[:, 1:].reshape(-1), ignore_index=-100)

            if probes and step == 3:
                torch.cuda.reset_peak_memory_stats()
                loss = fwd(); p1 = torch.cuda.max_memory_allocated()
                loss.backward(); p2 = torch.cuda.max_memory_allocated()
                opt.step(); opt.zero_grad(set_to_none=True)
                p3 = torch.cuda.max_memory_allocated()
                rec["phase"] = {"fwd_GB": round(p1 / GB, 3), "bwd_GB": round(p2 / GB, 3),
                                "opt_GB": round(p3 / GB, 3),
                                "d_bwd_GB": round((p2 - p1) / GB, 3),
                                "d_opt_GB": round((p3 - p2) / GB, 3)}
                step += 1
                continue

            loss = fwd()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            step += 1

            if probes and step % 20 == 0:
                a = torch.cuda.memory_allocated(); r = torch.cuda.memory_reserved()
                pk = torch.cuda.max_memory_allocated(); pkr = torch.cuda.max_memory_reserved()
                free, tot = torch.cuda.mem_get_info()
                rec["series"].append({
                    "step": step, "alloc_GB": round(a / GB, 3), "rsvd_GB": round(r / GB, 3),
                    "peak_GB": round(pk / GB, 3), "peak_rsvd_GB": round(pkr / GB, 3),
                    "hw_GB": round(tot / GB, 3), "ratio": round(pkr / tot, 3),
                    "alloc_gt_hw": bool(a > tot), "free_GB": round(free / GB, 3)})
            if probes and step == 100:
                rec["census"] = census()
    except torch.cuda.OutOfMemoryError as e:
        rec["error"] = f"OOM: {e}"
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["wall_sec"] = round(time.time() - t0, 1)
    rec["ms_per_step"] = round(rec["wall_sec"] * 1000 / max(1, step), 1)
    rec["peak_MB"] = round(torch.cuda.max_memory_allocated() / MB, 1)
    rec["peak_rsvd_MB"] = round(torch.cuda.max_memory_reserved() / MB, 1)
    rec["done_steps"] = step
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="kv")
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--steps-a", type=int, default=100)
    ap.add_argument("--steps-other", type=int, default=20)
    args = ap.parse_args()
    dev = "cuda"

    out = {"experiment": "P0.86 显存越界审计", "script": "scripts/v2_p0_86_vram_audit.py",
           "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "(未设置)"),
           "modes": {}}

    # ---- A：现状 100 步（带全部探针）----
    m, cfg, data, tokens, stoi = build(dev, 8, 50, False, args.data, args.max_seq_len)
    a = run_mode("A_b8_chunk50_ckptOFF", 8, 50, False, args.steps_a, data, m, dev, probes=True)
    out["modes"]["A"] = a
    del m, cfg
    torch.cuda.empty_cache()

    # ---- B/C/D：各 20 步 ----
    for name, batch, gk in (("B_b8_gradckptON", 8, True),
                            ("C_b1_ckptOFF", 1, False),
                            ("D_b1_gradckptON", 1, True)):
        m, cfg, data, tokens, stoi = build(dev, batch, 50, gk, args.data, args.max_seq_len)
        r = run_mode(name, batch, 50, gk, args.steps_other, data, m, dev, probes=False)
        out["modes"][name.split("_")[0]] = r
        del m, cfg
        torch.cuda.empty_cache()

    # ---- 判据 ----
    v = {}
    ser = a["series"]
    if ser:
        v["V1_ratio_gt_1"] = max(s["ratio"] for s in ser) > 1.00
        v["V2_alloc_gt_hw"] = any(s["alloc_gt_hw"] for s in ser)
        v["max_ratio"] = max(s["ratio"] for s in ser)
    if a["census"]:
        v["V3_allocator_dominant"] = a["census"]["sum_GB"] < (a["peak_MB"] / 1000.0) / 3.0
    if a["phase"]:
        v["V4_backward_dominant"] = a["phase"]["d_bwd_GB"] >= 1.0
        v["V5_optimizer_dominant"] = a["phase"]["d_opt_GB"] >= 0.5
        v["V5_forward_dominant"] = a["phase"]["fwd_GB"] >= 1.0
    d = out["modes"].get("D", {})
    c = out["modes"].get("C", {})
    v["V6_D_ok"] = (d.get("peak_MB", 1e9) <= 3000 and d.get("ms_per_step", 1e9) <= 2500)
    v["V6_C_ok"] = (c.get("peak_MB", 1e9) <= 3000 and c.get("ms_per_step", 1e9) <= 2500)

    if v.get("V1_ratio_gt_1") or v.get("V2_alloc_gt_hw"):
        verdict = "PAGING_CONFIRMED"
    elif v.get("V3_allocator_dominant"):
        verdict = "ALLOCATOR_DOMINANT"
    elif v.get("V4_backward_dominant"):
        verdict = "BACKWARD_DOMINANT"
    elif v.get("V5_optimizer_dominant"):
        verdict = "OPTIMIZER_DOMINANT"
    else:
        verdict = "UNEXPLAINED"
    out["criteria"] = v
    out["verdict"] = verdict

    p = os.path.join(RUNS, "v2_p0_86_vram_audit.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"{'mode':22s} {'peak_MB':>9s} {'peakRsvd':>9s} {'ms/step':>9s} {'steps':>6s}  error")
    for k, r in out["modes"].items():
        print(f"{r['mode']:22s} {r['peak_MB']:9.1f} {r['peak_rsvd_MB']:9.1f} "
              f"{r['ms_per_step']:9.1f} {r['done_steps']:6d}  {r['error'] or ''}")
    print(f"判据={v} → {verdict}")
    print(f"[out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

