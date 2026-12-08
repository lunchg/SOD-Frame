# -*- coding: utf-8 -*-
"""
P0.85 显存去向审计（只加探针，不改训练逻辑）

问题：P0.81 实测占用远大于「权重+梯度+AdamW+激活+CUDA ctx」的理论账，差值去向不明。
目标：把差值拆成「必须占的」与「可收回的」。

四条探针：
  1) 三数分解  alloc / reserved / peak / gap(=reserved-alloc)
  2) 逐张量归因  第 100 步做一次 gc.get_objects() 张量普查（前 20 大）
  3) 分阶段峰值  同一步里分别测 fwd / +bwd / +opt 的峰值
  4) 环境变量对照 由 shell 跑两次：现状 vs PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

预注册判据（先写死）：
  V1  探针2 前 20 张量总和 ≤ 0.6 GB      → ALLOCATOR_WASTE
  V2  前 20 里有单个 ≥ 1 GB 的张量        → TENSOR_FOUND
  V3  bwd − fwd ≥ 1 GB                   → BACKWARD_DOMINANT
  V4  opt − bwd ≥ 0.5 GB                 → OPTIMIZER_DOMINANT
  V5  fwd ≥ 1 GB                         → FORWARD_DOMINANT
  都不中                                  → UNEXPLAINED（驱动/其他进程）

用法（同一配置跑两次，第二次带环境变量）：
  py -3.11 scripts/v2_p0_85_vram_audit.py --tag A --steps 150
  $env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"; py -3.11 scripts/v2_p0_85_vram_audit.py --tag B --steps 150
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RUNS = os.path.join(os.path.dirname(HERE), "runs")

import sod_layer as SL                      # noqa: E402
import v2_p0_74_train_batched as T          # noqa: E402  复用编码/组批/collate

GB = 1e9


def gb(x):
    return round(x / GB, 3)


def tensor_census(topn=20):
    """第 100 步做一次：当前活着的大 CUDA 张量。"""
    sizes = []
    for obj in gc.get_objects():
        try:
            if torch.is_tensor(obj) and obj.is_cuda:
                sizes.append((obj.numel() * obj.element_size(), tuple(obj.shape), str(obj.dtype)))
        except Exception:
            pass
    sizes.sort(key=lambda x: -x[0])
    top = [{"MB": round(s / 1e6, 2), "shape": list(sh), "dtype": dt} for s, sh, dt in sizes[:topn]]
    return {"n_tensors": len(sizes), "top": top,
            "top20_sum_MB": round(sum(s for s, _, _ in sizes[:topn]) / 1e6, 1),
            "max_MB": round(sizes[0][0] / 1e6, 1) if sizes else 0.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="A")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--data", default="kv")
    args = ap.parse_args()

    dev = "cuda"
    tokens, stoi = T.load_vocab()
    cfg = copy.deepcopy(T.get_config("0.25oc"))
    cfg.vocab_size = len(tokens)
    cfg.no_sea = False
    cfg.sea_all = True
    cfg.matrix_sea = True
    cfg.affine_state = True
    cfg.persist_state = True
    cfg.write_mode = "inst"
    cfg.causal_write = True
    cfg.grad_checkpoint = False

    rows = T.read_jsonl(os.path.join(RUNS, "v2_p0_68_kv_train.jsonl"))
    data = T.build_train(rows, stoi, args.max_seq_len)
    rng = __import__("random").Random(0)
    torch.manual_seed(0)
    model = SL.SODModel(cfg).cuda()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    batches = T.make_batches(data, args.batch, rng)

    n_par = sum(p.numel() for p in model.parameters())
    torch.cuda.reset_peak_memory_stats()
    series, census, phase = [], None, None
    t0 = time.time()
    step = 0
    for bidx in batches:
        if step >= args.steps:
            break
        ids, lb = T.collate(bidx, data, dev)
        for c in model.sea_cells:
            c._cum_in = None

        # ---- 探针 3：分阶段峰值（只在第 3 步做，避开首步预热） ----
        if step == 3:
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()

            def fwd():
                sts, parts = None, []
                tot = 0.0
                for s0 in range(0, ids.shape[1], args.chunk):
                    for c in model.sea_cells:
                        c._cum_in = None if s0 == 0 else getattr(c, "_cum_out", None)
                    lg, sts = model(ids[:, s0:s0 + args.chunk], None, state_in=sts, return_state=True)
                    parts.append(lg)
                logits = torch.cat(parts, dim=1)
                return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                       lb[:, 1:].reshape(-1), ignore_index=-100)

            loss = fwd()
            p1 = torch.cuda.max_memory_allocated()
            loss.backward()
            p2 = torch.cuda.max_memory_allocated()
            opt.step(); opt.zero_grad(set_to_none=True)
            p3 = torch.cuda.max_memory_allocated()
            phase = {"before_step": gb(base), "fwd": gb(p1), "bwd": gb(p2), "opt": gb(p3),
                     "d_bwd": gb(p2 - p1), "d_opt": gb(p3 - p2)}
            step += 1
            continue

        # ---- 正常一步 ----
        sts, parts = None, []
        for s0 in range(0, ids.shape[1], args.chunk):
            for c in model.sea_cells:
                c._cum_in = None if s0 == 0 else getattr(c, "_cum_out", None)
            lg, sts = model(ids[:, s0:s0 + args.chunk], None, state_in=sts, return_state=True)
            parts.append(lg)
        logits = torch.cat(parts, dim=1)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                               lb[:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1

        if step % 50 == 0:
            a = torch.cuda.memory_allocated(); r = torch.cuda.memory_reserved()
            p = torch.cuda.max_memory_allocated()
            series.append({"step": step, "alloc": gb(a), "reserved": gb(r), "peak": gb(p),
                           "gap": gb(r - a)})
            print(f"[{args.tag}] step {step} alloc={gb(a):.3f} reserved={gb(r):.3f} "
                  f"peak={gb(p):.3f} gap={gb(r-a):.3f} GB", flush=True)

        # ---- 探针 2：第 100 步做一次张量普查 ----
        if step == 100:
            census = tensor_census()
            print(f"[{args.tag}] 张量普查: n={census['n_tensors']} "
                  f"top20_sum={census['top20_sum_MB']}MB max={census['max_MB']}MB", flush=True)

    out = {
        "experiment": "P0.85 显存去向审计", "script": "scripts/v2_p0_85_vram_audit.py",
        "tag": args.tag, "steps": step, "batch": args.batch, "chunk": args.chunk,
        "config": {"sea_all": True, "matrix_sea": True, "affine_state": True,
                   "persist_state": True, "causal_write": True, "grad_checkpoint": False},
        "params_M": round(n_par / 1e6, 3),
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "(未设置)"),
        "gpu_total_GB": gb(torch.cuda.get_device_properties(0).total_memory),
        "series": series, "census": census, "phase": phase,
        "wall_sec": round(time.time() - t0, 1),
        "theory_GB": {
            "weights_fp32": round(n_par * 4 / GB, 4),
            "grads_fp32": round(n_par * 4 / GB, 4),
            "adamw_states_fp32": round(n_par * 8 / GB, 4),
        },
    }

    # ---- 预注册判据 ----
    v = {}
    if census:
        v["V1_allocator_waste"] = census["top20_sum_MB"] <= 600
        v["V2_tensor_found"] = census["max_MB"] >= 1024
    if phase:
        v["V3_backward_dominant"] = phase["d_bwd"] >= 1.0
        v["V4_optimizer_dominant"] = phase["d_opt"] >= 0.5
        v["V5_forward_dominant"] = phase["fwd"] >= 1.0
    if v.get("V1_allocator_waste"):
        verdict = "ALLOCATOR_WASTE"
    elif v.get("V2_tensor_found"):
        verdict = "TENSOR_FOUND"
    elif v.get("V3_backward_dominant"):
        verdict = "BACKWARD_DOMINANT"
    elif v.get("V4_optimizer_dominant"):
        verdict = "OPTIMIZER_DOMINANT"
    elif v.get("V5_forward_dominant"):
        verdict = "FORWARD_DOMINANT"
    else:
        verdict = "UNEXPLAINED"
    out["criteria"] = v
    out["verdict"] = verdict

    p = os.path.join(RUNS, f"v2_p0_85_vram_audit_{args.tag}.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[{args.tag}] 判据={v} → {verdict}")
    print(f"[{args.tag}] [out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
