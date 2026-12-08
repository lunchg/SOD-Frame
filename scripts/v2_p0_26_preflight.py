"""P0.26 前置：P1 新参数量 / P2 单步耗时倍率 / P3 峰值显存。

同一 ckpt、同一批数据、同一 chunk=50 分块协议，分别跑「向量海（现状）」与「矩阵海」的
训练步（fwd+bwd+opt），报 ms/step 与峰值显存。P2 倍率 > 5× 则必须先停下报告。

产物：runs/v2_p0_26_preflight.json
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402

CKPT = os.path.join(RUNS, "v2_p0_21_arm1_last.pt")
DATA = os.path.join(RUNS, "v2_p0_23_train.jsonl")
CHUNK = 50
N_WARM = 5
N_TIME = 20


def build_trained(overrides):
    """按 P0.21/P0.26 的旗标建模型，并把预注册的可训集打开。"""
    ov = {"affine_state": True, "persist_state": True, "state_mode": "closed_form",
          "causal_write": True, "a_param": "logit", "chunk_len": CHUNK}
    ov.update(overrides or {})
    m, cfg, step, _, _ = V.build(CKPT, overrides=ov)
    for p in m.parameters():
        p.requires_grad_(False)
    n_tr = 0
    for c in m.sea_cells:
        pars = [c.a_vec_param(), c.W_w.weight, c.wo_r.weight]
        if getattr(c, "matrix_sea", False):
            pars.append(c.W_k.weight)
        for par in pars:
            par.requires_grad_(True)
            n_tr += par.numel()
    return m, cfg, n_tr


def step(m, p_ids, a_ids, opt):
    """与训练循环同协议：按 chunk=50 分块并传递状态，再算 CE。"""
    ids = torch.tensor([p_ids + a_ids], device=V.DEV)
    labels = torch.tensor([[-100] * len(p_ids) + a_ids], device=V.DEV)
    parts, st = [], None
    for s0 in range(0, ids.shape[1], CHUNK):
        lg, st = m(ids[:, s0:s0 + CHUNK], None, state_in=st, return_state=True)
        parts.append(lg)
    logits = torch.cat(parts, dim=1)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                           labels[:, 1:].reshape(-1), ignore_index=-100)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p_ for p_ in m.parameters() if p_.requires_grad], 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return float(loss.detach())


def bench(tag, overrides):
    m, cfg, n_tr = build_trained(overrides)
    total = sum(p.numel() for p in m.parameters())
    rows = [json.loads(x) for x in open(DATA, encoding="utf-8")][:N_WARM + N_TIME]
    data = [(V.encode(r["prompt"], V.STOI), V.encode(r["answer"], V.STOI)) for r in rows]
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4)
    torch.cuda.reset_peak_memory_stats()
    # warmup
    for i in range(N_WARM):
        step(m, data[i][0], data[i][1], opt)
    torch.cuda.synchronize()
    t0 = time.time()
    for i in range(N_WARM, N_WARM + N_TIME):
        step(m, data[i][0], data[i][1], opt)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / N_TIME
    peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    res = {"tag": tag, "total_params": total, "trainable_params": n_tr,
           "trainable_ratio": round(n_tr / total, 6),
           "ms_per_step": round(dt * 1000, 2), "peak_mem_GB": round(peak, 3),
           "state_shape": "matrix[n,ds,ds]" if getattr(m.sea_cells[0], "matrix_sea", False)
                          else "vector[n,ds]"}
    del m, opt, params
    torch.cuda.empty_cache()
    return res


def main():
    vec = bench("vector(现状)", {"matrix_sea": False})
    mat = bench("matrix(P0.26)", {"matrix_sea": True})
    ratio = round(mat["ms_per_step"] / max(vec["ms_per_step"], 1e-9), 2)
    gate = "PASS" if ratio <= 5.0 else "STOP_RATIO_GT_5X"
    obj = {
        "experiment": "P0.26 前置三项",
        "P1_params": {"vector_total": vec["total_params"], "matrix_total": mat["total_params"],
                      "delta": mat["total_params"] - vec["total_params"],
                      "matrix_trainable": mat["trainable_params"],
                      "matrix_trainable_ratio": mat["trainable_ratio"]},
        "P2_speed": {"vector_ms": vec["ms_per_step"], "matrix_ms": mat["ms_per_step"],
                     "ratio": ratio, "gate": gate, "n_steps": N_TIME},
        "P3_memory_GB": {"vector": vec["peak_mem_GB"], "matrix": mat["peak_mem_GB"]},
        "detail": [vec, mat],
        "d_state": 64, "n_slot": 4,
        "state_bytes_fp32_per_token": 4 * 64 * 64 * 4,
    }
    json.dump(obj, open(os.path.join(RUNS, "v2_p0_26_preflight.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: obj[k] for k in ("P1_params", "P2_speed", "P3_memory_GB")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
