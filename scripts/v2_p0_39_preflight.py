"""P0.39 前置 P1–P4（零训练）。

P1 κ(G)：inverse 用真实键（W_k(inst h)，50 token 块）算 K Kᵀ 的条件数；orth 用 Hadamard 码算
P2 单步耗时：solve(G, ·)（逆）vs codes @ M / ds（相关），以及模型级前向一步
P3 峰值显存：inverse vs orth 各跑一次 fwd+bwd
P4 T > d_state 的行为：必须显式报错，不静默截断

产物：runs/v2_p0_39_preflight.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V          # noqa: E402
import sod_layer as SL             # noqa: E402

CKPT = os.path.join(RUNS, "v2_p0_26_matrix_last.pt")
DS = 64
CHUNK = 50


def build(readout, write_mode="inst"):
    ov = {"affine_state": True, "persist_state": True, "state_mode": "closed_form",
          "causal_write": True, "a_param": "logit", "chunk_len": CHUNK,
          "matrix_sea": True, "write_mode": write_mode, "readout": readout}
    return V.build(CKPT, overrides=ov)[0]


def kappa(G):
    sv = torch.linalg.svdvals(G.float())
    return float(sv[0] / max(float(sv[-1]), 1e-30))


def main():
    out = {"experiment": "P0.39 前置 P1–P4", "ckpt": os.path.basename(CKPT),
           "d_state": DS, "chunk": CHUNK}
    r16, _ = V.load_anchors()
    prompt = [s for s in r16 if s["tier"] == 8][0]["prompt"]
    ids = torch.tensor([V.encode(prompt, V.STOI) + [2]], device=V.DEV)[:, :CHUNK]

    # ---------- P1：κ(G) ----------
    m_inv = build("inverse")
    cell = m_inv.sea_cells[0]
    bag = []
    h = cell.W_w.register_forward_hook(lambda mod, inp, out: bag.append(inp[0].detach()))
    with torch.no_grad():
        m_inv(ids, None, state_in=None, return_state=True)
    h.remove()
    hseq = bag[0][0]
    K_real = cell.W_k(hseq).detach()
    G_real = K_real @ K_real.T
    k_real = kappa(G_real)

    H = SL.hadamard_matrix(DS).to(V.DEV)
    codes = H[:CHUNK]
    G_code = codes @ codes.T
    k_code = kappa(G_code)
    corr_ok = bool(torch.allclose(G_code / DS, torch.eye(CHUNK, device=G_code.device),
                                  atol=1e-6))
    out["P1_kappa"] = {"inverse_real_keys": round(k_real, 3),
                       "inverse_cond_kind": "cond(K Kᵀ)，真实键 = W_k(inst h)，50 token",
                       "orth_hadamard": round(k_code, 6),
                       "orth_gram_is_identity": corr_ok,
                       "gate": "orth ≈ 1.0", "pass": bool(abs(k_code - 1.0) < 0.05)}

    # ---------- P2：耗时（solve vs correlation，tensor 级） ----------
    G50 = G_real.double()
    rhs = torch.randn(CHUNK, DS, device=V.DEV, dtype=torch.float64)
    codes50 = codes.double()
    Mmat = torch.randn(DS, DS, device=V.DEV, dtype=torch.float64)

    def bench(fn, n=200):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t0) / n * 1000

    t_solve = bench(lambda: torch.linalg.solve(G50, rhs))
    t_corr = bench(lambda: (codes50 @ Mmat) / DS)
    out["P2_timing"] = {"solve_ms": round(t_solve, 4), "corr_ms": round(t_corr, 4),
                        "ratio_solve_over_corr": round(t_solve / max(t_corr, 1e-9), 2)}

    # 模型级：各跑一次 fwd+bwd 的每步 ms
    def model_step(readout):
        m = build(readout)
        for p in m.parameters():
            p.requires_grad_(False)
        for c in m.sea_cells:
            c.W_w.weight.requires_grad_(True)
            c.wo_r.weight.requires_grad_(True)
            if readout == "inverse":
                c.W_k.weight.requires_grad_(True)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
        torch.cuda.reset_peak_memory_stats()
        labels = torch.zeros(1, CHUNK, dtype=torch.long, device=V.DEV)

        def one():
            lg, _ = m(ids, None, state_in=None, return_state=True)
            loss = F.cross_entropy(lg[0, :-1], labels[0, 1:])
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        one()   # warmup
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            one()
        torch.cuda.synchronize()
        ms = (time.time() - t0) / 10 * 1000
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        del m, opt
        torch.cuda.empty_cache()
        return ms, peak

    ms_inv, pk_inv = model_step("inverse")
    ms_orth, pk_orth = model_step("orth")
    out["P2_timing"]["model_inverse_ms"] = round(ms_inv, 2)
    out["P2_timing"]["model_orth_ms"] = round(ms_orth, 2)
    out["P2_timing"]["model_ratio"] = round(ms_orth / max(ms_inv, 1e-9), 2)
    out["P3_memory_GB"] = {"inverse": round(pk_inv, 3), "orth": round(pk_orth, 3),
                           "delta": round(pk_orth - pk_inv, 3)}

    # ---------- P4：T > d_state 必须报错 ----------
    m_orth = build("orth")
    long_ids = torch.zeros(1, DS + 8, dtype=torch.long, device=V.DEV)
    p4 = {"T_tested": DS + 8, "d_state": DS}
    try:
        with torch.no_grad():
            m_orth(long_ids, None, state_in=None, return_state=True)
        p4.update({"raised": False, "behavior": "SILENTLY_ACCEPTED"})
    except RuntimeError as e:
        p4.update({"raised": True, "behavior": "HARD_ERROR", "message": str(e)[:160]})
    p4["pass"] = bool(p4["raised"])
    out["P4_T_gt_ds"] = p4

    # 附带：166/299/499 在 orth 下是否也会报错（会 → 训练数据不可用）
    probes = {}
    for tier in (8, 16, 28):
        s = [x for x in r16 if x["tier"] == tier][0]
        tid = torch.tensor([V.encode(s["prompt"], V.STOI) + [2]], device=V.DEV)
        try:
            with torch.no_grad():
                m_orth(tid[:, :CHUNK], None, state_in=None, return_state=True)
            st = None
            for s0 in range(0, tid.shape[1], CHUNK):
                with torch.no_grad():
                    _, st = m_orth(tid[:, s0:s0 + CHUNK], None, state_in=st,
                                   return_state=True)
            probes[str(tid.shape[1])] = "OK"
        except RuntimeError as e:
            probes[str(tid.shape[1])] = "RAISED: " + str(e)[:80]
    out["P4_anchor_sequences"] = probes

    json.dump(out, open(os.path.join(RUNS, "v2_p0_39_preflight.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("P1_kappa", "P2_timing", "P3_memory_GB",
                                         "P4_T_gt_ds", "P4_anchor_sequences")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
