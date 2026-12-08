"""P0.27 前置 A：写入模式 × a 的二维 rank 探针（零训练）。

写入模式：mean（累积均值，P0.26 现状）/ inst（瞬时 H_t）/ diff（H_t − H_{t-1}）
a：0.5 / 0.9 / 0.99 / 0.999（强制设定）
数据：v2_p0_23_train.jsonl 前 30 条，chunk=50
报：每格 rank(M)（单槽 ds×ds 的 SVD，阈值 1%）与 σ₂/σ₁

通过判据：存在至少一格 rank(M) ≥ 8 → 才继续 B/C 与训练；否则停下报数。

产物：runs/v2_p0_27_rank_probe.json
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys

import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402

CKPT = os.path.join(RUNS, "v2_p0_26_matrix_last.pt")   # 有已训练的 W_k
DATA = os.path.join(RUNS, "v2_p0_23_train.jsonl")
CHUNK = 50
N = 30
A_VALUES = [0.5, 0.9, 0.99, 0.999]
MODES = ["mean", "inst", "diff"]
RANK_FRAC = 0.01


def build(mode):
    ov = {"affine_state": True, "persist_state": True, "state_mode": "closed_form",
          "causal_write": True, "a_param": "logit", "chunk_len": CHUNK,
          "matrix_sea": True, "write_mode": mode}
    return V.build(CKPT, overrides=ov)[0]


def set_a(m, a_val):
    lg = math.log(a_val / (1.0 - a_val))
    with torch.no_grad():
        for c in m.sea_cells:
            c.a_vec_param().fill_(lg)


def state_of(m, prompt):
    ids = torch.tensor([V.encode(prompt, V.STOI) + [2]], device=V.DEV)
    st = None
    with torch.no_grad():
        for s0 in range(0, ids.shape[1], CHUNK):
            _, st = m(ids[:, s0:s0 + CHUNK], None, state_in=st, return_state=True)
    return st[0][0].float()          # [n, ds, ds]


def rank_stats(m, rows):
    ranks, s21, mx = [], [], 0.0
    for x in rows:
        M = state_of(m, x["prompt"])
        mx = max(mx, float(M.abs().max()))
        for i in range(M.shape[0]):
            sv = torch.linalg.svdvals(M[i])
            sn = sv / (sv[0] + 1e-12)
            ranks.append(int((sn > RANK_FRAC).sum()))
            s21.append(float(sn[1]) if len(sn) > 1 else 0.0)
    return {"rank_mean": round(statistics.mean(ranks), 2),
            "rank_max": int(max(ranks)),
            "sigma2_over_1": round(statistics.mean(s21), 4),
            "max_abs": round(mx, 3)}


def main():
    rows = [json.loads(x) for x in open(DATA, encoding="utf-8")][:N]
    out = {"experiment": "P0.27 前置 A：写入模式 × a 的 rank 探针（零训练）",
           "ckpt": os.path.basename(CKPT), "n_samples": N, "chunk": CHUNK,
           "rank_frac": RANK_FRAC, "grid": {}, "gate": {}}
    for mode in MODES:
        m = build(mode)
        out["grid"][mode] = {}
        for a_val in A_VALUES:
            set_a(m, a_val)
            st = rank_stats(m, rows)
            out["grid"][mode]["a=%g" % a_val] = st
            print("%-5s a=%-6g rank_mean=%.2f rank_max=%d s2/s1=%.4f max|M|=%.3f"
                  % (mode, a_val, st["rank_mean"], st["rank_max"],
                     st["sigma2_over_1"], st["max_abs"]), flush=True)
        del m
        torch.cuda.empty_cache()

    best, best_key = -1, None
    for mode in MODES:
        for k, st in out["grid"][mode].items():
            if st["rank_max"] > best:
                best, best_key = st["rank_max"], "%s|%s" % (mode, k)
    out["gate"] = {"best_rank_max": best, "best_cell": best_key,
                   "pass": bool(best >= 8),
                   "rule": "存在至少一格 rank(M) ≥ 8 才继续 B/C 与训练"}
    json.dump(out, open(os.path.join(RUNS, "v2_p0_27_rank_probe.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out["gate"], ensure_ascii=False))


if __name__ == "__main__":
    main()
