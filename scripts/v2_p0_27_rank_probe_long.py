"""P0.27 前置 A 的补充：长度受控的 rank 网格（因为 A 的「前 30 条」被短样本主导）。

v2_p0_23_train.jsonl 前 30 条的中位数只有 58 token、19/30 <100 token（一半是 cc2easy），
而 rank(M) 随 token 数增长（外积方向越多）——所以 A 的 12 格在长样本上会低估。

本脚本按 16A 三档（166/299/499，各 10 条）重算写入模式 × a 的 rank/σ₂σ₁，
作为「A 是否真的失败」的长度受控判据。

产物：runs/v2_p0_27_rank_probe_long.json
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

CKPT = os.path.join(RUNS, "v2_p0_26_matrix_last.pt")
CHUNK = 50
N_PER_TIER = 10
MODES = ["mean", "inst", "diff"]
A_VALUES = [0.5, 0.99, 0.999]
TIERS = ((8, "166"), (16, "299"), (28, "499"))
RANK_FRAC = 0.01


def rank_stats(m, sub):
    ranks, s21 = [], []
    for x in sub:
        ids = torch.tensor([V.encode(x["prompt"], V.STOI) + [2]], device=V.DEV)
        st = None
        with torch.no_grad():
            for s0 in range(0, ids.shape[1], CHUNK):
                _, st = m(ids[:, s0:s0 + CHUNK], None, state_in=st, return_state=True)
        M = st[0][0].float()
        for i in range(M.shape[0]):
            sv = torch.linalg.svdvals(M[i])
            sn = sv / (sv[0] + 1e-12)
            ranks.append(int((sn > RANK_FRAC).sum()))
            s21.append(float(sn[1]) if len(sn) > 1 else 0.0)
    return {"rank_mean": round(statistics.mean(ranks), 2), "rank_max": int(max(ranks)),
            "sigma2_over_1": round(statistics.mean(s21), 4), "n": len(ranks)}


def main():
    r16, _ = V.load_anchors()
    tiers = {name: [s for s in r16 if s["tier"] == tier][:N_PER_TIER]
             for tier, name in TIERS}
    out = {"experiment": "P0.27 前置 A 补充：长度受控的 rank 网格",
           "ckpt": os.path.basename(CKPT), "n_per_tier": N_PER_TIER,
           "note": "A 的指定数据（前 30 条）中位数 58 token、19/30 <100 token；本表按 166/299/499 分档",
           "grid": {}}
    for mode in MODES:
        m = V.build(CKPT, overrides={
            "affine_state": True, "persist_state": True, "state_mode": "closed_form",
            "causal_write": True, "a_param": "logit", "chunk_len": CHUNK,
            "matrix_sea": True, "write_mode": mode})[0]
        out["grid"][mode] = {}
        for a_val in A_VALUES:
            lg = math.log(a_val / (1.0 - a_val))
            with torch.no_grad():
                for c in m.sea_cells:
                    c.a_vec_param().fill_(lg)
            row = {}
            for name in ("166", "299", "499"):
                row[name] = rank_stats(m, tiers[name])
            out["grid"][mode]["a=%g" % a_val] = row
            print("%-5s a=%-6g 166=%s 299=%s 499=%s" % (
                mode, a_val,
                "%s/%s" % (row["166"]["rank_mean"], row["166"]["rank_max"]),
                "%s/%s" % (row["299"]["rank_mean"], row["299"]["rank_max"]),
                "%s/%s" % (row["499"]["rank_mean"], row["499"]["rank_max"])), flush=True)
        del m
        torch.cuda.empty_cache()

    best = max((v["rank_max"], "%s|a=%s|%s" % (mode, k.split("=")[1], t))
               for mode, cells in out["grid"].items()
               for k, tiers_ in cells.items() for t, v in tiers_.items())
    out["gate_long"] = {"best_rank_max": best[0], "cell": best[1],
                        "pass_by_max": bool(best[0] >= 8)}
    json.dump(out, open(os.path.join(RUNS, "v2_p0_27_rank_probe_long.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out["gate_long"], ensure_ascii=False))


if __name__ == "__main__":
    main()
