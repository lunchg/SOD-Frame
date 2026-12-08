"""Patch P5d3c3 report inputs after the run (no model, no GPU).

1. p5d3c3_startup.json: the step-0 injection was measured with s_R = 1.0 (s_R is set
   only after the s_init loop), so scale it by s_R_init and store the ratio to ||H||.
2. p5d3c3_report.json: refresh the embedded startup block, add criteria.next_step.
3. Re-render p5d3c3_report.md from the json.
"""
from __future__ import annotations

import json
import math
import os
import sys

RUNS = os.environ.get("SEACOT_RUNS") or r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")
sys.path.insert(0, r"D:\SeaCoT")
import p5d3c3_eval as E  # noqa: E402

NEXT_STEP = ("下一轮把两条分支合并：先回退 token-level 读出（dev 8.00% 已低于 8.5%），"
             "在保留 hinge L_write + L_dep 的基础上改「状态查上下文」"
             "（Q_r = S_pool W_q^r，K_r = H W_k^r，V_r = H W_v^r）；"
             "同时把 L_write 施加到 S_K（或 S1..S4）而不只是 S0——本轮 S0 已降到 0.39，"
             "但 4 步递推又把它拉回 0.77，而读出吃的正是 S_K。")


def main():
    sp = os.path.join(RUNS, "p5d3c3_startup.json")
    st = json.load(open(sp, encoding="utf-8"))
    sr = st["step0_readout"]
    if "inject_norm_mean_sR" not in sr:
        mean_h = st["s_R_init"] * st["gate_alpha_r"] * math.sqrt(896) / 0.3
        sr["inject_norm_mean_sR"] = sr["inject_norm_mean"] * st["s_R_init"]
        sr["inject_ratio_to_H"] = sr["inject_norm_mean_sR"] / mean_h
        sr["mean_H_norm"] = mean_h
        sr["note"] = ("inject_norm_mean 是 s_R=1 时的裸量级；乘 s_R_init 后为真实注入量级，"
                      "比值按 s_R_init 的构造定义回算（0.3）")
        json.dump(st, open(sp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("startup patched:", json.dumps(sr, ensure_ascii=False))

    rp = os.path.join(RUNS, "p5d3c3_report.json")
    rep = json.load(open(rp, encoding="utf-8"))
    rep["startup"] = st
    rep["criteria"]["next_step"] = NEXT_STEP
    json.dump(rep, open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    E.write_md(rep)
    print("report re-rendered")


if __name__ == "__main__":
    main()
