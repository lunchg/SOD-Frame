"""Recompute the P5d3c5 verdict text (the eval run ended before filling the branch) and
re-render p5d3c5_report.md from p5d3c5_report.json. No model, no GPU."""
from __future__ import annotations

import json
import os
import sys

RUNS = os.environ.get("SEACOT_RUNS") or r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")
sys.path.insert(0, r"D:\SeaCoT")
import p5d3c5_eval as E  # noqa: E402


def main():
    rp = os.path.join(RUNS, "p5d3c5_report.json")
    rep = json.load(open(rp, encoding="utf-8"))
    crit, ss, cf2 = rep["criteria"], rep["state_stats"], rep["cf2"]
    fails = []
    if not crit["c1_cf2_multi"]["pass"]:
        if crit["c5_beta"]["pass"]:
            fails.append("CF2 平均 <2.5pp 但 beta 消融 n10 显著增大 → 显式路径已扛答案、辅助头功多，"
                         "下一轮放大 beta 课程终值到 0.5")
        else:
            fails.append("CF2 平均 <2.5pp 且 beta 消融 n10 几乎不变 → 答案仍走 W_q^r 没进注入通路，"
                         "下一轮 lambda_state→0.3 或改双塔")
    if not crit["c2_dev"]["pass"]:
        fails.append("dev acc <11% → lambda_state 伤主任务，降 0.05 或去")
    if not crit["c3_level_cos"]["pass"]:
        fails.append("S_k cos 回升 → lambda_write→0.8")
    if not crit["c4_ar_ent"]["pass"]:
        fails.append("A_r 熵 <0.4 → tau 课程再压低或加 L_ar_ent 权重")
    if not crit["c5_beta"]["pass"]:
        if ss["beta"] > 2:
            fails.append("beta 末值 >2 但 CF2 不显著 → 拆 H' 注入，beta·R_state 与 R_ctx "
                         "分别注不同残差通道")
        else:
            ratio = ss.get("beta_state_norm_ratio") or 0.0
            scale = (ss["beta"] / ratio) if ratio else 0.0
            fails.append(
                "β 显式通路量级不足：‖β·R_state‖/‖R_ctx‖=%.4f（β 末值 %.3f 已被 CE 压到 0.3 以下，"
                "消融 n10 只 %+.1f 对）→ 下一轮给 R_ctx 与 R_state 各自 RMSNorm 后再相加"
                "（β=0.3 才是真的 30%%），或按 ‖R_ctx‖/‖R_state‖≈%.0f 把 β 初值标定到 ~%.0f 并冻结更久"
                % (ratio, ss["beta"], cf2["beta_ablation_gain_n10"], scale, 0.3 * scale))
    if crit["all_pass"]:
        crit["verdict"] = "五条全过 → 进 P5d3c6（重跑 P5d2 全套诊断，确认 CV 探针随 k 上升）"
    else:
        crit["verdict"] = "不全过 → 不换 1.5B；分支：" + "；".join(fails)
    json.dump(rep, open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    E.write_md(rep)
    print(crit["verdict"])


if __name__ == "__main__":
    main()
