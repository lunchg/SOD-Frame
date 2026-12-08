"""V2.0 · gate 修复 500 步验证：汇总监控曲线 + 三条判据。

读 runs/v2gate_500_report.json（p5d3c10_run.py --gate-fix 的输出），写
runs/v2_gate_fix_500.json：每 50 步的 alpha_r / gate / ‖R‖/‖H‖ / wq·wv 梯度 / CE / L_state，
三条判据的逐条判定，以及下一步分支建议。

usage: python v2_gate_fix_report.py
"""
from __future__ import annotations

import json
import os
import sys

RUNS = r"D:\SeaCoT\runs"
SRC = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RUNS, "v2gate_500_report.json")
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(RUNS, "v2_gate_fix_500.json")
LABEL = sys.argv[1] if len(sys.argv) > 1 else "gate 修复 500 步验证（0.25OC，LR 5e-5）"

BASELINE = {          # measured on ckpt_p5d3c10_G4800.pt (diag3 supplementary, pre-fix)
    "alpha_r": -3.9359, "gate": 0.01915, "R_over_H_gated": 0.00263,
    "wq_over_wv": 0.00059, "note": "G·4800 实测：gate 0.019、门控后 R/H 0.26%、wq/wv 5.9e-4",
}


def main():
    r = json.load(open(SRC, encoding="utf-8"))
    curve = r["curve"]
    g = r.get("gate_fix", {})
    crit = g.get("criteria", {})
    th = g.get("thresholds", {})

    rows = []
    for c in curve:
        rows.append({
            "step": c["step"],
            "alpha_r": c.get("alpha_r"),
            "gate": c.get("gate"),
            "R_over_H_raw": c.get("R_over_H_raw"),
            "R_over_H_gated": c.get("R_over_H_gated"),
            "wq_grad": c.get("wq_grad"),
            "wv_grad": c.get("wv_grad"),
            "wq_over_wv": c.get("wq_over_wv"),
            "ce": c.get("ce_probe"),
            "ce_train": c.get("ce_train"),
            "l_state": c.get("l_state"),
            "l_s0": c.get("l_s0"),
            "l_write": c.get("l_write"),
            "rank": c.get("rank_mean"),
            "sigma2_over_1": c.get("sigma2_over_1"),
            "S0_cos": c.get("S0_cos"),
            "S8_slot_cos": c.get("S8_slot_cos"),
        })

    # trend of the three judged quantities across the run
    def series(k):
        return [x[k] for x in rows if x[k] is not None]

    first, last = rows[0], rows[-1]
    out = {
        "experiment": "P5d3c12 方案2 · gate 修复 500 步验证（0.25OC，LR 5e-5）",
        "changes_vs_baseline": {
            "alpha_r_init": g.get("alpha_r_init"),
            "aux_state_head": True,
            "lambda_state": g.get("lambda_state"),
            "kept": ["F: cosine token attention tau=0.07", "E2: U centre + renorm",
                     "L_contrast: hinge margin 0.3 (tau=0.1)"],
        },
        "baseline_g4800": BASELINE,
        "criterion": {"gate": th.get("gate"), "R_over_H_gated": th.get("R_over_H_gated"),
                      "wq_over_wv": th.get("wq_over_wv"),
                      "note": "三条全过才扩 0.5OC"},
        "verdict": {"passed": g.get("passed"), "criteria": crit},
        "curve": rows,
        "trend": {
            "alpha_r_first_last": [first.get("alpha_r"), last.get("alpha_r")],
            "gate_first_last": [first.get("gate"), last.get("gate")],
            "R_over_H_gated_first_last": [first.get("R_over_H_gated"),
                                          last.get("R_over_H_gated")],
            "wq_over_wv_first_last": [first.get("wq_over_wv"), last.get("wq_over_wv")],
            "wq_over_wv_min_max": [min(series("wq_over_wv")) if series("wq_over_wv") else None,
                                   max(series("wq_over_wv")) if series("wq_over_wv") else None],
            "ce_first_last": [first.get("ce"), last.get("ce")],
            "l_state_first_last": [first.get("l_state"), last.get("l_state")],
            "ce_max_over_first": (round(max(series("ce")) / first["ce"], 3)
                                  if first.get("ce") and series("ce") else None),
        },
        "state_gates_unchanged": {
            "rank_ge_2": last.get("rank"),
            "sigma2_over_1": last.get("sigma2_over_1"),
            "S0_cos": last.get("S0_cos"),
            "S8_slot_cos": last.get("S8_slot_cos"),
        },
        "next_branch": None,
        "evidence_files": ["runs/v2gate_500_report.json", "runs/v2gate_500_report.md",
                           "runs/_tmp/v2gate_500.log"],
    }
    # branch logic exactly as specified
    ce_ratio = out["trend"]["ce_max_over_first"]
    if not crit.get("gate_gt", False) and (last.get("gate") or 0) < 0.05:
        out["next_branch"] = {
            "branch": "方案1",
            "why": "gate 仍 <0.05（%.4f），说明 -2 的初值也没能打开闸门" % (last.get("gate") or 0),
            "action": "alpha_r init = 0（gate 0.5），前 500 步固定 0.5 再放开",
        }
    elif ce_ratio is not None and ce_ratio > 2.0:
        out["next_branch"] = {
            "branch": "降档",
            "why": "CE 相对首点涨了 %.2fx（>2x），辅助头把任务 loss 顶起来了" % ce_ratio,
            "action": "alpha_r init = -3（gate 0.047）+ 辅助头 lambda = 0.2",
        }
    elif g.get("passed"):
        out["next_branch"] = {
            "branch": "三条全过",
            "action": "重跑线性探针 + state-swap（runs/v2_gate_fix_probe.json）；"
                      "探针 CV 准确率 >0.6 且 swap 输出开始变化 → 扩 0.5OC",
        }
    else:
        failed = [k for k, v in crit.items() if not v]
        out["next_branch"] = {
            "branch": "三条未全过",
            "why": "未通过项：%s" % ", ".join(failed),
            "action": "按实测数据决定：若只有 wq_over_wv 差一点，先看辅助头是否把写入端梯度抬起来；"
                      "若是 gate 或 R/H 差，走方案 1",
        }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"verdict": out["verdict"], "trend": out["trend"],
                      "next_branch": out["next_branch"]}, ensure_ascii=False, indent=2))
    print("written", OUT)


if __name__ == "__main__":
    main()
