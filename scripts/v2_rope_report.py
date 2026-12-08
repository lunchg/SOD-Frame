"""V2.0 · 把 RoPE 500 步的对比整理成正式产物 runs/v2_rope_500.json（只读取现有结果）。"""
from __future__ import annotations

import json
import os

R = r"D:\SeaCoT\runs"

raw = json.load(open(os.path.join(R, "v2_rope_500_raw.json"), encoding="utf-8"))
rep = json.load(open(os.path.join(R, "v2rope_500_report.json"), encoding="utf-8"))
p, s = raw["probe"], raw["state_swap"]
c0 = p["cell0"]
ch = raw["swap_changed"]
last = rep["final"]

BASE = {"probe_cell0": 0.520, "probe_11": 0.420, "swap_changed": 3, "swap_total": 10,
        "ce_last": 2.055, "rank": 4.0, "sigma2_over_1": 0.818,
        "name": "0.25OC 无位置编码 500 步（v2gate_sk_500）"}
ROPE = {"probe_cell0": c0["acc_mean"], "probe_11": p["first_char_11class"]["acc_mean"],
        "swap_changed": ch, "swap_total": 10, "ce_last": last["ce_probe"],
        "rank": last["rank_mean"], "sigma2_over_1": last["sigma2_over_1"],
        "name": "0.25OC + RoPE(10000) 500 步（本轮）"}

crit_probe = bool(ROPE["probe_cell0"] > 0.57)
crit_swap = bool(ch > 5)

conclusion = (
    "位置编码不是瓶颈：RoPE 版 probe %.3f（无位置 %.3f，差 %+.3f）、swap %d/10（无位置 3/10），"
    "两项都没达到判据（probe>0.57 或 swap>5/10）且都变差 -> S_K 编码问题在容量/读出，"
    "不是缺位置编码；V2.0 不应把加 RoPE 当作第一优先"
    % (ROPE["probe_cell0"], BASE["probe_cell0"],
       ROPE["probe_cell0"] - BASE["probe_cell0"], ch))

out = {
    "experiment": "V2.0 · RoPE 对比实验（0.25OC + RoPE，500 步；L1 唯一破例）",
    "why_break_rule": (
        "位置编码是「补基础组件」而非「优化组件」；纯推理测不出——"
        "给无位置编码的模型加 RoPE 不重训 = 位置参数未适配，推理必崩，必须重训验证"),
    "implementation": {
        "where": "SelfAttention Q/K（sod_layer.py）",
        "type": "标准 RoPE，相邻偶数/奇数维成对旋转",
        "theta": 10000,
        "trainable_params_added": 0,
        "verification": {
            "identical_content_score_spread_no_pos": 0.0,
            "identical_content_score_spread_rope": 2.7948,
            "relative_distance_purity": 0.0,
            "note": ("同内容下无位置编码所有位置分数完全相等（0.000000）、RoPE 产生 2.795 差异；"
                     "且 RoPE 分数严格只依赖相对距离（s(0,3)==s(2,5)，差 0.000000）"),
        },
    },
    "config": {"preset": "0.25oc", "d_model": 384, "n_layers": 6, "d_state": 64,
               "slots": 4, "write_hidden": 128, "attn_temp": 0.07, "lr": 5e-5,
               "rope_theta": 10000,
               "everything_else": "与 0.25OC 无位置版 500 步完全一致（C1修正版 + C2 保留）"},
    "comparison": {"baseline_no_pos": BASE, "rope": ROPE,
                   "delta_probe": round(ROPE["probe_cell0"] - BASE["probe_cell0"], 4),
                   "delta_swap": ch - BASE["swap_changed"],
                   "delta_ce": round(ROPE["ce_last"] - BASE["ce_last"], 4)},
    "criteria": {"probe_gt_0_57": {"value": ROPE["probe_cell0"], "pass": crit_probe},
                 "swap_gt_5of10": {"value": "%d/10" % ch, "pass": crit_swap},
                 "either_passes": bool(crit_probe or crit_swap)},
    "verdict": "position_encoding_is_NOT_the_bottleneck",
    "conclusion": conclusion,
    "full_probe": p,
    "full_swap": s,
    "state_health": {"rank": last["rank_mean"], "sigma2_over_1": last["sigma2_over_1"],
                     "S0_cos": last["S0_cos"], "S8_slot_cos": last["S8_slot_cos"],
                     "osc_ok": rep["gate"]["osc_ok"],
                     "osc_std": rep["gate"]["osc_S8_std"]},
    "next_implication": (
        "按用户分支：位置编码不是瓶颈 -> S_K 编码问题在容量/读出。"
        "0.5OC 4800 步（无位置编码）是当前基底的完整结论，继续跑不算白跑"),
}

json.dump(out, open(os.path.join(R, "v2_rope_500.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)

print(json.dumps({"delta_probe": out["comparison"]["delta_probe"],
                  "delta_swap": out["comparison"]["delta_swap"],
                  "criteria": out["criteria"], "verdict": out["verdict"]},
                 ensure_ascii=False, indent=2))
print()
print(conclusion)
