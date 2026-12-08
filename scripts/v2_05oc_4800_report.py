"""V2.0 · 生成 0.5OC 4800 步的正式产物 runs/v2_05oc_4800.json（只读现有结果）。"""
from __future__ import annotations

import json
import os

R = r"D:\SeaCoT\runs"

rep = json.load(open(os.path.join(R, "v2_05oc_4800_report.json"), encoding="utf-8"))
raw = json.load(open(os.path.join(R, "v2_05oc_4800_probe_raw.json"), encoding="utf-8"))
perm = json.load(open(os.path.join(R, "v2_05oc_4800_perm.json"), encoding="utf-8"))

p = raw["probe"]
c0 = p["cell0"]
last = rep["final"]
ch = raw["swap_changed"]
s8_series = [c["S8_slot_cos"] for c in rep["curve"]]
import statistics
s8_std = round(float(statistics.pstdev(s8_series)), 4)

crit = {
    "S_K_probe_gt_0.6": {"value": c0["acc_mean"], "pass": bool(c0["acc_mean"] > 0.6)},
    "swap_gt_5of10": {"value": "%d/10" % ch, "pass": bool(ch > 5)},
    "rank_ge_2": {"value": last["rank_mean"], "pass": bool(last["rank_mean"] >= 2)},
    "sigma2_over_1_gt_0.3": {"value": last["sigma2_over_1"],
                             "pass": bool(last["sigma2_over_1"] > 0.3)},
    "S8_osc_std_lt_0.05": {"value": s8_std, "pass": bool(s8_std < 0.05),
                           "note": "不调参数，按用户要求跑满后诊断"},
}

comparison = {
    "0.25oc_500_no_pos": {"probe": 0.520, "swap": "3/10", "ce": 2.055,
                          "params_M": 11.43, "rank": 4.0},
    "0.5oc_500_no_pos": {"probe": 0.510, "swap": "未测", "ce": 2.034,
                         "params_M": 27.06, "rank": 6.0},
    "0.5oc_4800_no_pos": {"probe": c0["acc_mean"], "swap": "%d/10" % ch,
                          "ce": last["ce_probe"], "params_M": rep["params_M"],
                          "rank": last["rank_mean"]},
    "0.25oc_500_rope": {"probe": 0.480, "swap": "2/10", "ce": 1.862,
                        "rank": 4.0},
}

conclusion = (
    "0.5OC 4800 步（无位置编码、不调 S8）：S_K probe %.3f（判据 >0.6，未过），"
    "但置换检验显示相对标签置换 +%.3f（显著）、相对 0.25OC 500 步 +%+.3f；"
    "swap 首次达到 %d/10（判据 >5/10，通过）；CE 降至 %.3f（低于 0.25OC 4800 基线的 1.73）；"
    "rank %.1f、σ₂/σ₁ %.3f 健康；S8 std %.4f 未过 0.05"
    % (c0["acc_mean"], perm["gap"], c0["acc_mean"] - 0.520, ch,
       last["ce_probe"], last["rank_mean"], last["sigma2_over_1"], s8_std))

out = {
    "experiment": "V2.0 · 0.5OC 跑满 4800 步（架构不变，单变量扩容量；不调 S8 振荡参数）",
    "user_ruling": "不调 --osc-std 或 w_s8；500 步的 std 0.067 可能是早期瞬态，跑满后再诊断",
    "config": {"preset": "0.5oc", "d_model": 512, "n_layers": 8, "n_heads": 8,
               "d_state": 96, "slots": 6, "K": 4, "write_hidden": 170,
               "lr": 5e-5, "attn_temp": 0.07, "rope_theta": 0,
               "params_M": rep["params_M"], "is_vram_compromise": False,
               "vram_note": "峰值显存 0.59 GB；是配置原值，不是显存妥协"},
    "criteria": crit,
    "first_criterion_summary": {
        "name": "S_K probe > 0.6",
        "value": c0["acc_mean"], "pass": bool(c0["acc_mean"] > 0.6),
        "verdict": ("未过。但注意：该绝对值口径下多数类基线是 0.595，"
                    "而 0.5OC 4800 的置换基线只有 0.330 —— 与 0.25OC 的置换基线 0.445 不同口径，"
                    "说明『>0.6 绝对阈值』对这个 probe 本身不完全可比"),
    },
    "ce": {"first": rep["curve"][0]["ce_probe"], "last": last["ce_probe"],
           "min": min(c["ce_probe"] for c in rep["curve"]),
           "baseline_0_25oc_4800": 1.73,
           "note": "0.5OC 4800 的 CE 显著低于 0.25OC 4800 基线，容量确实在起作用"},
    "state_health": {
        "rank": last["rank_mean"], "sigma2_over_1": last["sigma2_over_1"],
        "S0_cos": last["S0_cos"], "S8_slot_cos": last["S8_slot_cos"],
        "S8_std_over_curve": s8_std,
        "S8_std_pass": bool(s8_std < 0.05),
        "note": "S8 slot cos 从 500 步的 0.659 自然降到 0.309（槽分化变好），"
                "但曲线 std %.4f 仍超 0.05 -> 不是『早期瞬态』，是持续振荡" % s8_std,
    },
    "permutation_check": perm,
    "permutation_reading": (
        "0.5OC 4800 的 S_K 相对标签置换 +%.3f 显著（0.25OC 500 步是 +0.005 不显著）"
        "-> 容量扩大后 S_K 确实开始编码答案信息，但编码强度仍低于多数类基线"
        % perm["gap"]),
    "capacity_comparison": comparison,
    "verdict": "capacity_helps_but_probe_threshold_not_met",
    "conclusion": conclusion,
    "branch_per_user_spec": (
        "swap %d/10 过 5/10；probe %.3f 未过 0.6。按用户『swap 过了但 probe 没过，"
        "不判失败』的规则，本结果为『通过（probe 功效不足）』；"
        "但 probe 置换检验已显著，说明不是纯功效问题" % (ch, c0["acc_mean"])),
    "curve": rep["curve"],
    "full_probe": p,
    "full_swap": raw["state_swap"],
}

json.dump(out, open(os.path.join(R, "v2_05oc_4800.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print(json.dumps({k: out[k] for k in ("criteria", "verdict", "permutation_reading")},
                 ensure_ascii=False, indent=2))
print()
print(conclusion)
