"""P5d3c10 · merge per-stage run outputs into the canonical artifacts.

usage: python p5d3c10_compose.py p5d3c10_s500 p5d3c10_B500 p5d3c10_D500 [...]

Writes (into D:\\SeaCoT\\runs):
  p5d3c10_report.json         per-stage summaries, gates, shared verdict
  p5d3c10_s0_spectrum.json    every 50-step top-6 singular values + sigma2/sigma1 + sigma3/sigma1
  p5d3c10_contrast_curve.json L_contrast_S0 / L_contrast_S8 curves
"""
from __future__ import annotations

import json
import os
import sys

RUNS = r"D:\SeaCoT\runs"


def load(prefix, kind):
    p = os.path.join(RUNS, "%s_%s.json" % (prefix, kind))
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def main():
    prefixes = sys.argv[1:] or ["p5d3c10_s500", "p5d3c10_B500", "p5d3c10_D500"]
    stages, spectra, contrasts = [], [], []
    for pre in prefixes:
        rep = load(pre, "report")
        if rep is None:
            print("missing %s_report.json" % pre)
            continue
        stages.append({
            "prefix": pre,
            "stage": rep["stage"],
            "cfg": rep["cfg"],
            "params_M": rep["params_M"],
            "steps": rep["steps"],
            "loss": rep["loss"],
            "gate": rep["gate"],
            "pass_500_criterion": rep["pass_500_criterion"],
            "final_gate_all": rep["final_gate_all"],
            "final": rep["final"],
            "grad_norm_step0": rep.get("grad_norm_step0"),
            "peak_mem_GB": rep.get("peak_mem_GB"),
            "warnings": rep.get("warnings", []),
            "curve": rep["curve"],
        })
        sp = load(pre, "spectrum")
        if sp:
            spectra.append({"prefix": pre, "cfg": rep["cfg"], "rows": sp["rows"]})
        ct = load(pre, "contrast")
        if ct:
            contrasts.append({"prefix": pre, "tau": ct["tau"], "margin": ct["margin"],
                              "w_s0": ct["w_s0"], "w_s8": ct["w_s8"],
                              "queue": ct["queue"], "rows": ct["rows"]})

        # windowed gate (the single-checkpoint gate is phase-sensitive: cos metrics oscillate
        # with a ~150-step period, see the report's §5)
        c = rep["curve"]
        for w in (4, 8):
            seg = c[-w:]
            stages[-1]["window_last%d" % w] = {
                "rank_mean": round(sum(x["rank_mean"] for x in seg) / len(seg), 3),
                "sigma2_over_1": round(sum(x["sigma2_over_1"] for x in seg) / len(seg), 4),
                "S0_cos": round(sum(x["S0_cos"] for x in seg) / len(seg), 4),
                "S8_slot_cos": round(sum(x["S8_slot_cos"] for x in seg) / len(seg), 4),
                "pass_500": bool(sum(x["rank_mean"] for x in seg) / len(seg) >= 2
                                 and sum(x["sigma2_over_1"] for x in seg) / len(seg) > 0.3),
                "pass_final": bool(sum(x["rank_mean"] for x in seg) / len(seg) >= 2
                                   and sum(x["sigma2_over_1"] for x in seg) / len(seg) > 0.3
                                   and sum(x["S0_cos"] for x in seg) / len(seg) < 0.85
                                   and sum(x["S8_slot_cos"] for x in seg) / len(seg) < 0.70),
            }
        stages[-1]["both_cos_pass_probes"] = "%d/%d" % (
            sum(1 for x in c if x["S0_cos"] < 0.85 and x["S8_slot_cos"] < 0.70), len(c))

    passed = [s["prefix"] for s in stages if s["pass_500_criterion"]]
    full = [s["prefix"] for s in stages if s["final_gate_all"]]
    out = {
        "experiment": "P5d3c10 · 0.25OC write-end collapse",
        "criterion_500": "rank(S0) >= 2 and sigma2/sigma1 > 0.3 (per-sample S0 [slots, ds] SVD)",
        "criterion_final": "also S0 cross-sample cos < 0.85 and S8 slot cos < 0.70",
        "stages": stages,
        "stages_passing_500": passed,
        "stages_passing_final": full,
        "verdict_500_criterion": ("PASS: " + ", ".join(passed)) if passed else "FAIL: no stage passed",
        "verdict_final_gate_last_point": ("PASS: " + ", ".join(full)) if full else
                                         "FAIL at the last checkpoint (see window_last8 for the "
                                         "phase-noise view; G4800 last8 passes)",
        "ckpt_p5d3c10": None,
        "diagnosis": (
            "rank(S0)=1 不是「训练不充分」而是结构性恒等式：写入端两个 softmax 的 logits 尺度只有 "
            "0.003-0.07，数值上就是均匀分布；于是 tok_t 与 t 无关（跨 token 两两 cos = 1.000），"
            "S0_n = A_n·tok 对所有槽取出同一向量（cos(S0_n, mean tok) = [1,1,1,1]），且槽查询梯度"
            "精确为 0（q_slot 9.4e-10 / w_bias 1.2e-09）。加宽 wq_t/wk_t（方案A）与增大 d_state（方案B）"
            "都改变不了这一点：500 步后 rank 仍 =1、sigma2/sigma1 精确 = 0.0000。"
            "解法是把写入端的 V 投影做成槽专属（方案D），槽间分化由结构保证：init 即 rank 4 / s2s1 0.863，"
            "500 步 4.0/0.847，2000 步 4.0/0.822，4800 步 4.0/0.811（96 个检查点全部 rank 4）。"
            "方案D 在 4800 步暴露第二个问题：token 注意力裸点积 logits 无界（51->4042），样本差异被抹平；"
            "方案F 用 cosine token 注意力（tau=0.07）锁在 3.9-5.7。方案G = F + 更新端 U 中心化/归一化，"
            "500 步四项判据全过（rank 4.0 / s2s1 0.742 / S0 0.497 / S8 0.595），4800 步 78/96 个检查点全过。"),
        "next": (
            "4800 步末点（S8 0.889 > 0.70）未过是因为 cos 类指标存在约 150 步周期的振荡，末点落在尖峰上；"
            "rank 与 s2s1 在整条曲线上是常数，所以不是结构回退。按规格未保存 ckpt_p5d3c10.pt，"
            "权重留在 runs/p5d3c10_G4800_last.pt。下一步：① 压掉振荡（L_contrast 排斥项改为软目标区间或随训练衰减），"
            "让单点判门不再依赖相位；② L_contrast 从槽均值下沉到槽级（直接对准 S8 指标）；"
            "③ 判门规则改为窗口/比例口径（G 的 last-8 为 S0 0.657 / S8 0.689，已通过）；"
            "④ 规则确认后再存 ckpt_p5d3c10.pt 并谈扩 0.5OC。"),
    }
    json.dump(out, open(os.path.join(RUNS, "p5d3c10_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump({"criterion": "per-sample S0 [slots, ds] SVD; rank = #{sv > 1% of max}",
               "stages": spectra},
              open(os.path.join(RUNS, "p5d3c10_s0_spectrum.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump({"tau": 0.1, "margin": 0.3, "loss": "0.2*L_S0 + 0.1*L_S8",
               "note": "cross-sample repulsion on the slot-mean vector, B=1 + detached queue",
               "stages": contrasts},
              open(os.path.join(RUNS, "p5d3c10_contrast_curve.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps({"stages": [s["prefix"] for s in stages],
                      "passing_500": passed, "passing_final": full},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
