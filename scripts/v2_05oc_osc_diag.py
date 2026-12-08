"""V2.0 · S8 振荡诊断（不调振荡参数；只做测量，不改 0.5OC 配置）

三项：
  1) LR 敏感性：用 LR 2e-5 从随机初始化重训 500 步，报 S8 std 是否 <0.05
     （与 0.5OC 500 步 LR 5e-5 的 std 0.067 对照）
  2) 梯度冲突：在 ckpt_v2_05oc_4800 上分别对 L_state / L_contrast / L_ar 单独 backward，
     报三项梯度范数，看是否有单项主导（>10 倍）
  3) 层间差异：报两个海流块（layer 3 与 layer 6）各自的 S8 slot cos 及其 std

结论三选一：LR 主因 / 梯度冲突主因 / 层结构问题。

写 runs/v2_05oc_osc_diag.json。
usage: python v2_05oc_osc_diag.py [--skip-lr]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402
from sod_layer import SODModel          # noqa: E402

CKPT4800 = os.path.join(RUNS, "v2_05oc_4800_last.pt")
OUT = os.path.join(RUNS, "v2_05oc_osc_diag.json")
REP4800 = os.path.join(RUNS, "v2_05oc_4800_report.json")
REP500 = os.path.join(RUNS, "v2_05oc_500_report.json")
LR_CTRL_REPORT = os.path.join(RUNS, "v2_05oc_500_lr2e5_report.json")

PROBE_N = 24
N_GRAD = 6


# ---------------------------------------------------------------- 共同工具
def slot_cos_of(S):
    """S: [1, slots, ds] -> 槽间平均 cos（跨槽，不是跨样本）。"""
    v = S[0].float()
    vn = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
    C = vn @ vn.T
    m = C.shape[0]
    if m < 2:
        return 0.0
    return float((C.sum() - m) / (m * (m - 1)))


def probe_per_cell(eng, rows, n=PROBE_N):
    """对每个 sea cell 分别记录 S8 slot-cos / S0 slot-cos，返回逐块列表。"""
    n_cells = len(eng.model.sea_cells)
    per_cell = [{"S8": [], "S0": []} for _ in range(n_cells)]
    with torch.no_grad():
        for r in rows[:n]:
            ids = torch.tensor([eng.encode(r["prompt"]) + [2]], device="cuda")
            eng.model(ids)
            for ci, c in enumerate(eng.model.sea_cells):
                st = c._saved["states"]
                per_cell[ci]["S8"].append(slot_cos_of(st[-1]))
                per_cell[ci]["S0"].append(slot_cos_of(st[0]))
    return per_cell


# ---------------------------------------------------------------- 2) 梯度冲突
def grad_conflict(eng, rows, lam_state=0.2, lam_ar=0.05, w_s0=0.2, w_s8=0.1):
    """分别对三项损失 backward，量各自梯度范数（权重已乘上，是"实际作用量"）。"""
    from p5d3c10_run import contrast_terms, slot_mean_norm   # noqa: E402

    model = eng.model
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]

    def zero():
        for p in params:
            p.grad = None

    def collect():
        tot = 0.0
        for p in params:
            if p.grad is not None:
                tot += float((p.grad.detach() ** 2).sum())
        return tot ** 0.5

    out = {}
    queue = []

    # 先跑一批样本缓存 queue（contrast 需要队列锚点）
    for r in rows:
        ids = torch.tensor([eng.encode(r["prompt"]) + [2] + eng.encode(r["answer"]) + [2]],
                           device="cuda")
        with torch.no_grad():
            model(ids)
        c0 = model.sea_cells[0]
        st = c0._saved.get("states")
        if st is not None:
            queue.append((slot_mean_norm(st[0]).detach(), slot_mean_norm(st[-1]).detach()))
    queue = queue[-8:]

    # --- L_state（挂 S_K，λ=0.2）
    zero()
    ls_total = 0.0
    cnt = 0
    for r in rows[:N_GRAD]:
        p_ = eng.encode(r["prompt"]) + [2]
        a_ = eng.encode(r["answer"]) + [2]
        ids = torch.tensor([p_ + a_], device="cuda")
        labels = torch.tensor([[-100] * len(p_) + a_], device="cuda")
        model(ids, labels)
        tgt = labels[0][labels[0] != -100]
        for c in model.sea_cells:
            if getattr(c, "w_lm_state", None) is None:
                continue
            rs = c._saved["S"].mean(dim=1)
            logits_s = c.w_lm_state(rs)[0]
            ls_total = ls_total + F.cross_entropy(
                logits_s.unsqueeze(0).expand(tgt.numel(), -1), tgt)
        cnt += 1
    if cnt:
        (lam_state * ls_total / cnt).backward()
        out["L_state"] = round(collect(), 4)
    else:
        out["L_state"] = None

    # --- L_contrast（w_s0=0.2, w_s8=0.1）
    zero()
    lc_total = None
    for r in rows[:N_GRAD]:
        p_ = eng.encode(r["prompt"]) + [2]
        a_ = eng.encode(r["answer"]) + [2]
        ids = torch.tensor([p_ + a_], device="cuda")
        labels = torch.tensor([[-100] * len(p_) + a_], device="cuda")
        model(ids, labels)
        lc0, lc8, _ = contrast_terms(model, queue, 0.1, 0.3)
        term = w_s0 * lc0 + w_s8 * lc8
        lc_total = term if lc_total is None else lc_total + term
    if lc_total is not None:
        (lc_total / N_GRAD).backward()
        out["L_contrast"] = round(collect(), 4)
    else:
        out["L_contrast"] = None

    # --- L_ar（λ=0.05，修正版：压答案位置熵）
    zero()
    lar_total = None
    for r in rows[:N_GRAD]:
        p_ = eng.encode(r["prompt"]) + [2]
        a_ = eng.encode(r["answer"]) + [2]
        ids = torch.tensor([p_ + a_], device="cuda")
        labels = torch.tensor([[-100] * len(p_) + a_], device="cuda")
        model(ids, labels)
        n_ans = len(a_)
        terms = []
        for c in model.sea_cells:
            lg = c._saved.get("A_r_logits")
            if lg is None:
                continue
            pa = torch.softmax(lg[0, -n_ans:, :], dim=-1)
            ent = -(pa.clamp_min(1e-30).log() * pa).sum(-1).mean()
            terms.append(torch.clamp(ent - 0.5 * float(np.log(lg.shape[-1])), min=0.0))
        if terms:
            t = sum(terms) / len(terms)
            lar_total = t if lar_total is None else lar_total + t
    if lar_total is not None:
        (lam_ar * lar_total / N_GRAD).backward()
        out["L_ar"] = round(collect(), 4)
    else:
        out["L_ar"] = None

    zero()
    model.eval()
    keys = ["L_state", "L_contrast", "L_ar"]
    vals = {k: out[k] for k in keys if out.get(k)}
    out["max_over_min"] = (round(max(vals.values()) / min(vals.values()), 3)
                           if len(vals) > 1 and min(vals.values()) > 0 else None)
    out["dominant"] = max(vals, key=lambda k: vals[k]) if vals else None
    return out


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-lr", action="store_true")
    args = ap.parse_args()

    dev = D.load(os.path.join(RUNS, "simple_dev.jsonl"))

    # ---- 3) 层间差异
    print("== 3) per-cell (layer) S8 slot cos")
    eng = D.Engine(CKPT4800)
    per_cell = probe_per_cell(eng, dev)
    cell_rows = []
    for ci, pc in enumerate(per_cell):
        layer = 2 + 3 * ci                  # sea_every_n=3 -> layer 3, 6（1-based）
        s8_mean = round(float(np.mean(pc["S8"])), 4)
        s8_std = round(float(np.std(pc["S8"])), 4)
        cell_rows.append({"cell": ci, "layer_1based": layer,
                          "S8_slot_cos_mean": s8_mean,
                          "S8_slot_cos_std_across_samples": s8_std,
                          "S0_slot_cos_mean": round(float(np.mean(pc["S0"])), 4)})
        print("   cell%d (layer %d): S8 cos mean %.4f  std %.4f | S0 cos %.4f"
              % (ci, layer, s8_mean, s8_std, cell_rows[-1]["S0_slot_cos_mean"]), flush=True)

    # 训练曲线里的 S8 std（跨时间）——这才是振荡的定义
    rep = json.load(open(REP4800, encoding="utf-8"))
    s8_series = [c["S8_slot_cos"] for c in rep["curve"]]
    s8_std_time = round(float(statistics.pstdev(s8_series)), 4)
    s8_jumps = [abs(s8_series[i + 1] - s8_series[i]) for i in range(len(s8_series) - 1)]
    print("   training-curve S8 std over time = %.4f, max jump = %.4f"
          % (s8_std_time, max(s8_jumps)), flush=True)

    # ---- 2) 梯度冲突
    print("== 2) gradient conflict (L_state / L_contrast / L_ar)")
    gc = grad_conflict(eng, dev[:N_GRAD * 4])
    print("   ", json.dumps(gc, ensure_ascii=False), flush=True)

    # ---- 1) LR 敏感性（读外部跑的 LR 2e-5 报告）
    lr_res = None
    if os.path.exists(LR_CTRL_REPORT):
        lr_rep = json.load(open(LR_CTRL_REPORT, encoding="utf-8"))
        s8s = [c["S8_slot_cos"] for c in lr_rep["curve"]]
        lr_res = {
            "lr": 2e-5, "steps": lr_rep["steps"],
            "S8_std_over_time": round(float(statistics.pstdev(s8s)), 4),
            "S8_final": lr_rep["final"]["S8_slot_cos"],
            "S8_max": round(float(max(s8s)), 4),
            "pass_lt_0_05": bool(statistics.pstdev(s8s) < 0.05),
            "ce_final": lr_rep["final"]["ce_probe"],
        }
        print("   LR 2e-5: S8 std %.4f (pass=%s), CE %.4f"
              % (lr_res["S8_std_over_time"], lr_res["pass_lt_0_05"], lr_res["ce_final"]),
              flush=True)
    else:
        print("   LR 2e-5 report not found -> run it separately", flush=True)

    # ---- 结论三选一
    lr_fix = bool(lr_res and lr_res["pass_lt_0_05"])
    grad_dom = bool(gc.get("max_over_min") and gc["max_over_min"] > 10)
    cell_gap = None
    if len(cell_rows) >= 2:
        cell_gap = round(abs(cell_rows[0]["S8_slot_cos_mean"]
                             - cell_rows[1]["S8_slot_cos_mean"]), 4)

    if lr_fix:
        cause = "LR"
        one_line = ("LR 是主因：LR 2e-5 的 S8 std %.4f < 0.05（5e-5 为 %.4f），"
                    "降 LR 即可收敛振荡" % (lr_res["S8_std_over_time"], s8_std_time))
        branch = "LR 2e-5 重训 4800 步，S8 std <0.05 后扩 1.0OC"
    elif grad_dom:
        cause = "GRADIENT_CONFLICT"
        one_line = ("梯度冲突是主因：%s 主导，max/min = %.2f > 10"
                    % (gc["dominant"], gc["max_over_min"]))
        branch = "降 λ_contrast 到 0.2 重训 500 步验证"
    elif cell_gap is not None and cell_gap > 0.15:
        cause = "LAYER_STRUCTURE"
        one_line = ("层结构是主因：两个海流块 S8 cos 相差 %.4f（cell0 %.4f vs cell1 %.4f），"
                    "只有一块振荡" % (cell_gap, cell_rows[0]["S8_slot_cos_mean"],
                                     cell_rows[1]["S8_slot_cos_mean"]))
        branch = "试 6 层配置（d_model 512 / 6 层 / d_state 96 / slots 6）"
    else:
        cause = "UNDETERMINED"
        one_line = ("三项都未达判据：LR 2e-5 std 未测或未过、梯度 max/min = %s（未超 10）、"
                    "两块 S8 cos 差 %s（未超 0.15）-> 需要补测" %
                    (gc.get("max_over_min"), cell_gap))
        branch = "先补齐缺失项再做判断"

    out = {
        "experiment": "V2.0 · S8 振荡诊断（不调振荡参数；不改 0.5OC 配置）",
        "ckpt": os.path.basename(CKPT4800),
        "baseline_4800": {"S8_std_over_time": s8_std_time,
                          "S8_max_jump": round(float(max(s8_jumps)), 4),
                          "S8_final": rep["final"]["S8_slot_cos"],
                          "ce_final": rep["final"]["ce_probe"]},
        "check1_lr_sensitivity": lr_res,
        "check2_gradient_conflict": gc,
        "check3_layer_difference": {
            "cells": cell_rows,
            "interpretation": "比较两块在【同一批样本】上的 S8 slot cos；"
                              "差异大说明只有一块振荡",
            "note": "S8_std_over_time 才是振荡指标；这里 std 是跨样本方差，不是时间方差",
        },
        "verdict": cause,
        "one_line": one_line,
        "branch": branch,
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nVERDICT:", cause)
    print("ONE_LINE:", one_line)
    print("BRANCH:", branch)
    print("written", OUT)


if __name__ == "__main__":
    main()
