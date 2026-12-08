"""P0.17 产物生成：2^n 全格 + 反事实（STRUCTURAL_PREREQ 下全部标 NOT_MEASURED）。"""
import itertools
import json
import os

RUNS = r"D:\SeaCoT\runs"
F = json.load(open(os.path.join(RUNS, "v2_p0_17_feasibility.json"), encoding="utf-8"))

FACTORS = ["rule", "limit", "readout", "phase", "recompute"]
NOT_RUN = "NOT_RUN_STRUCTURAL_PREREQ"

grid = []
for bits in itertools.product([0, 1], repeat=len(FACTORS)):
    cfg = dict(zip(FACTORS, bits))
    grid.append({
        "factors": cfg,
        "status": NOT_RUN,
        "reason": ("缺跨 token 持久状态 / 未训练慢模态 λ 与子空间 / 无持续重算循环 / "
                   "生成侧无状态增量（无 KV cache）"),
    })

all_on = {"rule": 1, "limit": 1, "readout": 1, "phase": 1, "recompute": 1}
all_off = {k: 0 for k in FACTORS}
groups = {
    "all_on": {"factors": all_on, "status": NOT_RUN,
               "three_columns": "NOT_MEASURED_ON_MODEL", "three_axes": "NOT_MEASURED_ON_MODEL"},
    "all_off": {"factors": all_off, "status": NOT_RUN,
                "three_columns": "NOT_MEASURED_ON_MODEL", "three_axes": "NOT_MEASURED_ON_MODEL"},
    "leave_one_out": [{"turn_off": f, "factors": {**all_on, f: 0},
                       "status": NOT_RUN, "reason": "同上"} for f in FACTORS],
}

analytic = {
    "experiment": "P0.17 解析极限格：三栏验证（真实 ckpt）",
    "ckpt": F["ckpt"], "step": 100000,
    "arch": "纯 Transformer 主干（P0.15，no_sea=True）+ 2 个全新海流块（本轮接线用，未训练）",
    "verdict": "STRUCTURAL_PREREQ",
    "why": F["structural_prereq"],
    "cell_definition": ("解析极限 / 闭式 = 把持续重算压成一次求值："
                        "exp(-λt) 闭式 + 不动点读出坐标 + 持续重算 on/off"),
    "factors": FACTORS,
    "grid_2to5": grid,
    "groups": groups,
    "three_columns": {
        "memory_no_intermediate_state": "NOT_MEASURED_ON_MODEL",
        "long_context_slow_mode": "NOT_MEASURED_ON_MODEL",
        "addressability_t_fixedpoint": "NOT_MEASURED_ON_MODEL",
    },
    "three_axes": {"exact_match": "NOT_MEASURED_ON_MODEL",
                   "ms_per_step": "NOT_MEASURED_ON_MODEL",
                   "peak_mem_GB": "NOT_MEASURED_ON_MODEL"},
    "memory_account_4": {
        "weights": "NOT_MEASURED_ON_MODEL",
        "current_layer_activations": "NOT_MEASURED_ON_MODEL",
        "kv_cache": "不存在（当前每 token 重跑全前缀）",
        "cuda_context_reserved_pool": "NOT_MEASURED_ON_MODEL",
    },
    "measured_baseline_only": {
        "anchor_ladder_33_499": F["baseline_anchor_33_100"],
        "note": "这是『无持久状态基线』，不是解析极限格的结果；用于未来对照，不进结论。",
    },
    "wiring_checks_not_evidence": F["wiring_check"],
    "prohibitions_respected": [
        "未用零模型 / numpy 几何 / 计数示意",
        "未训练慢模态与子空间 → 不填数，标 NOT_MEASURED_ON_MODEL",
        "未用 CE / probe / 重建率作主判据",
        "未把单栏『显存低』写进结论（本轮无任何栏达标）",
    ],
}
json.dump(analytic, open(os.path.join(RUNS, "v2_p0_17_analytic_limit.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=2)

cf = {
    "experiment": "P0.17 关断反事实（STRUCTURAL_PREREQ 下未测）",
    "ckpt": F["ckpt"],
    "cells": [
        {"switch": "recompute_on -> off",
         "required_to_see": "三栏一起掉 + 露出可预计算静态索引 I(q) → GRASPED",
         "status": "NOT_MEASURED_ON_MODEL",
         "measured_wiring_only": F["wiring_check"]["recompute_off_vs_on_max_abs_diff"],
         "why": "recompute_on/off 只是代码分支；初始 wo_r=0，读出为零 → 差异 0 是 no-op，"
                "不是机制证据；需先训练慢模态与读出。"},
        {"switch": "spectral separation -> flat / random subspace",
         "required_to_see": "上下文与索引一起崩",
         "status": "NOT_MEASURED_ON_MODEL",
         "why": "没有训练出的真实子空间；用随机正交基不推广（探针 5 的遗留问题）。"},
        {"switch": "freeze into static index table, then keep evolving",
         "required_to_see": "不一致率（真实模型应比示意档 7.5% 更明确）",
         "status": "NOT_MEASURED_ON_MODEL",
         "why": "没有可冻结的索引表；需要先实现『t → 地址』的可寻址读出并训练。"},
        {"switch": "give texture a finite scalar T",
         "required_to_see": "漂移；判『是否存在一致且不过期的有限描述』",
         "status": "NOT_MEASURED_ON_MODEL",
         "why": "没有纹理/质感通道；p15 任务与词表不含该维度。"},
    ],
    "verdict": "STRUCTURAL_PREREQ",
    "note": "关断反事实是本轮核心判据；在机制不存在时不得用 no-op 差异冒充结果。",
}
json.dump(cf, open(os.path.join(RUNS, "v2_p0_17_counterfactual.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
print("wrote analytic_limit + counterfactual; grid", len(grid))
