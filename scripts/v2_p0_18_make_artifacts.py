"""P0.18 产物：覆盖律 / 20k 全格 / 关断（LOOP_NOT_CLOSED 下全部 NOT_RUN）。"""
import itertools
import json
import os

RUNS = r"D:\SeaCoT\runs"
OC = json.load(open(os.path.join(RUNS, "v2_p0_18_analytic_switch.json"), encoding="utf-8"))
NOT_RUN = "NOT_RUN_LOOP_NOT_CLOSED"
FACTORS = ["rule", "limit", "readout", "phase", "recompute"]

cov = {
    "experiment": "P0.18 可训练覆盖律（设计清单，未训练）",
    "status": NOT_RUN,
    "why": "生成侧回路未闭合（每 token 重跑全前缀），覆盖律无法在生成上被消费；不训练。",
    "planned_parameters_in_same_state_dict": {
        "W_w": "写入映射（复用 SeaCell.write 的 wq_t/wk_t/wv_t/wv_t_slot），参与反传",
        "Lambda": "diag(softplus(log_lambda))，每槽一个慢模态 λ，参与反传",
        "alpha": "覆盖/混合系数（旧态 vs 新写入），可学习标量/向量，参与反传",
        "routing": "地址路由（A_r 槽选择 + 读出），wo_r 训练后必须非零",
    },
    "backprop_path": "S_out -> A_r/wo_r -> H -> CE；λ、α、W_w 全部经此路径收梯度",
    "trainable": ["W_w", "log_lambda", "alpha", "wo_r", "A_r"],
    "p016a_anti_patterns_avoided": {
        "external_write_gate": "不做 v_t=sigmoid(W_v·h_t) 外挂门控",
        "frozen_anchor_slots": "不冻结任何槽（slots 全部参与覆盖）",
        "refuse_write_near_off": "不做拒写到近似关断",
    },
    "not_measured": ["coverage 数值", "冻结回均匀衰减的损失", "梯度摘除后的塌陷"],
}


def grid():
    out = []
    for bits in itertools.product([0, 1], repeat=len(FACTORS)):
        out.append({"factors": dict(zip(FACTORS, bits)), "status": NOT_RUN,
                    "reason": "生成侧回路未闭合；不训练"})
    return out


train = {
    "experiment": "P0.18 ①′ 20k 短跑（未执行）",
    "status": NOT_RUN,
    "why": "判决树：LOOP_NOT_CLOSED -> 只报缺口，不训练、不判死。",
    "factors": FACTORS,
    "grid_2to5": grid(),
    "three_columns": {"memory": "NOT_MEASURED", "long_context": "NOT_MEASURED",
                      "addressability": "NOT_MEASURED"},
    "three_axes": {"exact_match": "NOT_MEASURED", "ms_per_step": "NOT_MEASURED",
                   "peak_mem_GB": "NOT_MEASURED"},
    "memory_account_4": {"weights": "NOT_MEASURED", "current_layer_activations": "NOT_MEASURED",
                         "kv_cache": "不存在（生成重跑全前缀）",
                         "cuda_context_reserved_pool": "NOT_MEASURED"},
    "saturation": "NOT_APPLICABLE（未测）",
    "anchor_ladder_available": [33, 100, 166, 299, 499],
    "extend_to_4096": "NOT_RUN（无训练数据；见 P0.17）",
}

cf = {
    "experiment": "P0.18 四类关断（未执行）",
    "status": NOT_RUN,
    "why": "回路未闭合，没有可关断的生成侧机制。",
    "cells": [
        {"switch": "覆盖律冻结回均匀衰减 / 全写平均",
         "must_see": "长程召回掉、噪声升、按 t 与内容寻址一起崩",
         "status": "NOT_RUN"},
        {"switch": "S 扩成随 L 增长（仅对照）",
         "must_see": "显存峰值回 O(L)",
         "status": "NOT_RUN"},
        {"switch": "覆盖从反传摘掉（只前向）",
         "must_see": "选择性塌成表面形式 / T6 问句式崩",
         "status": "NOT_RUN"},
        {"switch": "持续重算 on->off",
         "must_see": "三栏一起掉 + 静态索引 = GRASPED；仍全绿 = NO_EFFECT_IN_JOINT",
         "status": "NOT_RUN",
         "related_measurement": OC["convergence"],
         "note": "on 循环在 64 步内不收敛（残差 0.338/0.349），off 闭式未实现"},
    ],
    "measurement_artifact_guard": "未产生任何「接近无损」结论，无需吸收结构声明；"
                                  "冻结覆盖律/摘掉梯度两条关断未执行 → 不写无损。",
}

json.dump(cov, open(os.path.join(RUNS, "v2_p0_18_coverage_law.json"), "w",
                    encoding="utf-8"), ensure_ascii=False, indent=2)
json.dump(train, open(os.path.join(RUNS, "v2_p0_18_train_20k.json"), "w",
                      encoding="utf-8"), ensure_ascii=False, indent=2)
json.dump(cf, open(os.path.join(RUNS, "v2_p0_18_counterfactual.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
print("wrote coverage_law / train_20k / counterfactual; grid", len(train["grid_2to5"]))
