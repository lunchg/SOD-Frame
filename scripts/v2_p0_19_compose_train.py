"""P0.19 合成 v2_p0_19_train_20k.json：模具（只读复用结构）+ 主评估 + 32 格 + 关断摘要。

输入：v2_p0_18_train_20k.json（只读结构）、v2_p0_19_train_20k_eval.json、
      v2_p0_19_train_20k_grid.json、v2_p0_19_counterfactual.json（可选）
"""
from __future__ import annotations

import json
import os
import random

RUNS = r"D:\SeaCoT\runs"
FACTORS = ("rule", "limit", "readout", "phase", "recompute")


def load(name):
    p = os.path.join(RUNS, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def boot_ci(a, b, n=1000, seed=20261209):
    m = min(len(a), len(b))
    a, b = a[:m], b[:m]
    rng = random.Random(seed)
    d = sorted(sum(b[i] - a[i] for i in rng.choices(range(m), k=m)) / m
               for _ in range(n))
    return [round(d[int(0.025 * n)], 4), round(d[int(0.975 * n)], 4)]


def main():
    tmpl = load("v2_p0_18_train_20k.json")
    ev = load("v2_p0_19_train_20k_eval.json")
    grid = load("v2_p0_19_train_20k_grid.json")
    cf = load("v2_p0_19_counterfactual.json")

    ladder = ev["ladder"]
    short = {k: v["rate"] for k, v in ladder.items() if k.endswith("repeat16")}
    long_keys = [k for k in ladder if k.split("_")[-1] in ("repeat", "interr", "noise")]
    long_rates = {k: ladder[k]["rate"] for k in long_keys}
    long_max = max(long_rates.values())
    interr0 = ladder.get("0_interr", {}).get("rate")

    mem = ev["mem"]
    peaks = {k: v["peak_alloc_GB"] for k, v in mem.items()}
    mem_240 = mem["240"]["account_4"] if "240" in mem else None

    # 32 格：长档网格 + 短档补测（33 token / core state）
    cells = grid["cells"] if grid else []
    shortg = load("v2_p0_19_grid_short.json")
    if shortg:
        smap = {tuple(c["factors"][k] for k in FACTORS): c for c in shortg["cells"]}
        for c in cells:
            key = tuple(c["factors"][k] for k in FACTORS)
            if key in smap:
                c["short_33tok"] = smap[key]["short_33tok"]
                c["core_state_V0"] = smap[key]["core_state_V0"]
    cells_sorted = sorted(cells, key=lambda c: tuple(c["factors"][k] for k in FACTORS))

    # 配对 bootstrap（用存下来的逐样本向量重算；正号 = P0.19 − 基线）
    comp = {}
    for key in ("0_repeat16", "4_repeat16", "28_repeat16",
                "34_repeat", "240_repeat", "240_interr", "240_noise"):
        if key not in ladder:
            continue
        a = ladder[key]["vectors"]
        bn = ev["baselines"]["no_state"]["anchors"][key]["vectors"]
        bp = ev["baselines"]["plain_sea"]["anchors"][key]["vectors"]
        m_n = min(len(a), len(bn), len(bp))
        a, bn, bp = a[:m_n], bn[:m_n], bp[:m_n]
        comp[key] = {
            "n": m_n,
            "p019": round(sum(a) / m_n, 4),
            "no_state": round(sum(bn) / m_n, 4),
            "plain_sea": round(sum(bp) / m_n, 4),
            "diff_p019_minus_no_state": round(sum(x - b for b, x in zip(bn, a)) / m_n, 4),
            "ci95_p019_minus_no_state": boot_ci(bn, a),
            "diff_p019_minus_plain_sea": round(sum(x - b for b, x in zip(bp, a)) / m_n, 4),
            "ci95_p019_minus_plain_sea": boot_ci(bp, a),
        }

    all_on = next((c for c in cells if all(c["factors"].values())), None)
    rule_off = next((c for c in cells if c["factors"] == {"rule": 0, "limit": 1, "readout": 1,
                                                          "phase": 1, "recompute": 1}), None)
    recompute_off = next((c for c in cells if c["factors"] == {"rule": 1, "limit": 1, "readout": 1,
                                                              "phase": 1, "recompute": 0}), None)
    grow = next((c for c in cells if c["factors"]["limit"] == 0), None)

    obj = {
        "experiment": "P0.19 ①′ 覆盖律 20k：三栏三轴 + 2^5 全格（真实训练/真实 ckpt 前向）",
        "status": "MEASURED",
        "trained_ckpt": "v2_p0_19_coverage_last.pt",
        "differences_from_P0_18_template": [
            "status 由 NOT_RUN_LOOP_NOT_CLOSED 变为 MEASURED（回路已闭合、已训练 20k）",
            "recompute 语义：1=converge 迭代、0=closed_form 一次求值（数学同一不动点）",
            "limit=0 是槽追加对照（S 随 L 线性增长），不是主配置",
            "长档问句式（interr）在 33 token 短档即饱和到 0 -> 标 INCONCLUSIVE_OOD",
        ],
        "factors": tmpl["factors"],
        "factor_definition": grid["factor_definition"] if grid else None,
        "grid_2to5": cells_sorted,
        "grid_battery": grid["battery"] if grid else None,
        "three_columns": {
            "memory": {
                "peak_alloc_GB_vs_L": peaks,
                "state_MB": (mem_240 or {}).get("state_MB"),
                "kv_cache_MB": 0.0,
                "grow_control": (cf or {}).get("effects", {}).get("2_state_grows_memory"),
                "verdict": "INCONCLUSIVE_MEMORY_DISCRIMINATION",
                "why": "峰值显存由 chunk 注意力/权重主导（0.0555GB 关于 L 恒定到 0.1%），"
                       "但 S 本身仅 2KB；增长对照在 4k 档只加 0.16MB（0.3%），"
                       "不足以把 O(1) 与 O(L) 分开 -> 不能拿单栏显存进结论",
            },
            "long_context": {
                "C1_threshold": 0.7,
                "short_33tok": short.get("0_repeat16"),
                "long_max_all_tiers": long_max,
                "long_by_key": long_rates,
                "verdict": "FAIL_C1",
                "why": ">70% 只在 33 token（0.94）成立；100 token 起 ≤4%，568–3828 全 0",
            },
            "addressability": {
                "interr_33tok": interr0,
                "recency_vs_anchor": {
                    k: {"anchor_rate": ladder[k]["rate"],
                        "recency_rate": ladder[k]["recency_rate"]}
                    for k in ("34_repeat", "240_repeat", "240_interr")},
                "verdict": "INCONCLUSIVE_OOD",
                "why": "问句式（最初结果是多少？）在 33 token 短档即 0 -> 语言 OOD 饱和，"
                       "无法把「记不住」与「听不懂问法」分开",
            },
        },
        "three_axes": {
            "exact_match": {"short_16A_33_499": short, "long_512_4096": long_rates,
                            "core": {k: v["rate"] for k, v in ev["core"].items()}},
            "ms_per_step": ev["axes"],
            "peak_mem_GB": peaks,
            "protocol": ev["protocol"],
        },
        "memory_account_4": mem_240,
        "saturation": {
            "33tok_repeat16": {"rate": short.get("0_repeat16"), "label": "CEILING（接近 100%）"},
            "100_499_repeat16": {"rates": {k: v for k, v in short.items() if k != "0_repeat16"},
                                 "label": "FLOOR（≤4%）"},
            "long_512_4096": {"max": long_max, "label": "FLOOR（0%）"},
            "interr_33tok": {"rate": interr0, "label": "INCONCLUSIVE_OOD（短档即 0）"},
        },
        "anchor_ladder": {
            "short_16A": [33, 100, 166, 299, 499],
            "long_p019": [568, 1103, 2198, 3348, 3828],
            "tiers_filler_count": [0, 34, 68, 137, 210, 240],
            "note": "repeat 档末端重复原题 -> 可局部重算；真记忆判据 interr 档在短档即 OOD 饱和",
        },
        "key_cells": {
            "all_on": all_on,
            "rule_off_uniform": rule_off,
            "recompute_off": recompute_off,
            "limit_grow_example": grow,
        },
        "main_eval": {
            "a_after_train": ev["a_after_train"],
            "baselines_short": {k: {kk: vv["rate"] for kk, vv in b["anchors"].items()
                                    if kk.endswith("repeat16")}
                                for k, b in ev["baselines"].items()},
            "paired_bootstrap": comp,
            "grid_summary": {
                "short_33tok_unique": sorted({c.get("short_33tok", {}).get("rate")
                                              for c in cells if c.get("short_33tok")}),
                "core_state_V0_by_readout": {
                    "readout_on": sorted({c.get("core_state_V0", {}).get("rate")
                                          for c in cells
                                          if c["factors"]["readout"] == 1 and c.get("core_state_V0")}),
                    "readout_off": sorted({c.get("core_state_V0", {}).get("rate")
                                           for c in cells
                                           if c["factors"]["readout"] == 0 and c.get("core_state_V0")}),
                },
                "ms_per_token_by_recompute": {
                    "converge_on": round(sum(c["axes"]["ms_per_token"] for c in cells
                                             if c["factors"]["recompute"] == 1) / max(
                         1, sum(1 for c in cells if c["factors"]["recompute"] == 1)), 3),
                    "closed_form_off": round(sum(c["axes"]["ms_per_token"] for c in cells
                                                 if c["factors"]["recompute"] == 0) / max(
                         1, sum(1 for c in cells if c["factors"]["recompute"] == 0)), 3),
                },
                "state_MB_by_limit": {
                    "fixed": sorted({c["memory"]["state_MB"] for c in cells
                                     if c["factors"]["limit"] == 1}),
                    "grow": sorted({c["memory"]["state_MB"] for c in cells
                                    if c["factors"]["limit"] == 0}),
                },
            },
            "axis_notes": "短档三模型同用全前缀解码；长档 P0.19 用分块50+冻结 state，"
                          "基线用滑窗50（无持久状态）",
        },
        "counterfactual_summary": (cf or {}).get("effects"),
        "artifacts": {
            "coverage_train": "v2_p0_19_coverage_train.json",
            "train_20k_eval": "v2_p0_19_train_20k_eval.json",
            "train_20k_grid": "v2_p0_19_train_20k_grid.json",
            "counterfactual": "v2_p0_19_counterfactual.json",
            "decision": "v2_p0_19_decision.md",
        },
    }
    json.dump(obj, open(os.path.join(RUNS, "v2_p0_19_train_20k.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print("composed -> v2_p0_19_train_20k.json | cells %d | long_max %s | short33 %s"
          % (len(cells_sorted), long_max, short.get("0_repeat16")))


if __name__ == "__main__":
    main()
