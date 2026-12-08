"""P0.21 产物：train_20k.json（三栏三轴 + 32 格 + 分项账四栏 + 泄漏/θ 判决摘要）。"""
from __future__ import annotations

import json
import os

RUNS = r"D:\SeaCoT\runs"
FACTORS = ("rule", "limit", "readout", "phase", "recompute")


def load(name):
    p = os.path.join(RUNS, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main():
    ev = load("v2_p0_21_train_20k_eval.json")
    grid = load("v2_p0_21_train_20k_grid.json")
    cf = load("v2_p0_21_counterfactual.json")
    leak = load("v2_p0_21_leak_gate.json")
    theta = load("v2_p0_21_theta_readout.json")
    rates = {k: v["rate"] for k, v in ev["ladder"].items()} if ev else {}
    long_keys = [k for k in rates if k.endswith("_firststep") and int(k.split("_")[0]) >= 29]
    long_max = max(rates[k] for k in long_keys) if long_keys else None
    cells = sorted(grid["cells"], key=lambda c: tuple(c["factors"][k] for k in FACTORS)) if grid else []
    all_on = next((c for c in cells if all(c["factors"].values())), None)

    # 32 格判别力摘要（indist 列）
    indist_summary = {}
    for key in ("L1_add", "anchor_33"):
        vals = {c.get("indist", {}).get(key) for c in cells if c.get("indist")}
        indist_summary[key] = sorted(v for v in vals if v is not None)
    readout_eff = {}
    for k in ("L1_add", "anchor_33"):
        on = [c["indist"][k] for c in cells if c["factors"]["readout"] == 1 and c.get("indist")]
        off = [c["indist"][k] for c in cells if c["factors"]["readout"] == 0 and c.get("indist")]
        readout_eff[k] = {"readout_on_mean": round(sum(on) / len(on), 4) if on else None,
                          "readout_off_mean": round(sum(off) / len(off), 4) if off else None}

    obj = {
        "experiment": "P0.21 因果写入修复 + θ 小幅度训练读出（4000 步两臂 + 对照）",
        "status": "LEAK_FIXED | THETA_READOUT_KNOWLEDGE_ALREADY_PRESENT_SCOPED",
        "causal_write": {
            "line": "scripts/sod_layer.py:508 (旧 hbar = H.mean(dim=1))",
            "choice": "h_t = mean(H[0..t]) 因果均值（逐 token），读出按位置取 S_t",
            "default": "False（老 ckpt/默认行为不变）",
            "regression": {"fixed_k": True, "3+4": "7", "ce20": 0.10040832, "sea_keys_p015": 0},
        },
        "leak_gate": {"verdict": leak["verdict"] if leak else None,
                      "comparison": leak.get("comparison") if leak else None},
        "theta_readout": {
            "verdict": theta["verdict"] if theta else None,
            "emerged": theta.get("emerged") if theta else None,
            "emerged_caps": theta.get("emerged_caps") if theta else None,
            "pre": theta.get("pre", {}).get("rates") if theta else None,
            "arm1": theta.get("arms", {}).get("arm1_wo_r", {}).get("rates") if theta else None,
            "arm2": theta.get("arms", {}).get("arm2_wo_r_norm", {}).get("rates") if theta else None,
            "detach_control": theta.get("arms", {}).get("detach_control", {}).get("rates") if theta else None,
            "proxies": theta.get("proxies") if theta else None,
            "not_covered_by_assets": theta.get("not_covered_by_assets") if theta else None,
            "boundary": theta.get("boundary") if theta else None,
        },
        "three_columns": {
            "memory": {
                "peak_alloc_GB": {k: v["peak_alloc_GB"] for k, v in ev["mem"].items()} if ev else None,
                "state_MB": (ev["mem"]["226"]["account_4"]["state_MB"] if ev else None),
                "grow_control": (cf or {}).get("effects", {}).get("2_state_grows_memory"),
                "verdict": "INCONCLUSIVE_SCALE",
            },
            "long_context": {
                "C1_threshold": 0.7, "long_max": long_max,
                "rates": {k: v for k, v in rates.items() if k.endswith("_firststep")},
                "verdict": ("INCONCLUSIVE_FLOOR" if (long_max is not None and long_max <= 0.05)
                            else "FAIL_C1"),
                "why": "主模型是「只训读出」臂、本轮未在跨 chunk 任务上训练 -> 长档地板；"
                       "真实能力读数见 theta_readout 的 held-out 项",
            },
            "addressability": {
                "T5_paraphrase": (theta or {}).get("arms", {}).get("arm1_wo_r", {}).get("rates", {}).get("paraphrase_del2_T5"),
                "T6_paraphrase": (theta or {}).get("arms", {}).get("arm1_wo_r", {}).get("rates", {}).get("paraphrase_ins2_T6"),
                "anchor_33": (theta or {}).get("arms", {}).get("arm1_wo_r", {}).get("rates", {}).get("anchor_33"),
                "anchor_499": (theta or {}).get("arms", {}).get("arm1_wo_r", {}).get("rates", {}).get("anchor_499"),
                "verdict": "INCONCLUSIVE_FORMAT_OOD",
                "why": "T6/长锚点/跨 chunk 全 0；留出措辞只覆盖 T5（0.60），T6 未覆盖",
            },
        },
        "three_axes": {
            "exact_match": rates,
            "ms": ev["axes"] if ev else None,
            "peak_mem_GB": {k: v["peak_alloc_GB"] for k, v in ev["mem"].items()} if ev else None,
            "memory_account_4": ev["mem"]["226"]["account_4"] if ev else None,
        },
        "grid_2to5": cells,
        "grid_summary": {"n_cells": len(cells), "indist_unique": indist_summary,
                         "readout_effect": readout_eff,
                         "note": "跨 chunk 电池全 0（地板）；indist 列提供判别力"},
        "saturation": {"long_floor": bool(long_max is not None and long_max <= 0.05),
                       "N0_rate": rates.get("0_firststep"),
                       "tags": ["INCONCLUSIVE_FLOOR（跨 chunk 电池 0）"] if (long_max is not None and long_max <= 0.05) else []},
        "anchor_ladder": {"tiers_filler_count": [0, 2, 4, 8, 29, 64, 129, 198, 226],
                          "tokens_mean": ev.get("token_lengths") if ev else None},
        "counterfactual_summary": (cf or {}).get("effects"),
        "artifacts": {
            "causal_write": "v2_p0_21_causal_write.md",
            "leak_gate": "v2_p0_21_leak_gate.json",
            "theta_readout": "v2_p0_21_theta_readout.json",
            "eval": "v2_p0_21_train_20k_eval.json",
            "grid": "v2_p0_21_train_20k_grid.json",
            "counterfactual": "v2_p0_21_counterfactual.json",
            "decision": "v2_p0_21_decision.md",
        },
    }
    json.dump(obj, open(os.path.join(RUNS, "v2_p0_21_train_20k.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print("composed v2_p0_21_train_20k.json | cells", len(cells),
          "| long_max", long_max, "| theta", obj["theta_readout"]["verdict"])


if __name__ == "__main__":
    main()
