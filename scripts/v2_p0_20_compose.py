"""P0.20 产物 2/3：train_20k.json（a 漂移主判据 + 三栏三轴 + 32 格 + 泄漏证据）。"""
from __future__ import annotations

import json
import os

RUNS = r"D:\SeaCoT\runs"


def load(name):
    p = os.path.join(RUNS, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main():
    cov = load("v2_p0_20_coverage_train.json")
    ev = load("v2_p0_20_train_20k_eval.json")
    grid = load("v2_p0_20_train_20k_grid.json")
    cf = load("v2_p0_20_counterfactual.json")
    leak = load("v2_p0_20_leak_check.json")
    gate = load("v2_p0_20_gate_recheck.json")

    ladder = ev["ladder"] if ev else {}
    rates = {k: v["rate"] for k, v in ladder.items()}
    long_keys = [k for k in rates if k.endswith("_firststep") and int(k.split("_")[0]) >= 29]
    long_max = max(rates[k] for k in long_keys) if long_keys else None
    short0 = rates.get("0_firststep")
    mem = ev["mem"] if ev else {}
    axes = ev["axes"] if ev else {}
    cells = sorted(grid["cells"], key=lambda c: tuple(c["factors"][k] for k in
                                                     ("rule", "limit", "readout", "phase", "recompute"))) if grid else []
    all_on = next((c for c in cells if all(c["factors"].values())), None)
    sat = (cf or {}).get("saturation", {})
    grow = (cf or {}).get("effects", {}).get("2_state_grows_memory")
    if grow:
        w = (cf.get("base", {}).get("mem_226", {}).get("account_4", {})
             or {}).get("weights_MB", 45.89)
        grow["delta_vs_weights_pct"] = round(
            100.0 * grow["peak_delta_delta_MB"] / w, 3) if w else None
        grow["tag"] = ("INCONCLUSIVE_SCALE" if (grow.get("delta_vs_weights_pct") or 0) < 1
                       else "VISIBLE")
    obj = {
        "experiment": "P0.20 慢模态 20k：a 漂移主判据 + 三栏三轴 + 2^5 全格",
        "status": "BLOCKED_TRAIN_INFERENCE_LEAK",
        "one_line": "a 反向漂移（τ_eff 1.40 ≪ 81）；且训练目标被非因果 chunk 均值写入泄漏污染"
                    "（p(label) 0.02 vs 0.999），推理口径全部地板",
        "primary_criterion": {
            "a_drift": cov["a_drift"] if cov else None,
            "c1_long_threshold": 0.7,
            "c1_long_max": long_max,
            "c1_short_N0": short0,
            "verdict": "FAIL (a 未向 1 漂移且 C1 长档地板)",
        },
        "gate_recheck": {"verdict": gate["verdict"] if gate else None,
                         "gate0_pass": gate["gate0_pass"] if gate else None,
                         "gate1_pass": gate["gate1_pass"] if gate else None,
                         "mapping": gate["a_param_mapping"] if gate else None},
        "leak": leak,
        "three_columns": {
            "memory": {
                "peak_alloc_GB": {k: v["peak_alloc_GB"] for k, v in mem.items()},
                "state_MB": mem.get("226", {}).get("account_4", {}).get("state_MB"),
                "grow_control": (cf or {}).get("effects", {}).get("2_state_grows_memory"),
                "verdict": "INCONCLUSIVE_SCALE",
                "why": "S 为 KB 级；O(L) 对照在 4k 档只加 KB 级状态，峰值被 45.89MB 权重主导",
            },
            "long_context": {
                "rates": {k: v for k, v in rates.items() if k.endswith("_firststep")},
                "noise_rates": {k: v for k, v in rates.items() if k.endswith("_noise")},
                "verdict": "INCONCLUSIVE_FLOOR",
                "why": "推理口径（prompt-only state）全档 0；训练侧 0.05 CE 来自泄漏，不能当能力",
            },
            "addressability": {
                "verdict": "INCONCLUSIVE_FLOOR",
                "why": "所有档 0，t/内容寻址无法区分；T6 core 见 grid.core",
            },
        },
        "three_axes": {
            "exact_match": rates,
            "ms": axes,
            "peak_mem_GB": {k: v["peak_alloc_GB"] for k, v in mem.items()},
            "memory_account_4": mem.get("226", {}).get("account_4"),
        },
        "grid_2to5": cells,
        "grid_note": "32 格全部 MEASURED；all_on 的 firststep 仍全 0 -> 格子只有显存/时序差异，"
                     "能力列标 INCONCLUSIVE_FLOOR",
        "saturation": sat,
        "anchor_ladder": {
            "tiers_filler_count": [0, 2, 4, 8, 29, 64, 129, 198, 226],
            "tokens_mean": ev.get("token_lengths") if ev else None,
            "note": "N=0 单 chunk（26 token）为天花板对照；N=2（60 token）为第一次 carry",
        },
        "counterfactual_summary": (cf or {}).get("effects"),
        "artifacts": {
            "gate_recheck": "v2_p0_20_gate_recheck.json",
            "long_context_data": "v2_p0_20_long_context_data.md",
            "coverage_train": "v2_p0_20_coverage_train.json",
            "leak_check": "v2_p0_20_leak_check.json",
            "counterfactual": "v2_p0_20_counterfactual.json",
            "decision": "v2_p0_20_decision.md",
        },
    }
    json.dump(obj, open(os.path.join(RUNS, "v2_p0_20_train_20k.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print("composed train_20k: cells", len(cells), "long_max", long_max,
          "short0", short0)


if __name__ == "__main__":
    main()
