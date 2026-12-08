"""Merge the two P1 dtype reports into runs/p1_report.json (bf16 + fp32)."""
import json
import os

RUNS = r"D:\SeaCoT\runs"


def main():
    b = json.load(open(os.path.join(RUNS, "p1_report_bf16.json"), encoding="utf-8"))
    f = json.load(open(os.path.join(RUNS, "p1_report_fp32.json"), encoding="utf-8"))
    merged = {
        "generated": "2026-11-29 (Asia/Shanghai) P1",
        "stage": "P1",
        "scope": "inference validation only; no training; single AutoModelForCausalLM instance",
        "model": {"path": b["model_path"], "params": 494032768, "insert_layer": 12,
                  "n_slots": 8, "d_slot": 128, "K": 4},
        "sea_param_count": b["sea_param_count"],
        "thresholds": {"layerA_fp32": 0.0, "layerA_bf16": 1e-3,
                       "layerB_fp32": 1e-4, "layerB_bf16": 1e-2},
        "by_dtype": {"bf16": b, "fp32": f},
        "summary": {
            "layerA_max_abs_diff": {"bf16": b["layerA"]["max_abs_diff"],
                                     "fp32": f["layerA"]["max_abs_diff"]},
            "layerB_max_abs_diff": {"bf16": b["layerB"]["max_abs_diff"],
                                     "fp32": f["layerB"]["max_abs_diff"]},
            "layerA_exact_equal": {"bf16": b["layerA"]["exact_equal"],
                                    "fp32": f["layerA"]["exact_equal"]},
            "layerB_exact_equal": {"bf16": b["layerB"]["exact_equal"],
                                    "fp32": f["layerB"]["exact_equal"]},
            "gate_tanh_alpha": b["layerB"]["gate_tanh_alpha"],
            "readout_abs_max": b["layerB"]["readout_abs_max"],
            "E": {"bf16": b["E"]["aggregate"], "fp32": f["E"]["aggregate"]},
            "flags": {"bf16": b["flags"], "fp32": f["flags"]},
            "timing": {"bf16": b["timing"], "fp32": f["timing"]},
            "memory": {"bf16": b["memory"], "fp32": f["memory"]},
            "pass": {"bf16": b["pass"], "fp32": f["pass"]},
            "memory_flag": {"bf16": b["memory_flag"], "fp32": f["memory_flag"]},
        },
        "notes": [
            "Layer A/B both hit exact 0.0 diff because W_o_r is zero-init (readout R is exactly 0); "
            "near-zero gating is enforced by the zero-init readout projection, not by tanh(alpha_r).",
            "tanh(alpha_r=-8) = -0.99999976: after W_o_r leaves zero, the injection magnitude is ~1xR "
            "with negative sign. This is the literal requested formula; flagged for review "
            "(sigmoid(alpha_r) would be ~3.4e-4).",
            "E has no mask/top-k/dropout; every entry is strictly positive at init (nonzero_frac=1.0), "
            "row sums = 1.",
            "v1 persistence C is None and untouched; the flag test proves no state leaks between runs.",
            "Sea block init is seeded (torch.manual_seed(0)) so bf16/fp32 share the same initial weights.",
        ],
    }
    out = os.path.join(RUNS, "p1_report.json")
    json.dump(merged, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", out, "pass:", merged["summary"]["pass"])
    for dt in ("bf16", "fp32"):
        agg = merged["summary"]["E"][dt]
        print(dt, "E min %.6f max %.6f entropy %.6f nonzero %.4f"
              % (agg["min"], agg["max"], agg["entropy_mean"], agg["nonzero_frac"]))
        for row in agg["matrix_step0"]:
            print("   " + "  ".join("%.4f" % x for x in row))


if __name__ == "__main__":
    main()
