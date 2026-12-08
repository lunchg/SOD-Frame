"""P0.20 产物 1/3：coverage_train.json（a 漂移主判据 / 参数变化 / 梯度比 / 训练曲线）。"""
from __future__ import annotations

import json
import math
import os

import torch
import torch.nn.functional as F

RUNS = r"D:\SeaCoT\runs"
P019 = os.path.join(RUNS, "v2_p0_19_coverage_last.pt")


def main():
    raw = json.load(open(os.path.join(RUNS, "v2_p0_20_coverage_train_raw.json"), encoding="utf-8"))
    gate = json.load(open(os.path.join(RUNS, "v2_p0_20_gate_recheck.json"), encoding="utf-8"))
    leak = json.load(open(os.path.join(RUNS, "v2_p0_20_leak_check.json"), encoding="utf-8"))

    # 初值：P0.19 ckpt 的 a（log_lambda 映射）
    b = torch.load(P019, map_location="cpu", weights_only=False)
    a_init = []
    for k in ("layers.2.sea.log_lambda", "layers.5.sea.log_lambda"):
        a_init.append([round(float(v), 6) for v in torch.exp(-F.softplus(b["model"][k]))])
    a_fin = [raw["a_distribution"]["cell%d" % i]["values"] for i in (0, 1)]
    flat_i = [v for row in a_init for v in row]
    flat_f = [v for row in a_fin for v in row]
    da = [round(f - i, 6) for i, f in zip(flat_i, flat_f)]
    mxa = max(flat_f)
    drift = {
        "a_init": a_init, "a_final": a_fin,
        "delta_a": da,
        "mean_abs_delta": round(sum(abs(x) for x in da) / len(da), 6),
        "direction": ("toward_1" if sum(da) > 0 else "toward_0"),
        "max_final": round(mxa, 6),
        "tau_eff_max": (round(-1.0 / math.log(mxa), 3) if 0 < mxa < 1 else None),
        "target_chunks": 4096 // 50,
        "covers_target": bool(0 < mxa < 1 and -1.0 / math.log(mxa) >= 4096 // 50),
        "lt_1": bool(mxa < 1),
        "criterion": "a 漂移 + τ_eff=-1/ln(a) ≥ 目标 chunk 数（81）；a 必须严格 <1",
        "verdict": "FAIL_TAU_EFF",
    }

    changes = {}
    for k, v in raw["params"].items():
        changes[k] = {"init_norm": v["init_norm"], "final_norm": v["final_norm"],
                      "abs_delta": v["abs_delta"],
                      "rel_delta": (v["rel_delta"] if v["init_norm"] > 1e-9 else None)}

    rows = [r for r in raw["state_grad_rows"] if r["step"] > 1]

    def ratio(nm):
        out = []
        for ci in (0, 1):
            ww = [r.get("cell%d.W_w" % ci, 0.0) for r in rows]
            gg = [r.get("cell%d.%s" % (ci, nm), 0.0) for r in rows]
            vals = [g / w for g, w in zip(gg, ww) if w > 1e-12]
            nz = [v for v in vals if v > 0]
            out.append({"mean_nonzero": (round(sum(nz) / len(nz), 8) if nz else None),
                        "nonzero_frac": round(len(nz) / len(vals), 3) if vals else None})
        return out

    grad = {"a_logit": ratio("a_logit"), "route_w": ratio("route_w"),
            "alpha": ratio("alpha"), "wo_r": ratio("wo_r"),
            "protocol": "每 100 步记录 ‖g‖；比值 = 非零步均值(‖g_x‖/‖g_W_w‖)"}

    curve = []
    for line in open(os.path.join(RUNS, "v2_p0_20_coverage_train.log"),
                     encoding="utf-8", errors="ignore"):
        line = line.strip()
        if line.startswith('{"step"'):
            try:
                curve.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    obj = {
        "experiment": "P0.20 慢模态 20k（logit 域 a + 跨 chunk 监督，从 P0.19 ckpt 续训）",
        "status": "TRAINED_BUT_OBJECTIVE_LEAKY",
        "init": {"ckpt": "v2_p0_19_coverage_last.pt", "step": b.get("step"),
                 "resume": True, "reinit": False},
        "train_config": {
            "a_param": "logit",
            "state_mode": raw["state_mode"], "state_tol": raw["state_tol"],
            "chunk_len": raw["chunk_len"], "lr": raw["lr"], "seed": raw["seed"],
            "steps": raw["steps"], "train_file": "v2_p0_20_train.jsonl",
        },
        "a_drift": drift,
        "param_changes": changes,
        "grad_ratios": grad,
        "training_curve": curve,
        "gate_recheck": {"verdict": gate["verdict"],
                         "mapping": gate["a_param_mapping"],
                         "contraction": gate["contraction"],
                         "gate0_pass": gate["gate0_pass"], "gate1_pass": gate["gate1_pass"]},
        "leak_check": leak,
        "verdict_flags": {
            "SLOW_MODE_NOT_TRAINED_REPEAT": True,
            "TRAIN_INFERENCE_LEAK": True,
            "GRADIENT_STARVATION": False,
        },
        "note": "训练 CE/teacher-forced 指标被非因果 chunk 均值写入泄漏污染（见 leak_check）；"
                "真实推理口径（prompt-only state）全部 0-20%",
    }
    json.dump(obj, open(os.path.join(RUNS, "v2_p0_20_coverage_train.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"a_drift": drift, "grad": grad["a_logit"],
                      "leak": leak["verdict"], "gate": gate["verdict"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
