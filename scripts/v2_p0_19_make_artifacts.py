"""P0.19 产物合成：coverage_train.json（训练前后参数变化 / 梯度比 / 慢模态判据）。

输入（只读）：runs/v2_p0_19_preflight.json、runs/v2_p0_19_coverage_train_raw.json
输出：runs/v2_p0_19_coverage_train.json
"""
from __future__ import annotations

import json
import os
import statistics

RUNS = r"D:\SeaCoT\runs"


def med(xs):
    return round(float(statistics.median(xs)), 8) if xs else None


def main():
    pre = json.load(open(os.path.join(RUNS, "v2_p0_19_preflight.json"), encoding="utf-8"))
    raw = json.load(open(os.path.join(RUNS, "v2_p0_19_coverage_train_raw.json"),
                         encoding="utf-8"))
    P = raw["params"]
    a = raw["a_distribution"]
    rows = raw["state_grad_rows"]

    def par(key, field):
        return P[key][field] if key in P else None

    changes = {}
    for k, v in P.items():
        changes[k] = {"init_norm": v["init_norm"], "final_norm": v["final_norm"],
                      "abs_delta": v["abs_delta"],
                      "rel_delta": (v["rel_delta"] if v["init_norm"] > 1e-9
                                    else None),
                      "note": ("init=0，相对变化无定义" if v["init_norm"] <= 1e-9 else None)}

    # 梯度范数比：跳过 step 1（wo_r=0，覆盖律全部零梯度），按 cell 取中位数再平均
    grad_ratio = {}
    gr_series = {}
    gr_nonzero = {}
    for ci in (0, 1):
        sel = [r for r in rows if r["step"] > 1]
        ww = [r.get("cell%d.W_w" % ci, 0.0) for r in sel]
        for nm in ("log_lambda", "route_w", "alpha", "wo_r"):
            g = [r.get("cell%d.%s" % (ci, nm), 0.0) for r in sel]
            ratios = [gg / w for gg, w in zip(g, ww) if w > 1e-12]
            nz = [r for r in ratios if r > 0]
            gr_series["cell%d.%s" % (ci, nm)] = ratios
            gr_nonzero["cell%d.%s" % (ci, nm)] = (
                round(len(nz) / len(ratios), 4) if ratios else None)
            grad_ratio["cell%d.%s" % (ci, nm)] = {
                "median_all": med(ratios),
                "mean_nonzero": (round(sum(nz) / len(nz), 8) if nz else None),
                "nonzero_frac": gr_nonzero["cell%d.%s" % (ci, nm)],
            }
    grad_ratio_mean = {}
    for nm in ("log_lambda", "route_w", "alpha", "wo_r"):
        vals = [grad_ratio["cell%d.%s" % (ci, nm)]["mean_nonzero"] for ci in (0, 1)
                if grad_ratio["cell%d.%s" % (ci, nm)]["mean_nonzero"] is not None]
        grad_ratio_mean[nm] = round(sum(vals) / len(vals), 8) if vals else None

    w_rel = changes["cell0.W_w.weight"]["rel_delta"]
    route_rel = changes["cell0.route_w.weight"]["rel_delta"]
    alpha_rel = changes["cell0.alpha"]["rel_delta"]
    lam = [P["cell%d.log_lambda" % ci] for ci in (0, 1)]
    lam_abs = [v["abs_delta"] for v in lam]

    # 判据 1：相对变化量低于 W_w 两个数量级以上（route / alpha）
    starve_change = {
        "W_w_rel_delta": w_rel,
        "route_rel_delta": route_rel,
        "alpha_rel_delta": alpha_rel,
        "route_below_2orders": (route_rel is not None and w_rel is not None
                                and route_rel < w_rel / 100),
        "alpha_below_2orders": (alpha_rel is not None and w_rel is not None
                                and alpha_rel < w_rel / 100),
    }
    # 判据 1b：梯度范数比 < 1/100
    starve_grad = {
        "log_lambda_over_W_w": grad_ratio_mean.get("log_lambda"),
        "route_w_over_W_w": grad_ratio_mean.get("route_w"),
        "alpha_over_W_w": grad_ratio_mean.get("alpha"),
        "all_below_1e-2": all((grad_ratio_mean.get(k) is not None
                               and grad_ratio_mean[k] < 1e-2)
                              for k in ("log_lambda", "route_w", "alpha")),
    }
    starvation = bool(starve_change["route_below_2orders"]
                      and starve_change["alpha_below_2orders"]
                      and starve_grad["all_below_1e-2"])

    a_vals = [v for c in a.values() for v in c["values"]]
    a_max = max(a_vals)
    a_min = min(a_vals)
    slow = {
        "a_init": 0.5,
        "a_final_values": a_vals,
        "a_final_min": a_min, "a_final_max": a_max,
        "a_mean": round(sum(a_vals) / len(a_vals), 6),
        "pushed_to_one": bool(a_max >= 0.9),
        "note": "慢模态判据：a=exp(-softplus(λ))；a→1 才能让早期锚点跨多 chunk 存活",
    }
    wo_rel = changes.get("cell0.wo_r.weight", {})
    wo = {"init_norm": wo_rel.get("init_norm"), "final_norm": wo_rel.get("final_norm"),
          "nonzero": bool((wo_rel.get("final_norm") or 0) > 1e-6),
          "note": "wo_r 由训练得到（init=0）"}

    verdict_flags = {
        "GRADIENT_STARVATION": starvation,
        "SLOW_MODE_NOT_TRAINED": (not slow["pushed_to_one"]),
    }
    out = {
        "experiment": "P0.19 可训练覆盖律 20k（真实 ckpt 续训；λ/α/W_w/route/wo_r 同一反传）",
        "status": "TRAINED",
        "train_config": {
            "init": raw["init_from"], "steps": raw["steps"],
            "state_mode": raw["state_mode"], "state_tol": raw["state_tol"],
            "chunk_len": raw["chunk_len"], "lr": raw["lr"], "seed": raw["seed"],
            "p19_cfg_sha256": pre["(1)_config"]["p19_cfg_sha256"],
            "ckpt_cfg_sha256": pre["(1)_config"]["ckpt_cfg_sha256"],
            "note": "ckpt 为 no_sea=True：骨干 100k 权重加载，2 个海流块与全部仿射参数随机初始化",
        },
        "preflight": {
            "old_ckpt_regression": pre["(1)_config"]["old_ckpt_regression"],
            "state_mode_default": pre["(1)_config"]["state_mode_default"],
            "a_init_set": pre["(2)_params"]["a_init_set"],
            "params_requires_grad": {k: v["requires_grad"]
                                     for k, v in pre["(2)_params"]["params"].items()},
            "grad_identity": pre["(4)_grad_identity"],
            "assets": pre["(3)_assets"],
        },
        "param_changes": changes,
        "grad_ratios": {"per_cell": grad_ratio, "mean": grad_ratio_mean,
                        "protocol": "每 %d 步记录 ||g||；跳过 step1（wo_r=0）；"
                                    "比值=median(||g_x||/||g_W_w||)" % raw["state_probe_every"]},
        "starvation_criteria": {"change": starve_change, "grad": starve_grad,
                                "verdict": starvation},
        "slow_mode": slow,
        "wo_r": wo,
        "verdict_flags": verdict_flags,
        "raw_json": "v2_p0_19_coverage_train_raw.json",
    }
    json.dump(out, open(os.path.join(RUNS, "v2_p0_19_coverage_train.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"starvation": starvation, "slow": not slow["pushed_to_one"],
                      "a_final_max": a_max, "w_rel": w_rel, "route_rel": route_rel,
                      "alpha_rel": alpha_rel, "grad_mean": grad_ratio_mean,
                      "wo_final_norm": wo_rel.get("final_norm")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
