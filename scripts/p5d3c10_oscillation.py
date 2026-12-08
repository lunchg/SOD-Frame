"""P5d3c10 · oscillation statistics + slot-cosine distribution.

1. Oscillation (from the 50-step probe series in the stage report jsons):
   mean / std / min / max of S0 cross-sample cos and S8, plus the largest consecutive
   jump |x_{t+1} - x_t|.  Expansion rule (user): S8 std < 0.05 and max jump < 0.15 -> may
   expand to 0.5OC; std > 0.08 or jump > 0.15 -> do P5d3c11 (damp the oscillation) first.

2. Slot-cosine distribution: for the given checkpoint, the slots x slots cosine matrix of the
   sea state at every K step, over N probe samples.
   NOTE: the 0.25OC preset has slots=4, so the matrix is 4x4 (the request said 8x8; 0.5OC uses
   slots=6, so no 8x8 exists in this model).

usage:
  python p5d3c10_oscillation.py stats
  python p5d3c10_oscillation.py slots [ckpt]
"""
from __future__ import annotations

import json
import statistics as stat
import sys

import numpy as np
import torch

RUNS = r"D:\SeaCoT\runs"
STAGES = ["p5d3c10_G500", "p5d3c10_G4800", "p5d3c10_D4800", "p5d3c11_s500",
          "p5d3c11b_hinge_clip", "p5d3c11c_ema_fast", "p5d3c11d_lr1e4",
          "p5d3c11e_lr5e5", "p5d3c11f_lr5e5_2000"]


def stats():
    out = {"criterion": {"S8_std_lt_0.05": "expand", "S8_std_gt_0.08_or_jump_gt_0.15": "P5d3c11 first"},
           "probe_interval_steps": 50, "stages": {}}
    for pre in STAGES:
        d = json.load(open("%s\\%s_report.json" % (RUNS, pre), encoding="utf-8"))
        c = d["curve"]
        rec = {"steps": d["steps"], "n_probes": len(c)}
        for key, name in (("S0_cos", "S0"), ("S8_slot_cos", "S8")):
            xs = [r[key] for r in c]
            jumps = [abs(xs[i + 1] - xs[i]) for i in range(len(xs) - 1)]
            rec[name] = {
                "mean": round(stat.mean(xs), 4),
                "std": round(stat.pstdev(xs), 4),
                "min": round(min(xs), 4),
                "max": round(max(xs), 4),
                "median": round(stat.median(xs), 4),
                "p10": round(float(np.percentile(xs, 10)), 4),
                "p90": round(float(np.percentile(xs, 90)), 4),
                "max_jump": round(max(jumps), 4),
                "max_jump_from_step": c[int(np.argmax(jumps))]["step"],
                "n_jumps_gt_0_15": int(sum(1 for j in jumps if j > 0.15)),
                "n_jumps_gt_0_30": int(sum(1 for j in jumps if j > 0.30)),
            }
        s8 = rec["S8"]
        if s8["std"] < 0.05 and s8["max_jump"] < 0.15:
            verdict = "expand_ok"
        elif s8["std"] > 0.08 or s8["max_jump"] > 0.15:
            verdict = "p5d3c11_first"
        else:
            verdict = "borderline"
        rec["oscillation_verdict"] = verdict

        # structure: is it a periodic oscillation or a bistable flip?
        s0v = np.array([r["S0_cos"] for r in c])
        s8v = np.array([r["S8_slot_cos"] for r in c])
        cev = np.array([r["ce_probe"] for r in c])
        def _acf(x, k):
            if len(x) - k < 3:
                return None
            a, b = x[:-k], x[k:]
            if a.std() == 0 or b.std() == 0:
                return None
            return round(float(np.corrcoef(a, b)[0, 1]), 3)

        rec["structure"] = {
            "corr_S0_S8": round(float(np.corrcoef(s0v, s8v)[0, 1]), 4),
            "corr_S0_CE": round(float(np.corrcoef(s0v, cev)[0, 1]), 4),
            "corr_S8_CE": round(float(np.corrcoef(s8v, cev)[0, 1]), 4),
            "acf_S8_lag1_10": [_acf(s8v, k) for k in range(1, 11)],
            "regime_flips_S8": int(sum(1 for i in range(len(s8v) - 1)
                                       if (s8v[i] < 0.4) != (s8v[i + 1] < 0.4))),
            "regime_flips_S0": int(sum(1 for i in range(len(s0v) - 1)
                                       if (s0v[i] < 0.4) != (s0v[i + 1] < 0.4))),
            "frac_S8_above_0_7": round(float(np.mean(s8v > 0.7)), 3),
            "frac_S8_below_0_3": round(float(np.mean(s8v < 0.3)), 3),
            "note": "ACF 平滑衰减、没有周期性负瓣；regime_flips 计数的是跨越 0.4 的状态切换。"
                    "两者共同说明这是双稳态跳变（写作态/坍缩态），不是正弦振荡。",
        }
        out["stages"][pre] = rec

    g = out["stages"]["p5d3c10_G4800"]
    out["decision"] = {
        "stage": "p5d3c10_G4800",
        "S8_std": g["S8"]["std"],
        "S8_max_jump": g["S8"]["max_jump"],
        "S0_std": g["S0"]["std"],
        "S0_max_jump": g["S0"]["max_jump"],
        "rule": "S8 std <0.05 且 max jump <0.15 -> 扩 0.5OC；std >0.08 或 jump >0.15 -> 先 P5d3c11",
        "verdict": g["oscillation_verdict"],
        "can_expand_0_5OC": g["oscillation_verdict"] == "expand_ok",
    }
    json.dump(out, open("%s\\p5d3c10_oscillation.json" % RUNS, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(out["decision"], ensure_ascii=False, indent=2))
    for pre, r in out["stages"].items():
        print("%-14s S0 %.3f±%.3f [%.3f,%.3f] jump %.3f | S8 %.3f±%.3f [%.3f,%.3f] jump %.3f -> %s"
              % (pre, r["S0"]["mean"], r["S0"]["std"], r["S0"]["min"], r["S0"]["max"],
                 r["S0"]["max_jump"], r["S8"]["mean"], r["S8"]["std"], r["S8"]["min"],
                 r["S8"]["max"], r["S8"]["max_jump"], r["oscillation_verdict"]))


def slots(ckpt_path):
    import copy
    sys.path.insert(0, r"D:\SeaCoT\scripts")
    from sod_v1_config import SODConfig        # noqa: E402
    from sod_layer import SODModel             # noqa: E402
    from sod_v1_vocab import encode            # noqa: E402

    ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    cfg = SODConfig(**{k: v for k, v in ck["cfg"].items()
                       if k in SODConfig.__dataclass_fields__})
    model = SODModel(cfg).cuda()
    model.load_state_dict(ck["model"])
    model.eval()
    toks = json.load(open(RUNS + r"\sod_v1_vocab.json", encoding="utf-8"))["tokens"]
    stoi = {t: i for i, t in enumerate(toks)}
    data = []
    for line in open(RUNS + r"\simple_train.jsonl", encoding="utf-8"):
        it = json.loads(line)
        p = encode(it["prompt"], stoi) + [2]
        a = encode(it["answer"], stoi) + [2]
        if len(p) + len(a) <= 384:
            data.append(p + a)
        if len(data) >= 24:
            break

    K1 = cfg.K + 1
    per_state = [[] for _ in range(K1)]
    with torch.no_grad():
        for ids in data:
            model(torch.tensor([ids], device="cuda"))
            st = model.sea_cells[0]._saved["states"]
            for k in range(K1):
                per_state[k].append(st[k][0].float().cpu().numpy())

    out = {"ckpt": ckpt_path, "step": ck.get("step"), "slots": cfg.slots,
           "note": "0.25OC 的 slots=4，因此矩阵是 4x4（请求里的 8x8 在本模型不存在；"
                   "0.5OC 预设是 slots=6）。off-diagonal 为样本内槽间 cos，"
                   "每行是 24 条样本的平均值。",
           "states": {}}
    for k in range(K1):
        A = np.stack(per_state[k])                       # [n, slots, ds]
        A = A / (np.linalg.norm(A, axis=2, keepdims=True) + 1e-12)
        M = np.mean([a @ a.T for a in A], axis=0)        # [slots, slots]
        off = [M[i, j] for i in range(cfg.slots) for j in range(cfg.slots) if i != j]
        out["states"]["S%d" % k] = {
            "matrix": [[round(float(x), 4) for x in row] for row in M],
            "offdiag_mean": round(float(np.mean(off)), 4),
            "offdiag_min": round(float(np.min(off)), 4),
            "offdiag_max": round(float(np.max(off)), 4),
            "offdiag_std": round(float(np.std(off)), 4),
            "offdiag_abs_mean": round(float(np.mean(np.abs(off))), 4),
            "in_band_0.2": round(float(np.mean(np.abs(off) <= 0.2)), 4),
            "in_band_0.5": round(float(np.mean(np.abs(off) <= 0.5)), 4),
        }
    s8 = out["states"]["S%d" % (K1 - 1)]
    # decision hint from the user's rule: if off-diagonal sits in [-0.2, 0.2] no slot-level
    # contrast is needed; if it sits in [0.5, 0.9] the slots are converging
    if s8["offdiag_abs_mean"] <= 0.2:
        hint = "off-diagonal 已在 |cos|<=0.2 内 -> 不需要做槽级下沉"
    elif s8["offdiag_mean"] >= 0.5:
        hint = "off-diagonal 均值 >=0.5 -> 槽在趋同，需要槽级下沉"
    else:
        hint = "介于两者之间，槽级下沉属于可选优化"
    out["verdict"] = {"S_last_offdiag_mean": s8["offdiag_mean"],
                      "S_last_offdiag_abs_mean": s8["offdiag_abs_mean"], "hint": hint}
    json.dump(out, open("%s\\p5d3c10_slot_cos.json" % RUNS, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(out["verdict"], ensure_ascii=False, indent=2))
    for k in range(K1):
        r = out["states"]["S%d" % k]
        print("S%d offdiag mean %+.3f  |cos|avg %.3f  range [%+.3f, %+.3f]  |cos|<=0.2: %.0f%%"
              % (k, r["offdiag_mean"], r["offdiag_abs_mean"], r["offdiag_min"],
                 r["offdiag_max"], 100 * r["in_band_0.2"]))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "stats"
    if mode == "stats":
        stats()
    elif mode == "slots":
        slots(sys.argv[2] if len(sys.argv) > 2 else RUNS + r"\p5d3c10_G4800_last.pt")
    else:
        raise SystemExit("usage: p5d3c10_oscillation.py stats|slots [ckpt]")
