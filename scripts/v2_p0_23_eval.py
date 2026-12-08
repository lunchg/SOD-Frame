"""P0.23 评估：单变量只训 a_logit 20k 后，a/τ_eff 与「长距离保持」是否打开。

判据（用户给定矩阵）：
  τ_eff > 10（起点 1.40）         a 训上去的直接证据
  max(a) < 1 恒成立               收缩性不破（sigmoid 结构性保证）
  长锚点 166 > 30%                状态跨 chunk 保持
  跨 chunk 2 chunk > 30%          跨 chunk 因果写入
反事实（关断 a）：长锚点/跨 chunk 必须掉，否则 a 是摆设。

三个配置同口径对比：
  pre      = v2_p0_21_arm1_last.pt（a 从未训过）
  trained  = v2_p0_23_a_last.pt（20k 只训 a_logit）
  cft_*    = trained ckpt 上把 a 强行复位（a_logit->0 即 a=0.5；或 a->0）
产物：runs/v2_p0_23_a_training.json、runs/v2_p0_23_gradient.json
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys

import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402

PRE = os.path.join(RUNS, "v2_p0_21_arm1_last.pt")
TRAINED = os.path.join(RUNS, "v2_p0_23_a_last.pt")
TIERS = ((8, "166"), (16, "299"), (28, "499"))
CC_KEYS = ("2_firststep", "2_repeat")
N_ANCHOR = 30
N_CC = 30
N_EASY = 50


def a_stats(m):
    vals = torch.cat([c.a_of().detach().reshape(-1) for c in m.sea_cells])
    mx = float(vals.max())
    return {"values": [round(float(v), 6) for v in vals],
            "min": round(float(vals.min()), 6), "max": round(mx, 6),
            "mean": round(float(vals.mean()), 6),
            "tau_eff": (round(-1.0 / math.log(mx), 3) if 0.0 < mx < 1.0 else None),
            "tau_eff_exact": (round(-1.0 / math.log(mx), 4) if 0.0 < mx < 1.0 else None)}


def set_a(m, value):
    """把全部槽的 a 强制设成 value（value=None 表示不改）。"""
    if value is None:
        return
    lg = math.log(value / (1.0 - value)) if 0.0 < value < 1.0 else -30.0
    with torch.no_grad():
        for c in m.sea_cells:
            c.a_vec_param().fill_(lg)


def long_anchor(m):
    r16, _ = V.load_anchors()
    out = {}
    for tier, name in TIERS:
        sub = [x for x in r16 if x["tier"] == tier][:N_ANCHOR]
        preds = [V.gen_state(m, x["prompt"]) for x in sub]
        hits = [int(p == x["gold"]) for p, x in zip(preds, sub)]
        rec = [int(x["recency_gold"] is not None and p == x["recency_gold"])
               for p, x in zip(preds, sub)]
        out[name] = {"n": len(sub), "rate": round(sum(hits) / len(hits), 4),
                     "recency_rate": round(sum(rec) / len(rec), 4), "vectors": hits}
    rates = [out[k]["rate"] for k in ("166", "299", "499")]
    out["mean"] = round(statistics.mean(rates), 4)
    return out


def cross_chunk(m):
    rows = json.load(open(os.path.join(RUNS, "v2_p0_22_crosschunk_battery.json"),
                          encoding="utf-8"))["samples"]
    easy = json.load(open(os.path.join(RUNS, "v2_p0_23_cc2_easy_battery.json"),
                          encoding="utf-8"))["samples"]
    out = {}
    for k in CC_KEYS:
        tier, kind = k.split("_")
        sub = [x for x in rows if x["tier"] == int(tier) and x["kind"] == kind][:N_CC]
        hits = [int(V.gen_state(m, x["prompt"]) == x["gold"]) for x in sub]
        out[k] = {"n": len(sub), "rate": round(sum(hits) / len(hits), 4),
                  "kind_note": "P0.22 官方电池（2 位 gold）"}
    sub = easy[:N_EASY]
    hits = [int(V.gen_state(m, x["prompt"]) == x["gold"]) for x in sub]
    out["easy2"] = {"n": len(sub), "rate": round(sum(hits) / len(hits), 4),
                    "kind_note": "P0.23 易档（1 位 gold，与训练同分布）"}
    return out


def _groups():
    """CE 口径的分组样本（取自训练分布，用于非退化地判 a 是否做功）。"""
    import random
    rows = [json.loads(x) for x in open(os.path.join(RUNS, "v2_p0_23_train.jsonl"),
                                        encoding="utf-8")]
    g = {"anchor166": [r for r in rows if 150 < len(r["prompt"]) < 200],
         "anchor299": [r for r in rows if 250 < len(r["prompt"]) < 350],
         "anchor499": [r for r in rows if len(r["prompt"]) > 450],
         "cc2easy": [r for r in rows if len(r["prompt"]) < 80]}
    rng = random.Random(11)
    return {k: rng.sample(v, min(12, len(v))) for k, v in g.items()}


def _ce_chunked(m, prompt, answer):
    """与训练循环完全同口径：按 chunk=50 切分并传递 state，再算 CE。"""
    p = V.encode(prompt, V.STOI) + [2]
    a = V.encode(answer, V.STOI) + [2]
    ids = torch.tensor([p + a], device=V.DEV)
    labels = torch.tensor([[-100] * len(p) + a], device=V.DEV)
    parts, st = [], None
    for s0 in range(0, ids.shape[1], V.CHUNK):
        lg, st = m(ids[:, s0:s0 + V.CHUNK], None, state_in=st, return_state=True)
        parts.append(lg)
    logits = torch.cat(parts, dim=1)
    return float(torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        labels[:, 1:].reshape(-1), ignore_index=-100))


def ce_eval(m, groups):
    out = {}
    with torch.no_grad():
        for name, rows in groups.items():
            ces = [_ce_chunked(m, r["prompt"], r["answer"]) for r in rows]
            out[name] = round(sum(ces) / len(ces), 3)
    return out


def _probe_rows():
    p = os.path.join(RUNS, "v2_p0_23_a.log")
    out = []
    if not os.path.exists(p):
        return out
    for line in open(p, encoding="utf-8", errors="replace"):
        line = line.strip()
        if line.startswith("{") and '"step"' in line and '"a_max"' in line:
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def ckpt_diff(pre_path, trained_path):
    """干预面核验：训练到底改了什么（参数 vs 前向缓冲）。"""
    a = torch.load(pre_path, map_location="cpu", weights_only=False)["model"]
    b = torch.load(trained_path, map_location="cpu", weights_only=False)["model"]
    changed = []
    for k in b:
        if k in a and a[k].shape == b[k].shape:
            d = float((b[k].float() - a[k].float()).abs().max())
            if d > 0:
                rel = (float((b[k].float() - a[k].float()).norm()
                             / (a[k].float().norm() + 1e-12)))
                changed.append({"tensor": k, "max_abs_delta": round(d, 6),
                                "rel_delta": round(rel, 6),
                                "kind": "buffer" if k.endswith("r_mean_ema") else "param"})
    bufs = [c for c in changed if c["kind"] == "buffer"]
    return {"changed_tensors": len(changed), "detail": changed,
            "strictly_single_variable": len(bufs) == 0,
            "confound": ("r_mean_ema 是前向使用的滑动缓冲（sod_layer.py:485-486，"
                         "Rm 减去它后再进读出），每次前向都被更新；训练 20k 步会让它漂移，"
                         "故 pre↔trained 的差异 = a_logit + 缓冲。"
                         "a 的净效应由「同一缓冲下强制 a」的扫描隔离。") if bufs else None}


def measure(m, groups):
    return {"a": a_stats(m), "long_anchor": long_anchor(m),
            "cross_chunk": cross_chunk(m), "ce_chunked": ce_eval(m, groups)}


def main():
    if not os.path.exists(TRAINED):
        raise SystemExit("缺 ckpt: %s" % TRAINED)

    res = {}
    groups = _groups()
    print("[eval] pre ...", flush=True)
    m, cfg, step, _, _ = V.build(PRE)
    res["pre"] = {"step": step, **measure(m, groups)}
    del m

    print("[eval] trained ...", flush=True)
    m, cfg, step, _, _ = V.build(TRAINED)
    res["trained"] = {"step": step, **measure(m, groups)}
    a_trained = a_stats(m)

    # 反事实①：a 复位到 a=0.5（= a_logit 初值，等价「a 没被训」）
    print("[eval] cft a=0.5 ...", flush=True)
    set_a(m, 0.5)
    res["cft_a050"] = {"step": step, **measure(m, groups)}

    # 反事实②：a->0（完全关断跨 chunk 携带）
    print("[eval] cft a=0 ...", flush=True)
    set_a(m, 0.0)
    res["cft_a000"] = {"step": step, **measure(m, groups)}

    # ---------------- a 扫描（除 a 外全部冻结 → 同一条 CE 景观） ----------------
    import math as _math
    sweep_vals = [0.02, 0.10, 0.20, 0.30, 0.50,
                  round(a_trained["max"], 4), 0.80, 0.90, 0.95, 0.99]
    sweep = []
    for av in sweep_vals:
        print("[eval] sweep a=%.4f ..." % av, flush=True)
        set_a(m, av)
        sweep.append({"a": av, "tau_eff": (round(-1.0 / _math.log(av), 3)
                                           if 0.0 < av < 1.0 else None),
                      **ce_eval(m, groups)})
    json.dump({"experiment": "P0.23 a 扫描（除 a 外全部冻结，训练同协议 chunked-carry CE）",
               "note": "CE 越低越好；若某组 CE 随 a 单调变差，则该组数据会阻止 a 被训大",
               "trained_a": round(a_trained["max"], 4),
               "rows": sweep},
              open(os.path.join(RUNS, "v2_p0_23_a_sweep.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    del m

    # ---------------- 判据 ----------------
    tr = res["trained"]
    tau = tr["a"]["tau_eff"]
    la166 = tr["long_anchor"]["166"]["rate"]
    cc2 = tr["cross_chunk"]["2_firststep"]["rate"]
    cc2_any = max(tr["cross_chunk"][k]["rate"] for k in ("2_firststep", "2_repeat", "easy2"))

    crit = {
        "tau_eff_gt_10": {"value": tau, "target": 10.0, "pass": bool(tau is not None and tau > 10.0)},
        "max_a_lt_1": {"value": tr["a"]["max"], "target": 1.0,
                       "pass": bool(tr["a"]["max"] < 1.0),
                       "note": "a=sigmoid(...) 结构性恒 <1"},
        "long_anchor_166_gt_30": {"value": la166, "target": 0.30, "pass": bool(la166 > 0.30)},
        "cross_chunk_2chunk_gt_30": {"value": cc2, "target": 0.30, "pass": bool(cc2 > 0.30),
                                     "also_easy2": tr["cross_chunk"]["easy2"]["rate"],
                                     "any_2chunk_max": cc2_any},
    }
    # 反事实：关断 a 后测点必须掉
    cf = {}
    for key in ("cft_a050", "cft_a000"):
        r = res[key]
        cf[key] = {
            "long166": r["long_anchor"]["166"]["rate"],
            "cc2": r["cross_chunk"]["2_firststep"]["rate"],
            "easy2": r["cross_chunk"]["easy2"]["rate"],
            "delta_long166_vs_trained": round(r["long_anchor"]["166"]["rate"] - la166, 4),
            "delta_cc2_vs_trained": round(r["cross_chunk"]["2_firststep"]["rate"] - cc2, 4),
            "ce_long166": r["ce_chunked"]["anchor166"],
            "delta_ce_long166": round(
                r["ce_chunked"]["anchor166"] - tr["ce_chunked"]["anchor166"], 3),
            "ce_cc2easy": r["ce_chunked"]["cc2easy"],
            "delta_ce_cc2easy": round(
                r["ce_chunked"]["cc2easy"] - tr["ce_chunked"]["cc2easy"], 3),
        }
    # rates 全 0 时反事实退化 → 用 CE 口径做判别（写死这一局限）
    cf["degenerate_on_rates"] = bool(la166 == 0.0 and cc2 == 0.0
                                     and res["cft_a050"]["long_anchor"]["166"]["rate"] == 0.0
                                     and res["cft_a000"]["long_anchor"]["166"]["rate"] == 0.0)
    cf["discriminating_measure"] = "ce_chunked（rates 为 0 时唯一有分辨力的口径）"

    # a 是否「训上去」：与起点比
    a_pre = res["pre"]["a"]
    a_moved = {k: round(tr["a"][k] - a_pre[k], 6) for k in ("min", "max", "mean")}
    rises = tr["a"]["max"] > a_pre["max"]

    # 判决
    if crit["tau_eff_gt_10"]["pass"] and crit["long_anchor_166_gt_30"]["pass"]:
        verdict_a, verdict_long = "TAU_EFF_TARGET_MET", "LONG_ANCHOR_166_OPENED"
    else:
        verdict_a = ("TAU_EFF_TARGET_MISSED" if rises else "A_NOT_TRAINED_UPWARD")
        verdict_long = ("LONG_ANCHOR_166_OPENED" if la166 > 0.30
                        else ("LONG_RANGE_PARTIAL" if la166 > 0.05
                              else "LONG_RANGE_NOT_OPENED"))
    verdict = "%s|%s" % (verdict_a, verdict_long)

    # 爬升速率与「到 τ_eff>10 还需多少步」的外推（logit 空间线性拟合）
    ext = None
    probes = _probe_rows()
    if len(probes) >= 3:
        xs = [r["step"] for r in probes]
        ys = [math.log(max(r["a_max"], 1e-9) / max(1.0 - r["a_max"], 1e-9)) for r in probes]
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        den = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
        target_logit = math.log(0.905 / (1 - 0.905))      # τ_eff=10
        need = int((target_logit - ys[-1]) / slope) if slope > 0 else None
        ext = {"logit_slope_per_step": round(slope, 8),
               "steps_to_tau10_at_this_lr": need,
               "note": "按实测线性斜率外推；外推不是证据，只表明 20k 预算差多少"}

    obj = {
        "experiment": "P0.23 a/τ_eff 正式训练（单变量，只训 a_logit）",
        "start_ckpt": "v2_p0_21_arm1_last.pt",
        "intervention": {"train_only": "a_logit", "n_trainable": 8,
                         "steps": 20000, "lr": 1e-4, "seed": 1,
                         "frozen": "主干 / W_w / route_w / alpha / wo_r 全冻结",
                         "chunk_len": 50, "state_mode": "closed_form", "causal_write": True,
                         "train_file": "v2_p0_23_train.jsonl"},
        "results": res,
        "intervention_check": ckpt_diff(PRE, TRAINED),
        "criteria": crit,
        "a_delta_vs_pre": a_moved,
        "a_rose": bool(rises),
        "verdict_a": verdict_a,
        "verdict_long_range": verdict_long,
        "extrapolation": ext,
        "counterfactual": cf,
        "verdict": verdict,
        "boundaries": ["单变量：只训 a_logit，未碰读出（P0.21 的 wo_r 冻结）",
                       "不放大 100k：20k 步单 seed，跑完停下",
                       "不碰 test：全部 dev",
                       "不改 P0.21 因果写入（LEAK_FIXED 是硬结论）",
                       "不改 P0.22 测点：长锚点/跨 chunk 用 P0.22 已造好的电池"],
    }
    json.dump(obj, open(os.path.join(RUNS, "v2_p0_23_a_training.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

    # ---------------- 梯度 / 损失曲线 ----------------
    grad = {"experiment": "P0.23 a_logit 梯度与损失曲线",
            "source": {"log": "v2_p0_23_a.log", "raw": "v2_p0_23_a_raw.json",
                       "report": "v2_p0_23_a_report.json"},
            "a_logit_grad_norm": [], "probe_curve": []}
    raw_p = os.path.join(RUNS, "v2_p0_23_a_raw.json")
    if os.path.exists(raw_p):
        raw = json.load(open(raw_p, encoding="utf-8"))
        for r in raw.get("state_grad_rows", []):
            grad["a_logit_grad_norm"].append({
                "step": r["step"],
                "cell0": r.get("cell0.a_logit"), "cell1": r.get("cell1.a_logit"),
                "total": round(math.sqrt(sum((r.get(k) or 0.0) ** 2
                                             for k in r if k.endswith(".a_logit"))), 6)})
        grad["final_a_distribution"] = raw.get("a_distribution")
        grad["params_wo_r_delta"] = {k: v for k, v in raw.get("params", {}).items()
                                     if "wo_r" in k}
    rep_p = os.path.join(RUNS, "v2_p0_23_a_report.json")
    if os.path.exists(rep_p):
        rep = json.load(open(rep_p, encoding="utf-8"))
        for r in rep.get("curve", []):
            grad["probe_curve"].append({
                "step": r.get("step"), "ce_probe": r.get("ce_probe"),
                "ce_train": r.get("ce_train"), "a_max": r.get("a_max"),
                "tau_eff": r.get("tau_eff"), "a_vec": r.get("a_vec")})
    # 结论性描述：梯度有 vs 没有
    gn = [x["total"] for x in grad["a_logit_grad_norm"] if x["total"] is not None]
    if gn:
        grad["grad_summary"] = {
            "n_rows": len(gn), "first": gn[0], "last": gn[-1],
            "median": round(statistics.median(gn), 6),
            "verdict": ("gradient_nonzero" if statistics.median(gn) > 1e-6
                        else "gradient_vanished")}
    json.dump(grad, open(os.path.join(RUNS, "v2_p0_23_gradient.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=2)

    print(json.dumps({"verdict": verdict,
                      "a_pre": a_pre["max"], "a_trained": tr["a"]["max"],
                      "tau_eff_pre": a_pre["tau_eff"], "tau_eff_trained": tau,
                      "long166": la166, "cc2": cc2, "easy2": tr["cross_chunk"]["easy2"]["rate"],
                      "ce_pre": res["pre"]["ce_chunked"],
                      "ce_trained": tr["ce_chunked"],
                      "ce_cft_a050": res["cft_a050"]["ce_chunked"],
                      "criteria": {k: v["pass"] for k, v in crit.items()},
                      "extrapolation": ext,
                      "sweep": [{k: r[k] for k in ("a", "tau_eff", "anchor166", "cc2easy")}
                                for r in sweep]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
