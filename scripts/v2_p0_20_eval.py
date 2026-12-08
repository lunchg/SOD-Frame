"""P0.20 评估：跨 chunk 主判据 + a 漂移/τ_eff + 2^5 全格 + 四类关断。

复用 v2_p0_19_eval 的 build/开关/分块生成/显存/时序函数；只换数据与判据口径。

协议：
  - 有状态模型：分块 50 prefill + 冻结 state 解码（答案不回写文档记忆）。
  - 长上下文主判据：`firststep` 档（锚点在 chunk1，问题“第一步结果是多少？”在末 chunk，
    末端不重复原题）——必须跨 chunk 才能答对。
  - 短档 N=0（单 chunk）作天花板对照；N=2（约 60 token）是第一次 carry。
  - P0.19 的 repeat/interr 集只作对照，不进主判据（repeat 可局部重算、interr 语言 OOD）。

模式：full / grid / counterfactual / selftest
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys

import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402

DEV = V.DEV
CHUNK = V.CHUNK
CKPT = os.path.join(RUNS, "v2_p0_20_coverage_last.pt")
ANCH20 = os.path.join(RUNS, "v2_p0_20_anchor_crosschunk.json")
SEED = 20261221
L_MAX = 4096
TARGET_CHUNKS = L_MAX // CHUNK
FACTORS = ("rule", "limit", "readout", "phase", "recompute")


def load_anchors20():
    d = json.load(open(ANCH20, encoding="utf-8"))
    rows = []
    for s in d["samples"]:
        rows.append({"id": s["id"], "tier": s["tier"], "kind": s["kind"],
                     "prompt": s["prompt"], "gold": s["gold"],
                     "recency_gold": None, "tokens": s["n_chars"]})
    return rows, d


def a_profile(m):
    a = torch.stack([c.a_of() for c in m.sea_cells]).detach().cpu()
    flat = [float(v) for v in a.reshape(-1)]
    mxa = max(flat)
    return {"values": [[round(float(v), 6) for v in row] for row in a],
            "min": round(min(flat), 6), "max": round(mxa, 6),
            "tau_eff": (round(-1.0 / math.log(mxa), 3) if 0 < mxa < 1 else None),
            "target_chunks": TARGET_CHUNKS,
            "covers_target": bool(0 < mxa < 1 and -1.0 / math.log(mxa) >= TARGET_CHUNKS),
            "lt_1": bool(mxa < 1.0)}


def eval_tier(m, rows, tier, kind, n, mode="state"):
    sub = [r for r in rows if r["tier"] == tier and r["kind"] == kind][:n]
    return V.eval_rows(m, sub, mode=mode)


def run_full(ckpt):
    m, cfg, step, miss, unexp = V.build(ckpt)
    rows, meta = load_anchors20()
    tiers = meta["tiers_filler_count"]
    out = {"ckpt": os.path.basename(ckpt), "step": step, "a_param": getattr(cfg, "a_param", None),
           "a_profile": a_profile(m), "chunk": CHUNK,
           "tiers_filler_count": tiers,
           "token_lengths": {k: v["firststep"]["mean"] for k, v in meta["token_lengths"].items()},
           "ladder": {}}
    for kind in ("firststep", "noise"):
        for tier in tiers:
            out["ladder"]["%d_%s" % (tier, kind)] = eval_tier(m, rows, tier, kind, 15)
    # 正控制：N=2 用全前缀（100 token 内注意力可见全部）对比 state
    out["full_prefix_control"] = {
        str(t): eval_tier(m, rows, t, "firststep", 10, mode="full")
        for t in (0, 2, 4)}
    core = V.eval_core(m, V.core_battery())
    out["core"] = core
    ids = {}
    for t in (2, 64, 226):
        r = [x for x in rows if x["tier"] == t and x["kind"] == "firststep"][0]
        ids[t] = V.encode(r["prompt"], V.STOI) + [V.EOS]
    out["axes"] = {str(t): V.measure_axis(m, v) for t, v in ids.items()}
    out["mem"] = {str(t): V.peak_mem(m, v) for t, v in ids.items()}
    return out


def run_baseline(ckpt, label):
    m, cfg, step, miss, unexp = V.build(ckpt)
    rows, meta = load_anchors20()
    per = {}
    for kind in ("firststep", "noise"):
        for tier in (0, 2, 4, 29, 226):
            per["%d_%s" % (tier, kind)] = eval_tier(m, rows, tier, kind, 10,
                                                    mode="window")
    return {"label": label, "ckpt": os.path.basename(ckpt), "step": step,
            "protocol": "滑窗50 解码（无持久状态）", "anchors": per}


def boot_ci(a, b, n=1000, seed=SEED):
    m = min(len(a), len(b))
    a, b = a[:m], b[:m]
    rng = random.Random(seed)
    d = sorted(sum(b[i] - a[i] for i in rng.choices(range(m), k=m)) / m
               for _ in range(n))
    return [round(d[int(0.025 * n)], 4), round(d[int(0.975 * n)], 4)]


def run_grid(ckpt, out_path, quick=False):
    m, cfg, step, miss, unexp = V.build(ckpt)
    rows, meta = load_anchors20()
    n = 4 if quick else 10
    core_bat = {"state_V0": V.core_battery()["state_V0"][:2 if quick else 10],
                "list_ins_p2_T6": V.core_battery()["list_ins_p2_T6"][:2 if quick else 10]}
    id2 = V.encode([x for x in rows if x["tier"] == 2 and x["kind"] == "firststep"][0]["prompt"],
                   V.STOI) + [V.EOS]
    id226 = V.encode([x for x in rows if x["tier"] == 226 and x["kind"] == "firststep"][0]["prompt"],
                     V.STOI) + [V.EOS]
    cells = []
    bits_all = list(itertools.product([0, 1], repeat=5))
    if quick:
        bits_all = [b for b in bits_all if sum(b) >= 4]
    for bits in bits_all:
        sw = dict(zip(FACTORS, bits))
        restore = V.apply_switches(m, sw)
        try:
            r0 = eval_tier(m, rows, 0, "firststep", n)
            r2 = eval_tier(m, rows, 2, "firststep", n)
            r226 = eval_tier(m, rows, 226, "firststep", n)
            r226n = eval_tier(m, rows, 226, "noise", n)
            core = V.eval_core(m, core_bat)
            # 训练分布内小 battery（P0.21 补：让格子在跨 chunk 地板之外有判别力）
            eng = V.Eng(m)
            rng = random.Random(20261223)
            pairs = rng.sample([(a, b) for a in range(1, 51) for b in range(1, 51)], 10)
            r16, _ = V.load_anchors()
            a33 = [x for x in r16 if x["tier"] == 0][:10]
            indist = {
                "L1_add": V.E.eval_arith(eng, pairs, "add", "V0")["rate"],
                "anchor_33": round(sum(V.gen_full(m, x["prompt"]) == x["gold"]
                                       for x in a33) / len(a33), 4)}
            ax2 = V.measure_axis(m, id2)
            ax226 = V.measure_axis(m, id226)
            mem = V.peak_mem(m, id226)
            cells.append({
                "factors": sw, "status": "MEASURED",
                "firststep": {"N0": r0["rate"], "N2": r2["rate"], "N226": r226["rate"]},
                "noise_N226": r226n["rate"],
                "exact_short2": {"rate": round((r0["exact"] + r2["exact"])
                                              / (r0["n"] + r2["n"]), 4)},
                "core": {k: v["rate"] for k, v in core.items()},
                "indist": indist,
                "axes": {"ms_per_token_N2": ax2["prefill_ms_per_token"],
                         "ms_per_token_N226": ax226["prefill_ms_per_token"],
                         "peak_mem_GB": mem["peak_alloc_GB"]},
                "memory": {"state_MB": mem["account_4"]["state_MB"],
                           "grow_slots": mem["grow_slots"]},
                "three_columns": {
                    "memory": {"peak_delta_MB": mem["peak_delta_MB"],
                               "state_MB": mem["account_4"]["state_MB"]},
                    "long_context": {"N226_firststep": r226["rate"],
                                     "N226_noise": r226n["rate"]},
                    "addressability": {"N2_minus_N226": round(r2["rate"] - r226["rate"], 4),
                                       "N0_minus_N2": round(r0["rate"] - r2["rate"], 4)},
                },
            })
        finally:
            restore()
    obj = {"experiment": "P0.20 2^5=32 格（跨 chunk 档位：N=0/2/226）",
           "ckpt": os.path.basename(ckpt), "step": step, "chunk": CHUNK,
           "factor_definition": {
               "rule": "1=训练所得覆盖律；0=冻结回均匀 a=0.5+全写平均",
               "limit": "1=固定 4 槽；0=每 chunk 追加槽（S 随 L 增长，仅对照）",
               "readout": "1=wo_r 读出开；0=wo_r 置零",
               "phase": "1=逐槽 a；0=共享一个 a",
               "recompute": "1=converge 迭代；0=closed_form 一次求值"},
           "cells": cells}
    json.dump(obj, open(os.path.join(RUNS, out_path), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("grid ->", out_path, len(cells))


def run_counterfactual(ckpt, detach_ckpt=None, quick=False,
                       out_name="v2_p0_20_counterfactual.json"):
    m, cfg, step, miss, unexp = V.build(ckpt)
    rows, meta = load_anchors20()
    rng = random.Random(SEED)
    n = 5 if quick else 20
    sets = {}
    for t, k in ((0, "firststep"), (2, "firststep"), (226, "firststep"), (226, "noise")):
        sets["%d_%s" % (t, k)] = [x for x in rows if x["tier"] == t and x["kind"] == k][:n]
    id226 = V.encode(sets["226_firststep"][0]["prompt"], V.STOI) + [V.EOS]

    def snap(label, sw):
        restore = V.apply_switches(m, sw)
        try:
            r = {"label": label, "switches": sw,
                 "a_profile": a_profile(m)}
            for k, rows_k in sets.items():
                r[k] = V.eval_rows(m, rows_k, mode="state")
            r["axes_226"] = V.measure_axis(m, id226)
            r["mem_226"] = V.peak_mem(m, id226)
            return r
        finally:
            restore()

    base = snap("all_on（训练配置）", {"rule": 1, "limit": 1, "readout": 1,
                                       "phase": 1, "recompute": 1})
    arms = {}
    arms["1_frozen_uniform"] = snap("覆盖律冻结回均匀衰减+全写平均",
                                    {"rule": 0, "limit": 1, "readout": 1,
                                     "phase": 1, "recompute": 1})
    arms["2_state_grows"] = snap("S 随 L 增长（槽追加，仅对照）",
                                 {"rule": 1, "limit": 0, "readout": 1,
                                  "phase": 1, "recompute": 1})
    arms["3_readout_off"] = snap("读出关断（wo_r=0）",
                                 {"rule": 1, "limit": 1, "readout": 0,
                                  "phase": 1, "recompute": 1})
    arms["4_recompute_off"] = snap("持续重算 off（closed_form）",
                                   {"rule": 1, "limit": 1, "readout": 1,
                                    "phase": 1, "recompute": 0})
    arms["5_phase_off"] = snap("a 相位合并（逐槽->共享）",
                               {"rule": 1, "limit": 1, "readout": 1,
                                "phase": 0, "recompute": 1})
    detach = None
    if detach_ckpt and os.path.exists(detach_ckpt):
        md, cd, sd, _, _ = V.build(detach_ckpt)
        detach = {"ckpt": os.path.basename(detach_ckpt), "step": sd,
                  "a_profile": a_profile(md),
                  "core": V.eval_core(md, V.core_battery())}
        for k, rows_k in sets.items():
            detach[k] = V.eval_rows(md, rows_k, mode="state")

    def dlt(a, b, k):
        return round(b[k]["rate"] - a[k]["rate"], 4)

    scal = {k: {"base": base[k]["rate"]} for k in sets}
    effects = {}
    for name in ("1_frozen_uniform", "3_readout_off", "5_phase_off"):
        effects[name] = {k: dlt(base, arms[name], k) for k in sets}
    effects["4_recompute_off"] = {
        "exact_deltas": {k: dlt(base, arms["4_recompute_off"], k) for k in sets},
        "ms_ratio_N226": round(arms["4_recompute_off"]["axes_226"]["prefill_ms"]
                               / base["axes_226"]["prefill_ms"], 4)}
    grow = arms["2_state_grows"]["mem_226"]
    nor = base["mem_226"]
    effects["2_state_grows_memory"] = {
        "normal": {"state_MB": nor["account_4"]["state_MB"],
                   "peak_delta_MB": nor["peak_delta_MB"], "grow_slots": nor["grow_slots"]},
        "grow": {"state_MB": grow["account_4"]["state_MB"],
                 "peak_delta_MB": grow["peak_delta_MB"], "grow_slots": grow["grow_slots"]},
        "state_bytes_ratio": round(grow["account_4"]["state_MB"]
                                   / (nor["account_4"]["state_MB"] + 1e-9), 1),
        "peak_delta_delta_MB": round(grow["peak_delta_MB"] - nor["peak_delta_MB"], 3),
        "tag": ("INCONCLUSIVE_SCALE" if (grow["peak_delta_MB"] - nor["peak_delta_MB"])
                < 0.01 * nor["peak_delta_MB"] * 10 else "VISIBLE"),
        "why": "S 本身是 KB 级（4 槽×64）；O(L) 对照在 4k 档只增加 KB 级状态，"
               "峰值显存被权重 45.9MB 主导 -> 该栏不能判 O(1) 优势，具名为采样尺度不足",
    }
    # 具名 INCONCLUSIVE：长档地板 + 短档天花板
    sat = {
        "N0_firststep": base["0_firststep"]["rate"],
        "N2_firststep": base["2_firststep"]["rate"],
        "N226_firststep": base["226_firststep"]["rate"],
        "N226_noise": base["226_noise"]["rate"],
        "floor_all_long": bool(base["226_firststep"]["rate"] <= 0.05
                               and base["226_noise"]["rate"] <= 0.05),
        "ceiling_N0": bool(base["0_firststep"]["rate"] >= 0.95),
    }
    sat["tags"] = []
    if sat["floor_all_long"]:
        sat["tags"].append("INCONCLUSIVE_FLOOR（长档全地板，关断无分辨力）")
    if sat["ceiling_N0"]:
        sat["tags"].append("INCONCLUSIVE_CEILING（N=0 单 chunk 天花板）")
    obj = {"experiment": "P0.20 四类关断（跨 chunk 档位重测）+ 压到看不见验收",
           "ckpt": os.path.basename(ckpt), "step": step, "chunk": CHUNK,
           "base": base, "arms": arms, "detach_arm": detach,
           "effects": effects, "saturation": sat,
           "measurement_artifact_guard": {
               "near_lossless_claim": False,
               "absorbing_structure_named": None,
               "freeze_rule_makes_loss_visible": any(
                   abs(v) >= 0.1 for v in effects["1_frozen_uniform"].values()),
               "detach_makes_loss_visible": (detach is not None and any(
                   abs(detach[k]["rate"] - base[k]["rate"]) >= 0.1 for k in sets)),
               "note": "无「接近无损」结论；两条关键关断是否让损失重新可见已逐条记录",
           }}
    json.dump(obj, open(os.path.join(RUNS, out_name), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print("counterfactual ->", out_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["full", "grid", "counterfactual", "selftest"])
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--out", default="v2_p0_20_train_20k_eval.json")
    ap.add_argument("--detach-ckpt", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cf-out", default="v2_p0_20_counterfactual.json")
    args = ap.parse_args()
    if args.mode == "full":
        obj = run_full(args.ckpt)
        rows, _ = load_anchors20()
        base = run_baseline(os.path.join(RUNS, "v2_p0_19_coverage_last.pt"),
                            "P0.19 覆盖律（同数据外推参考）")
        plain = run_baseline(os.path.join(RUNS, "v2_p0_16a_plainsea_ckpt_20000.pt"),
                             "P0.16A plain-sea")
        obj["baselines"] = {"p019": base, "plain_sea": plain}
        comp = {}
        for key in ("0_firststep", "2_firststep", "4_firststep", "29_firststep",
                    "226_firststep", "226_noise"):
            a = obj["ladder"][key]["vectors"]
            bn = base["anchors"][key]["vectors"]
            bp = plain["anchors"][key]["vectors"]
            m_n = min(len(a), len(bn), len(bp))
            a, bn, bp = a[:m_n], bn[:m_n], bp[:m_n]
            comp[key] = {"n": m_n, "p020": round(sum(a) / m_n, 4),
                         "p019": round(sum(bn) / m_n, 4),
                         "plain_sea": round(sum(bp) / m_n, 4),
                         "diff_vs_p019": round(sum(x - b for b, x in zip(bn, a)) / m_n, 4),
                         "ci95_vs_p019": boot_ci(bn, a),
                         "diff_vs_plain_sea": round(sum(x - b for b, x in zip(bp, a)) / m_n, 4),
                         "ci95_vs_plain_sea": boot_ci(bp, a)}
        obj["paired_bootstrap"] = comp
        json.dump(obj, open(os.path.join(RUNS, args.out), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print("full ->", args.out)
        print(" a:", obj["a_profile"])
        print(" key:", {k: v["rate"] for k, v in obj["ladder"].items()})
    elif args.mode == "grid":
        run_grid(args.ckpt, args.out, quick=args.quick)
    elif args.mode == "counterfactual":
        run_counterfactual(args.ckpt, args.detach_ckpt, quick=args.quick,
                           out_name=args.cf_out)
    else:
        m, cfg, step, _, _ = V.build(args.ckpt)
        rows, _ = load_anchors20()
        r = [x for x in rows if x["tier"] == 2 and x["kind"] == "firststep"][0]
        ids = V.encode(r["prompt"], V.STOI) + [V.EOS]
        print(json.dumps({"step": step, "a": a_profile(m),
                          "pred": V.gen_state(m, r["prompt"]), "gold": r["gold"],
                          "tokens": r["tokens"], "ms": V.measure_axis(m, ids),
                          "mem": V.peak_mem(m, ids)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
