"""P0.16A 评估：七层 + 三轴 + 锚点召回 + 反事实四格（不训练）

用法：
  full          某 ckpt 的完整评估（L1-L7 + ms/显存 + 锚点 + 逐样本向量）
  counterfactual 选择性 ckpt 的四格（写门控 on/off × 精度分档 on/off）
  compare       两个 full 产物做配对 bootstrap（selective vs plain-sea）

测点（避开地板/天花板）：
  L3 状态（V0，100）、L4 列表 24 组合（每格 30）、L7 留出措辞删（T5/T6，40）
  L1/L2/L5/L6 仍报，但主判据用中间难度项。
  C1 锚点：v2_p0_16a_anchor_testset.json（5 个长度档：33/100/166/299/499 token）

★ 从 ckpt 里的 cfg 原样构建模型（保留 selective_write 等新字段），
  不能用 D.Engine（它按 SODConfig 字段过滤，会丢掉新开关）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import sod_layer as SL                       # noqa: E402
from types import SimpleNamespace             # noqa: E402

_s = importlib.util.spec_from_file_location(
    "E15", os.path.join(ROOT, "scripts", "v2_p0_15_eval.py"))
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)

SEED = 20261206
N_EVAL = 100
N_L4 = 30
N_L6 = 100
N_L7 = 40
N_ANCHOR_PER_TIER = 100


def load_vocab():
    toks = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"),
                          encoding="utf-8"))["tokens"]
    return toks, {t: i for i, t in enumerate(toks)}


class Eng:
    def __init__(self, model, cfg, toks):
        self.model, self.cfg, self.tokens = model, cfg, toks
        self.stoi = {t: i for i, t in enumerate(toks)}
        self.eos = self.stoi["<EOS>"]

    def encode(self, text):
        return [self.stoi.get(c, self.stoi["<UNK>"]) for c in text]

    def decode(self, ids):
        return "".join(self.tokens[i] for i in ids
                       if 0 <= i < len(self.tokens) and i > 2)


def build(ckpt, overrides=None):
    blob = torch.load(ckpt, map_location="cuda", weights_only=False)
    cfg = SimpleNamespace(**blob["cfg"])      # 保留 selective_write 等新字段
    for k, v in (overrides or {}).items():
        setattr(cfg, k, v)
    m = SL.SODModel(cfg).cuda()
    miss, unexp = m.load_state_dict(blob["model"], strict=False)
    m.eval()
    return m, cfg, blob.get("step"), list(miss), list(unexp)


def gen_max(eng, prompt, max_new=8):
    with torch.no_grad():
        cur = list(eng.encode(prompt) + [eng.eos])
        out = []
        for _ in range(max_new):
            lg = eng.model(torch.tensor([cur], device="cuda"))
            nx = int(lg[0, -1].argmax())
            if nx == eng.eos:
                break
            out.append(nx)
            cur.append(nx)
    return eng.decode(out).strip()


def core_probe(eng, pairs):
    """中间难度逐样本向量（同一 seed -> 两臂同一批题）。"""
    out = {"state_V0": [], "list_del_p2_T2": [], "list_ins_p2_T2": [], "list_del_p2_T5": []}
    for (a, b) in pairs:
        dA, dB = E.deltas(a, b)
        gold = "%d,%d" % (a - dA, b + dB)
        pred = E.gen(eng, E.STATE_T["V0"] % {"a0": a, "b0": b, "dA": dA, "dB": dB})
        out["state_V0"].append(1 if pred == gold else 0)
        x, y, z, w = E.legal(a, b)
        gold, _ = E.list_answer("del", 2, x, y, z, w)
        out["list_del_p2_T2"].append(
            1 if E.gen(eng, E.list_prompt("del", 2, E.TAILS["T2"], x, y, z, w)) == gold else 0)
        gold, _ = E.list_answer("ins", 2, x, y, z, w)
        out["list_ins_p2_T2"].append(
            1 if E.gen(eng, E.list_prompt("ins", 2, E.TAILS["T2"], x, y, z, w)) == gold else 0)
        gold, _ = E.list_answer("del", 2, x, y, z, w)
        out["list_del_p2_T5"].append(
            1 if E.gen(eng, E.list_prompt("del", 2, E.HELDOUT_TAILS["T5"], x, y, z, w)) == gold else 0)
    return out


def anchor_eval(eng, testset, n_per_tier=None, tiers=None):
    res = {}
    n_per_tier = n_per_tier or N_ANCHOR_PER_TIER
    for tier in (tiers or testset["filler_counts"]):
        rows = [s for s in testset["samples"] if s["filler_count"] == tier][:n_per_tier]
        hit = rec = 0
        preds = []
        for s in rows:
            pred = gen_max(eng, s["prompt"], 6)
            hit += (pred == s["gold"])
            rec += (s["recency_gold"] is not None and pred == s["recency_gold"])
            if len(preds) < 5:
                preds.append({"gold": s["gold"], "pred": pred,
                              "recency_gold": s["recency_gold"]})
        res[str(tier)] = {"n": len(rows), "exact": hit, "rate": round(hit / len(rows), 4),
                          "recency_match": rec, "recency_rate": round(rec / len(rows), 4),
                          "samples": preds,
                          "tokens": testset["token_lengths"][str(tier)]["mean"]}
    return res


def ms_mem(ckpt, overrides=None, steps=50):
    o = dict(overrides or {})
    o["grad_checkpoint"] = False          # 与历史三轴基准同口径
    m, cfg, _, _, _ = build(ckpt, o)
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-5)
    ids = torch.randint(0, 100, (1, 64), device="cuda")
    for _ in range(5):
        loss, _ = m(ids, ids)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        loss, _ = m(ids, ids)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / steps * 1000
    del opt, ids, loss
    torch.cuda.empty_cache()
    m2, _, _, _, _ = build(ckpt, o)
    m2.train()
    torch.cuda.reset_peak_memory_stats()
    ids2 = torch.randint(0, 100, (4, 1024), device="cuda")
    loss2, _ = m2(ids2, ids2)
    loss2.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1e9
    del m2, ids2, loss2
    torch.cuda.empty_cache()
    return round(ms, 2), round(peak, 3)


def full(ckpt, out, overrides=None, label=None):
    toks, _ = load_vocab()
    m, cfg, step, miss, unexp = build(ckpt, overrides)
    eng = Eng(m, cfg, toks)
    rng = random.Random(SEED)
    all_pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    eval_pairs = rng.sample(all_pairs, N_EVAL)
    list_pairs = rng.sample(all_pairs, 40)

    # L1-L3
    add_res = {k: E.eval_arith(eng, eval_pairs, "add", k) for k in E.KEYS7}
    sub_res = {k: E.eval_arith(eng, eval_pairs, "sub", k) for k in E.KEYS7}
    st_res = {k: E.eval_state(eng, eval_pairs, k) for k in E.KEYS7}
    l1 = sum(add_res[k]["rate"] for k in E.KEYS7) / 7
    l2 = sum(sub_res[k]["rate"] for k in E.KEYS7) / 7
    l3 = sum(st_res[k]["rate"] for k in E.KEYS7) / 7
    # L4/L5
    combo = {}
    for op in ("del", "ins"):
        for pos in (1, 2, 3):
            for tk in E.TAILS:
                ck = "%s_p%d_%s" % (op, pos, tk)
                combo[ck] = E.eval_list_combo(eng, list_pairs, op, pos, E.TAILS[tk], n=N_L4)
    l4 = sum(v["rate"] for v in combo.values()) / len(combo)
    l5 = sum(v["len_ok_rate"] for v in combo.values()) / len(combo)
    # L6
    l6 = {}
    for op in ("del", "ins"):
        per = {}
        for pos in (1, 2, 3):
            gold, _ = E.list_answer(op, pos, E.FIX_X, E.FIX_Y, E.FIX_Z, E.FIX_W)
            hit = sum(1 for _ in range(N_L6)
                      if E.gen(eng, E.list_prompt(op, pos, E.L6_TAIL,
                                                  E.FIX_X, E.FIX_Y, E.FIX_Z, E.FIX_W)) == gold)
            per[pos] = {"n": N_L6, "exact": hit, "rate": round(hit / N_L6, 4)}
        l6[op] = per
    # L7
    l7 = {}
    for tk in E.HELDOUT_TAILS:
        l7[tk] = {op: E.eval_heldout(eng, list_pairs, tk, n=N_L7, op=op)
                  for op in ("del", "ins")}
    # 锚点
    testset = json.load(open(os.path.join(RUNS, "v2_p0_16a_anchor_testset.json"),
                             encoding="utf-8"))
    anchors = anchor_eval(eng, testset)
    # 逐样本向量
    core = core_probe(eng, eval_pairs[:100])
    ms, peak = ms_mem(ckpt, overrides)

    out_obj = {
        "experiment": "P0.16A 选择性精度 + 选择性写入（20k pilot）",
        "label": label or os.path.basename(ckpt),
        "ckpt": os.path.basename(ckpt), "step": step,
        "arch": ("纯 Transformer 主干（P0.15 权重）+ 2 个海流块（第 3/6 层，全新初始化）；"
                 "不是 6 层全海流，也不是无 FFN"),
        "cfg": {"selective_write": getattr(cfg, "selective_write", False),
                "anchor_slots": getattr(cfg, "anchor_slots", 0),
                "anchor_precision": getattr(cfg, "anchor_precision", "fp16"),
                "work_precision": getattr(cfg, "work_precision", "none"),
                "overwrite_rule": getattr(cfg, "overwrite_rule", "none"),
                "no_sea": getattr(cfg, "no_sea", False)},
        "init_missing_keys": len(miss), "init_unexpected_keys": len(unexp),
        "L1_add": {"mean_rate": round(l1, 4), "per_template": add_res},
        "L2_sub": {"mean_rate": round(l2, 4), "per_template": sub_res},
        "L3_state": {"mean_rate": round(l3, 4), "per_template": st_res},
        "L4_list": {"mean_rate": round(l4, 4), "per_combo": combo},
        "L5_length": {"mean_rate": round(l5, 4)},
        "L6_position": l6,
        "L7_heldout": l7,
        "core_probe": {k: {"n": len(v), "rate": round(sum(v) / len(v), 4)}
                       for k, v in core.items()},
        "core_vectors": core,
        "anchor_recall": anchors,
        "axes": {"exact_core_mean": round(
            sum(sum(v) / len(v) for v in core.values()) / len(core), 4),
            "ms_per_step": ms, "peak_mem_GB": peak,
            "ms_protocol": "B=1 T=64, 50 步 forward+backward+AdamW",
            "mem_protocol": "B=4 T=1024, forward+backward"},
    }
    json.dump(out_obj, open(os.path.join(RUNS, out), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("== %s (step %s)" % (label or out, step))
    print("  L1 %.1f L2 %.1f L3 %.1f | L4 %.1f L5 %.1f"
          % (100 * l1, 100 * l2, 100 * l3, 100 * l4, 100 * l5))
    print("  L6 del", {p: round(100 * l6["del"][p]["rate"], 1) for p in (1, 2, 3)},
          "ins", {p: round(100 * l6["ins"][p]["rate"], 1) for p in (1, 2, 3)})
    print("  L7", {tk: {op: round(100 * l7[tk][op]["rate"], 1) for op in ("del", "ins")}
                   for tk in l7})
    print("  core", out_obj["core_probe"])
    print("  anchors", {k: v["rate"] for k, v in anchors.items()})
    print("  axes", out_obj["axes"])
    return out_obj


def light_eval(ckpt, overrides=None):
    """反事实用的轻量评估：core probe + 锚点 + 三轴（跳过 L1-L7 全量）。"""
    toks, _ = load_vocab()
    m, cfg, step, miss, unexp = build(ckpt, overrides)
    eng = Eng(m, cfg, toks)
    rng = random.Random(SEED)
    all_pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    eval_pairs = rng.sample(all_pairs, N_EVAL)
    core = core_probe(eng, eval_pairs[:60])
    testset = json.load(open(os.path.join(RUNS, "v2_p0_16a_anchor_testset.json"),
                             encoding="utf-8"))
    anchors = anchor_eval(eng, testset, n_per_tier=30, tiers=[0, 8, 28])
    ms, peak = ms_mem(ckpt, overrides)
    return {"core_vectors": core, "anchors": anchors, "ms": ms, "peak": peak}


def counterfactual(ckpt, out):
    rows = []
    base = {"selective_write": True, "work_precision": "int4", "anchor_precision": "fp16"}
    cells = {
        "gate_on_prec_on": {},
        "gate_on_prec_off": {"work_precision": "none", "anchor_precision": "none"},
        "gate_off_prec_on": {"selective_write": False},
        "gate_off_prec_off": {"selective_write": False, "work_precision": "none",
                              "anchor_precision": "none"},
        "anchor_int4_prec_on": {"anchor_precision": "int4"},
    }
    for name, ov in cells.items():
        o = dict(base)
        o.update(ov)
        obj = light_eval(ckpt, o)
        core = {k: {"n": len(v), "rate": round(sum(v) / len(v), 4)}
                for k, v in obj["core_vectors"].items()}
        rows.append({
            "cell": name, "overrides": o,
            "core": core,
            "core_vectors": obj["core_vectors"],
            "anchor_rates": {k: v["rate"] for k, v in obj["anchors"].items()},
            "ms_per_step": obj["ms"], "peak_mem_GB": obj["peak"],
        })
    json.dump({"experiment": "P0.16A 反事实（选择性 ckpt）",
               "ckpt": os.path.basename(ckpt),
               "note": "gate_on_prec_on = 训练配置；gate_on_prec_off = 精度分档关；"
                       "gate_off_* = 写门控关（回退全写）；anchor_int4 = 锚点槽压 int4",
               "cells": rows},
              open(os.path.join(RUNS, out), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    for r in rows:
        ar = r["anchor_rates"]
        print("  %-22s core L3 %.1f L4ins %.1f L7 %.1f | anchor %s | %.1fms %.3fGB"
              % (r["cell"], 100 * r["core"]["state_V0"]["rate"],
                 100 * r["core"]["list_ins_p2_T2"]["rate"],
                 100 * r["core"]["list_del_p2_T5"]["rate"],
                 " ".join("N%s=%.0f" % (k, 100 * v) for k, v in sorted(ar.items())),
                 r["ms_per_step"], r["peak_mem_GB"]))
    print("->", out)


def boot_ci(a, b, n=1000, seed=SEED):
    rng = random.Random(seed)
    d = []
    for _ in range(n):
        idx = [rng.randrange(len(a)) for _ in range(len(a))]
        d.append(sum(b[i] - a[i] for i in idx) / len(idx))
    d.sort()
    return round(d[int(0.025 * n)], 4), round(d[int(0.975 * n)], 4)


def compare(a_path, b_path, out):
    A = json.load(open(os.path.join(RUNS, a_path), encoding="utf-8"))
    B = json.load(open(os.path.join(RUNS, b_path), encoding="utf-8"))
    rows = {}
    for name in A["core_vectors"]:
        va, vb = A["core_vectors"][name], B["core_vectors"][name]
        rows[name] = {"a_rate": round(sum(va) / len(va), 4),
                      "b_rate": round(sum(vb) / len(vb), 4),
                      "diff_b_minus_a": round((sum(vb) - sum(va)) / len(va), 4),
                      "ci95": list(boot_ci(va, vb))}
    anchors = {}
    for tier in A["anchor_recall"]:
        anchors[tier] = {"selective": A["anchor_recall"][tier]["rate"],
                         "plainsea": B["anchor_recall"][tier]["rate"]}
    obj = {
        "experiment": "P0.16A 两臂比较（selective vs plain-sea，20k）",
        "a": A["ckpt"], "b": B["ckpt"],
        "a_cfg": A["cfg"], "b_cfg": B["cfg"],
        "paired_bootstrap": rows,
        "anchors": anchors,
        "axes": {"selective": A["axes"], "plainsea": B["axes"]},
    }
    json.dump(obj, open(os.path.join(RUNS, out), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("compare ->", out)
    for k, v in rows.items():
        print("  %-18s %.1f%% vs %.1f%%  diff %+0.1fpp CI %s"
              % (k, 100 * v["a_rate"], 100 * v["b_rate"],
                 100 * v["diff_b_minus_a"], v["ci95"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["full", "counterfactual", "compare"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--a", default=None)
    ap.add_argument("--b", default=None)
    args = ap.parse_args()
    if args.mode == "full":
        full(args.ckpt, args.out, label=args.label)
    elif args.mode == "counterfactual":
        counterfactual(args.ckpt, args.out)
    else:
        compare(args.a, args.b, args.out)


if __name__ == "__main__":
    main()
