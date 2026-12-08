"""P0.9 评估：7 模板增广的三层判据 + 真·模板留出测点（不训练）

数据前提：
  train = 7 模板 (V0,V1,V2,V3,H1,H3,H4) x 2500 组合（小数字档 5 倍权重）
  dev   = 7 模板 x 200 组合（样本内组合）
  H2    = `计算 %d + %d 是多少`（**未参与训练**，字符全在训练语料内）
          -> 本轮唯一的真·模板留出测点

三层判据（用户 2026-12-01 定）：
  L1 7 模板平均        > 50%
  L2 H1（去指令）单独   > 40%
  L3 1-10 档           > 50%

分支：
  三层全过 -> 加减法（扩减法到 7 模板 x 2500）
  H1 <40%  -> 指令依赖未消除，加无指令变体训练权重（如 H1 重复 2 倍）
  1-10 档 <50% -> 覆盖仍不足，扩到 max(a,b)<=20

★ 测点有效性规则（P0.8 教训）★
  任何测试模板必须先检查字符是否在词表 + 训练语料内，否则 0% 无意义。
  本脚本对每个测点打印 missing_chars，并对缺字测点标记 INVALID。

输出 runs/v2_p0_9_aug_h1h3h4.json
"""
from __future__ import annotations

import json
import os
import random
import re
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

MAX_NEW = 16
CKPT = os.path.join(RUNS, "v2_p0_9_aug_h1h3h4_last.pt")
OUT = os.path.join(RUNS, "v2_p0_9_aug_h1h3h4.json")
CKPT_TAG = "12000 steps"

TRAIN_TMPL = {
    "V0": "计算 %d + %d。只输出数字。",
    "V1": "计算 %d+%d。只输出数字。",
    "V2": "计算 %d + %d。",
    "V3": "计算 %d + %d 是多少？只输出数字。",
    "H1": "%d + %d 是多少？",
    "H3": "%d+%d 是多少？",
    "H4": "多少 是 %d + %d",
}
HELDOUT_TMPL = ("H2", "计算 %d + %d 是多少", "真·模板留出（未参与训练）")

N_EVAL = 200
SMALL_ALL = 100     # max(a,b)<=10 全 100 组合


def gen(eng, prompt):
    with torch.no_grad():
        cur = list(eng.encode(prompt) + [eng.eos])
        out = []
        for _ in range(MAX_NEW):
            lg = eng.model(torch.tensor([cur], device="cuda"))
            nx = int(lg[0, -1].argmax())
            if nx == eng.eos:
                break
            out.append(nx)
            cur.append(nx)
    return eng.decode(out).strip()


def tc(eng, prompt, answer):
    with torch.no_grad():
        pids = list(eng.encode(prompt)) + [eng.eos]
        ids = pids + list(eng.encode(answer))
        lg = eng.model(torch.tensor([ids], device="cuda"))
        logp = torch.log_softmax(lg[0], dim=-1)
        ans = eng.encode(answer)
        tot = sum(float(-logp[len(pids) - 1 + i, t]) for i, t in enumerate(ans))
        return tot / max(1, len(ans))


def run(eng, pairs, tmpl, want_ce=False):
    hit = empty = 0
    recs, ces = [], []
    for a, b in pairs:
        prompt = tmpl % (a, b)
        gold = str(a + b)
        pred = gen(eng, prompt)
        ok = pred == gold
        hit += ok
        empty += (pred == "")
        try:
            pv = int(pred)
        except ValueError:
            pv = None
        recs.append({"a": a, "b": b, "prompt": prompt, "gold": gold,
                     "pred": pred, "ok": ok,
                     "carry": (a % 10 + b % 10) >= 10,
                     "ones_match": pv is not None and pv % 10 == (a + b) % 10,
                     "small": max(a, b) <= 10})
        if want_ce:
            ces.append(tc(eng, prompt, gold))
    n = len(pairs)
    return {"n": n, "exact": hit, "rate": round(hit / n, 4),
            "empty": empty, "empty_rate": round(empty / n, 4),
            "ce_mean": round(sum(ces) / len(ces), 4) if ces else None,
            "recs": recs}


def main():
    for i, a in enumerate(sys.argv):
        if a == "--ckpt" and i + 1 < len(sys.argv):
            v = sys.argv[i + 1]
            globals()["CKPT"] = v if os.path.isabs(v) else os.path.join(RUNS, v)
        if a == "--tag" and i + 1 < len(sys.argv):
            globals()["CKPT_TAG"] = sys.argv[i + 1]
        if a == "--out" and i + 1 < len(sys.argv):
            globals()["OUT"] = os.path.join(RUNS, sys.argv[i + 1])

    if not os.path.exists(CKPT):
        raise SystemExit("missing %s" % CKPT)
    eng = D.Engine(CKPT)

    # ---- 测点有效性：字符是否在训练语料内 ----
    train_rows = D.load(os.path.join(RUNS, "simple_train_add_p09.jsonl"))
    seen_chars = set()
    for r in train_rows:
        seen_chars |= set(r["prompt"])
    non_digit_seen = sorted(c for c in seen_chars if not c.isdigit())

    def validity(tmpl):
        probe = tmpl % (38, 44)
        miss = sorted(c for c in set(probe) if not c.isdigit() and c not in seen_chars)
        return {"probe": probe, "missing_chars": miss,
                "valid": not miss}

    # ---- 评估组合 ----
    all_pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    small_pairs = [(a, b) for a, b in all_pairs if max(a, b) <= 10]
    rng = random.Random(20261203)
    eval_pairs = rng.sample(all_pairs, N_EVAL)

    # ---- L1：7 模板平均 ----
    per = {}
    for k, tmpl in TRAIN_TMPL.items():
        r = run(eng, eval_pairs, tmpl)
        v = validity(tmpl)
        per[k] = {"n": r["n"], "exact": r["exact"], "rate": r["rate"],
                  "empty_rate": r["empty_rate"],
                  "missing_chars": v["missing_chars"], "valid": v["valid"]}
        print("%-3s %3d/%-3d = %5.1f%% | 空 %4.1f%% | %s"
              % (k, r["exact"], r["n"], 100 * r["rate"],
                 100 * r["empty_rate"], tmpl % (38, 44)))
    l1 = sum(per[k]["rate"] for k in TRAIN_TMPL) / len(TRAIN_TMPL)

    # ---- L2：H1 单独 ----
    l2 = per["H1"]["rate"]

    # ---- L3：1-10 档（全 100 组合，用 V0 模板）----
    r_small = run(eng, small_pairs, TRAIN_TMPL["V0"])
    l3 = r_small["rate"]
    # 小数字档在多模板下的平均（更稳健）
    small_multi = []
    for k in ("V0", "V1", "H1"):
        rr = run(eng, small_pairs[:60], TRAIN_TMPL[k])
        small_multi.append((k, rr["rate"]))
    l3_multi = sum(r for _, r in small_multi) / len(small_multi)

    # ---- 真·模板留出 H2 ----
    k2, t2, d2 = HELDOUT_TMPL
    r_h2 = run(eng, eval_pairs, t2, want_ce=True)
    v2_ = validity(t2)

    # ---- CE 曲线 ----
    # report 文件名跟随 ckpt 前缀（--ckpt 覆盖时也要跟着变），否则会取到旧 run 的曲线
    ce = None
    prefix = os.path.basename(CKPT)
    if prefix.endswith("_last.pt"):
        prefix = prefix[: -len("_last.pt")]
    rp = os.path.join(RUNS, "%s_report.json" % prefix)
    if "--report" in sys.argv:
        j = sys.argv.index("--report")
        if j + 1 < len(sys.argv):
            rp = os.path.join(RUNS, sys.argv[j + 1])
    if os.path.exists(rp):
        rep = json.load(open(rp, encoding="utf-8"))
        curve = rep["curve"]
        tail = curve[-4:]
        ce = {"first": round(curve[0]["ce_probe"], 4),
              "last": round(curve[-1]["ce_probe"], 4),
              "min": round(min(c["ce_probe"] for c in curve), 4),
              "min_step": min(curve, key=lambda c: c["ce_probe"])["step"],
              "tail_last4": [{"step": c["step"], "ce": round(c["ce_probe"], 4)}
                             for c in tail],
              "still_decreasing": (curve[-1]["ce_probe"] < curve[-5]["ce_probe"]
                                   if len(curve) >= 5 else None),
              "curve": [{"step": c["step"], "ce": round(c["ce_probe"], 4)}
                        for c in curve]}

    p1, p2, p3 = l1 > 0.50, l2 > 0.40, l3 > 0.50
    if p1 and p2 and p3:
        verdict = "THREE_LAYERS_PASSED"
        nxt = "加减法：扩减法到 7 模板 x 2500"
    elif l2 < 0.40:
        verdict = "INSTRUCTION_DEPENDENCE_REMAINS"
        nxt = "加「无指令」变体的训练权重（如 H1 重复 2 倍）后重测"
    elif l3 < 0.50:
        verdict = "SMALL_NUMBER_COVERAGE_INSUFFICIENT"
        nxt = "扩到 max(a,b)<=20"
    else:
        verdict = "PARTIAL"
        nxt = "看具体未过项"

    out = {
        "experiment": "P0.9 · 7 模板增广（含 H1/H3/H4）+ 小数字档过采样",
        "ckpt": os.path.basename(CKPT), "ckpt_tag": CKPT_TAG,
        "why": ("P0.8 增广解决了字符级变化（去空格 4.0%->54.5%），"
                "但 H1 去指令后 0.0%（空输出 9.5%）。本轮把 H1/H3/H4 纳入训练，"
                "并把 max(a,b)<=10 的小数字档提权到 5 倍。"),
        "config": {"preset": "0.25oc", "lr": 2e-5, "loss": "CE only",
                   "sea": False, "rope_theta": 10000, "steps": 12000,
                   "train_rows": len(train_rows), "templates": 7,
                   "small_weight": 5, "epochs": round(12000 / len(train_rows), 2),
                   "train_file": "simple_train_add_p09.jsonl"},
        "measurement_validity_rule": {
            "chars_in_training_prompts": "".join(non_digit_seen),
            "rule": ("测试模板必须只含训练已见字符；否则 0% 是预期结果，不是失败。"),
            "heldout_H2": {**v2_, "template": t2, "desc": d2},
        },
        "layer1_seven_templates": {
            "per_template": per, "mean_rate": round(l1, 4),
            "criterion": ">50%", "passed": p1},
        "layer2_H1_no_instruction": {
            "template": TRAIN_TMPL["H1"], "n": per["H1"]["n"],
            "exact": per["H1"]["exact"], "rate": l2,
            "criterion": ">40%", "passed": p2},
        "layer3_small_band": {
            "template_used": TRAIN_TMPL["V0"],
            "n": r_small["n"], "exact": r_small["exact"], "rate": l3,
            "multi_template": [{"template": k, "rate": r}
                               for k, r in small_multi],
            "multi_template_mean": round(l3_multi, 4),
            "criterion": ">50%", "passed": p3},
        "heldout_H2_result": {
            "template": t2, "n": r_h2["n"], "exact": r_h2["exact"],
            "rate": r_h2["rate"], "empty_rate": r_h2["empty_rate"],
            "ce_mean": r_h2["ce_mean"], "valid": v2_["valid"],
            "samples": [{k: v for k, v in x.items() if k != "ce"}
                        for x in r_h2["recs"][:10]]},
        "ce_curve": ce,
        "verdict": verdict,
        "next_step": nxt,
        "layers_passed": {"L1": p1, "L2": p2, "L3": p3},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    print("L1 7 模板平均 %.1f%%  (判据 >50%%)  -> %s"
          % (100 * l1, "过" if p1 else "不过"))
    print("L2 H1 去指令 %.1f%%  (判据 >40%%)  -> %s"
          % (100 * l2, "过" if p2 else "不过"))
    print("L3 1-10 档 %.1f%% (多模板均 %.1f%%)  (判据 >50%%)  -> %s"
          % (100 * l3, 100 * l3_multi, "过" if p3 else "不过"))
    print("留出 H2 %-22s %3d/%-3d = %5.1f%% | 空 %4.1f%% | 缺字 %s"
          % (t2 % (38, 44), r_h2["exact"], r_h2["n"], 100 * r_h2["rate"],
             100 * r_h2["empty_rate"], v2_["missing_chars"] or "无"))
    if ce:
        print("CE 首 %.4f 末 %.4f 最低 %.4f (step %d) | 末段仍在降: %s"
              % (ce["first"], ce["last"], ce["min"], ce["min_step"],
                 ce["still_decreasing"]))
    print("VERDICT:", verdict)
    print("NEXT:", nxt)
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
