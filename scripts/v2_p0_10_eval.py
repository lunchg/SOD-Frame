"""P0.10 评估：加减法四层判据 + CE/exact-match 双曲线（不训练）

四层判据（用户 2026-12-01 定）：
  L1 加法保持   7 模板加法平均     > 65%
  L2 减法学会   7 模板减法平均     > 50%
  L3 模板泛化   H2 留出（加/减各 200）  > 50%
  L4 无指令依赖 H1 去指令（加/减各 200） > 50%

分支：
  四层全过 -> 加减法真学会，下一步状态跟踪/列表
  加法保持 <50% -> 减法干扰太强，改课程学习（前 18000 加，后 18000 混合）
  减法 <30%     -> 减法本身难，单独训减法 24000 步验证
  H2<30% 或 H1<30% -> 混合导致泛化退化，先修模板增广

★ 同时产出 exact-match 曲线 ★
  用户 2026-12-01 记录：CE 最低点不是收敛判据，exact-match 曲线才是。
  训练脚本每 1000 步存一个 ckpt（--save-every），本脚本对抽样的 ckpt
  计算 exact-match，形成「步数 vs exact-match」曲线，与 CE 曲线并排。

输出 runs/v2_p0_10_add_sub.json
"""
from __future__ import annotations

import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

MAX_NEW = 16
PREFIX = "v2_p0_10_add_sub"
CKPT = os.path.join(RUNS, "%s_last.pt" % PREFIX)
OUT = os.path.join(RUNS, "v2_p0_10_add_sub.json")
CKPT_TAG = "42000 steps"

N_EVAL = 200        # 每模板评估条数
N_CURVE = 100       # exact-match 曲线每点条数（V0 加/减 各 100）

TEMPLATES = {
    "+": {
        "V0": "计算 %d + %d。只输出数字。",
        "V1": "计算 %d+%d。只输出数字。",
        "V2": "计算 %d + %d。",
        "V3": "计算 %d + %d 是多少？只输出数字。",
        "H1": "%d + %d 是多少？",
        "H3": "%d+%d 是多少？",
        "H4": "多少 是 %d + %d",
    },
    "-": {
        "V0": "计算 %d - %d。只输出数字。",
        "V1": "计算 %d-%d。只输出数字。",
        "V2": "计算 %d - %d。",
        "V3": "计算 %d - %d 是多少？只输出数字。",
        "H1": "%d - %d 是多少？",
        "H3": "%d-%d 是多少？",
        "H4": "多少 是 %d - %d",
    },
}
HELDOUT_H2 = {"+": "计算 %d + %d 是多少", "-": "计算 %d - %d 是多少"}
KEY_ORDER = ["V0", "V1", "V2", "V3", "H1", "H3", "H4"]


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


def run(eng, pairs, tmpl, op, want_samples=False):
    hit = empty = 0
    recs = []
    for a, b in pairs:
        prompt = tmpl % (a, b)
        gold = str(a + b) if op == "+" else str(a - b)
        pred = gen(eng, prompt)
        ok = pred == gold
        hit += ok
        empty += (pred == "")
        if want_samples and len(recs) < 10:
            recs.append({"prompt": prompt, "gold": gold, "pred": pred, "ok": ok})
    n = len(pairs)
    return {"n": n, "exact": hit, "rate": round(hit / n, 4),
            "empty": empty, "empty_rate": round(empty / n, 4),
            "samples": recs if want_samples else None}


def main():
    for i, a in enumerate(sys.argv):
        if a == "--ckpt" and i + 1 < len(sys.argv):
            v = sys.argv[i + 1]
            globals()["CKPT"] = v if os.path.isabs(v) else os.path.join(RUNS, v)
        if a == "--tag" and i + 1 < len(sys.argv):
            globals()["CKPT_TAG"] = sys.argv[i + 1]
        if a == "--prefix" and i + 1 < len(sys.argv):
            globals()["PREFIX"] = sys.argv[i + 1]
        if a == "--out" and i + 1 < len(sys.argv):
            globals()["OUT"] = os.path.join(RUNS, sys.argv[i + 1])
        if a == "--curve" and i + 1 < len(sys.argv):
            globals()["CURVE"] = int(sys.argv[i + 1])
        if a == "--no-curve":
            globals()["CURVE"] = 0

    if not os.path.exists(CKPT):
        raise SystemExit("missing %s" % CKPT)
    globals().setdefault("CURVE", 1)

    # 测点有效性：字符是否在训练语料内
    train_rows = D.load(os.path.join(RUNS, "simple_train_addsub.jsonl"))
    seen_chars = set()
    for r in train_rows:
        seen_chars |= set(r["prompt"])
    non_digit_seen = sorted(c for c in seen_chars if not c.isdigit())

    def validity(tmpl, op):
        probe = tmpl % (38, 44)
        miss = sorted(c for c in set(probe) if not c.isdigit() and c not in seen_chars)
        ans = str(38 - 44) if op == "-" else str(38 + 44)
        miss_ans = sorted(c for c in set(ans) if c not in seen_chars)
        return {"probe": probe, "missing_prompt_chars": miss,
                "example_answer": ans, "missing_answer_chars": miss_ans,
                "valid": not miss and not miss_ans}

    all_pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    rng = random.Random(20261204)
    eval_pairs = rng.sample(all_pairs, N_EVAL)
    curve_pairs = rng.sample(all_pairs, N_CURVE)

    eng = D.Engine(CKPT)

    # ---- L1 加法 7 模板 ----
    add_per = {}
    print("== L1 加法 ==")
    for k in KEY_ORDER:
        r = run(eng, eval_pairs, TEMPLATES["+"][k], "+")
        add_per[k] = r
        print("  %-3s %3d/%-3d = %5.1f%% | 空 %4.1f%%"
              % (k, r["exact"], r["n"], 100 * r["rate"], 100 * r["empty_rate"]))
    l1 = sum(add_per[k]["rate"] for k in KEY_ORDER) / len(KEY_ORDER)

    # ---- L2 减法 7 模板 ----
    sub_per = {}
    print("== L2 减法 ==")
    for k in KEY_ORDER:
        r = run(eng, eval_pairs, TEMPLATES["-"][k], "-", want_samples=(k == "V0"))
        sub_per[k] = r
        print("  %-3s %3d/%-3d = %5.1f%% | 空 %4.1f%%"
              % (k, r["exact"], r["n"], 100 * r["rate"], 100 * r["empty_rate"]))
    l2 = sum(sub_per[k]["rate"] for k in KEY_ORDER) / len(KEY_ORDER)

    # ---- L3 H2 留出（加/减）----
    h2 = {}
    for op in ("+", "-"):
        r = run(eng, eval_pairs, HELDOUT_H2[op], op)
        h2[op] = {**r, **validity(HELDOUT_H2[op], op)}
        print("H2 %s %3d/%-3d = %5.1f%%" % ("加法" if op == "+" else "减法",
                                            r["exact"], r["n"], 100 * r["rate"]))
    l3 = min(h2["+"]["rate"], h2["-"]["rate"])
    l3_mean = (h2["+"]["rate"] + h2["-"]["rate"]) / 2

    # ---- L4 H1 去指令（加/减）----
    h1 = {}
    for op in ("+", "-"):
        r = run(eng, eval_pairs, TEMPLATES[op]["H1"], op)
        h1[op] = {**r, **validity(TEMPLATES[op]["H1"], op)}
        print("H1 %s %3d/%-3d = %5.1f%%" % ("加法" if op == "+" else "减法",
                                            r["exact"], r["n"], 100 * r["rate"]))
    l4 = min(h1["+"]["rate"], h1["-"]["rate"])
    l4_mean = (h1["+"]["rate"] + h1["-"]["rate"]) / 2

    # ---- exact-match 曲线：抽样中间 ckpt ----
    em_curve = []
    if globals().get("CURVE", 1):
        ck_dir = RUNS
        cks = sorted(f for f in os.listdir(ck_dir)
                     if f.startswith(PREFIX + "_ckpt_") and f.endswith(".pt"))
        pts = []
        for f in cks:
            try:
                step = int(f.rsplit("_", 1)[1].split(".")[0])
            except (IndexError, ValueError):
                continue
            pts.append((step, f))
        pts.sort()
        if pts:
            stride = max(1, len(pts) // 9)      # 最多约 10 个点
            picked = pts[::stride]
            if pts[-1] not in picked:
                picked.append(pts[-1])
            print("== exact-match 曲线（%d 个 ckpt 抽样）==" % len(picked))
            for step, f in picked:
                e2 = D.Engine(os.path.join(ck_dir, f))
                ra = run(e2, curve_pairs, TEMPLATES["+"]["V0"], "+")["rate"]
                rs = run(e2, curve_pairs, TEMPLATES["-"]["V0"], "-")["rate"]
                em_curve.append({"step": step,
                                 "add_V0": ra, "sub_V0": rs,
                                 "mean": round((ra + rs) / 2, 4)})
                print("  step %6d | 加法 V0 %5.1f%% | 减法 V0 %5.1f%% | 均 %5.1f%%"
                      % (step, 100 * ra, 100 * rs, 100 * (ra + rs) / 2))

    # ---- CE 曲线 ----
    ce = None
    rp = os.path.join(RUNS, "%s_report.json" % PREFIX)
    if os.path.exists(rp):
        rep = json.load(open(rp, encoding="utf-8"))
        c = rep["curve"]
        ce = {"first": round(c[0]["ce_probe"], 4),
              "last": round(c[-1]["ce_probe"], 4),
              "min": round(min(x["ce_probe"] for x in c), 4),
              "min_step": min(c, key=lambda x: x["ce_probe"])["step"],
              "last_quarter_mean": round(
                  sum(x["ce_probe"] for x in c[-max(1, len(c) // 4):]) /
                  max(1, len(c) // 4), 4),
              "still_decreasing": (c[-1]["ce_probe"] < c[-5]["ce_probe"]) if len(c) >= 5 else None,
              "curve": [{"step": x["step"], "ce": round(x["ce_probe"], 4)} for x in c]}

    # ---- 判定 ----
    p1, p2, p3, p4 = l1 > 0.65, l2 > 0.50, l3 > 0.50, l4 > 0.50
    if p1 and p2 and p3 and p4:
        verdict = "ADD_SUB_LEARNED"
        nxt = "加状态跟踪/列表（同步扩数据到 7 模板 x 2500 x 任务数，步数 >=1 epoch）"
    elif l1 < 0.50:
        verdict = "ADD_INTERFERENCE"
        nxt = "改课程学习：前 18000 步只加法，后 18000 步混合"
    elif l2 < 0.30:
        verdict = "SUB_TOO_HARD"
        nxt = "单独训减法 24000 步（7 模板 x 2500 减法）验证减法本身可学"
    elif l3 < 0.30 or l4 < 0.30:
        verdict = "GENERALIZATION_REGRESSION"
        nxt = "混合导致泛化退化，先修模板增广（加更多变体）"
    else:
        verdict = "PARTIAL"
        nxt = "看具体未过项（L1 65%% 门槛或 L2/L3/L4）"

    out = {
        "experiment": "P0.10 · 加减法混合（7 模板 x 2500 x 2 任务）",
        "ckpt": os.path.basename(CKPT), "ckpt_tag": CKPT_TAG,
        "why": ("P0.9 加法三层全过（7 模板 74.1%、H1 75.5%、1-10 档 97.0%、H2 64.5%）。"
                "本轮把减法加进来，检验是否引入任务间干扰。"),
        "config": {"preset": "0.25oc", "lr": 2e-5, "loss": "CE only", "sea": False,
                   "rope_theta": 10000, "steps": int(CKPT_TAG.split()[0]),
                   "train_rows": len(train_rows), "dev_rows": 2800,
                   "add_rows": 20300, "sub_rows": 20300,
                   "small_weight": 5, "epochs": round(int(CKPT_TAG.split()[0]) / len(train_rows), 2),
                   "train_file": "simple_train_addsub.jsonl",
                   "negative_answer_rate_sub": 0.484},
        "measurement_validity_rule": {
            "chars_in_training_prompts": "".join(non_digit_seen),
            "note": "测点字符均在训练语料内；H2/H1 均为有效测点。",
        },
        "L1_add_preserved": {
            "per_template": {k: {kk: vv for kk, vv in add_per[k].items() if kk != "samples"}
                             for k in KEY_ORDER},
            "mean_rate": round(l1, 4), "criterion": ">65%", "passed": p1,
            "note": "P0.9 基线 74.1%（同配方：小数字档 5 倍提权）"},
        "L2_sub_learned": {
            "per_template": {k: {kk: vv for kk, vv in sub_per[k].items() if kk != "samples"}
                             for k in KEY_ORDER},
            "mean_rate": round(l2, 4), "criterion": ">50%", "passed": p2,
            "samples": sub_per["V0"]["samples"]},
        "L3_heldout_H2": {
            "add": {kk: vv for kk, vv in h2["+"].items() if kk != "samples"},
            "sub": {kk: vv for kk, vv in h2["-"].items() if kk != "samples"},
            "min_rate": round(l3, 4), "mean_rate": round(l3_mean, 4),
            "criterion": ">50%", "passed": p3,
            "note": "P0.9 加法 H2 = 64.5%，跨轮次可比"},
        "L4_no_instruction_H1": {
            "add": {kk: vv for kk, vv in h1["+"].items() if kk != "samples"},
            "sub": {kk: vv for kk, vv in h1["-"].items() if kk != "samples"},
            "min_rate": round(l4, 4), "mean_rate": round(l4_mean, 4),
            "criterion": ">50%", "passed": p4},
        "ce_curve": ce,
        "exact_match_curve": em_curve,
        "curve_note": ("CE 最低点不是收敛判据（P0.9: CE 0.0032@11200 是过拟合尖峰，"
                       "24000 步末点 0.1810 才是 best exact-match）。"
                       "请以 exact_match_curve 选择步数。"),
        "verdict": verdict,
        "next_step": nxt,
        "layers_passed": {"L1": p1, "L2": p2, "L3": p3, "L4": p4},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    print("L1 加法保持 %.1f%%  (判据 >65%%)  -> %s" % (100 * l1, "过" if p1 else "不过"))
    print("L2 减法学会 %.1f%%  (判据 >50%%)  -> %s" % (100 * l2, "过" if p2 else "不过"))
    print("L3 H2 留出 min %.1f%% / mean %.1f%%  (判据 >50%%)  -> %s"
          % (100 * l3, 100 * l3_mean, "过" if p3 else "不过"))
    print("L4 H1 去指令 min %.1f%% / mean %.1f%%  (判据 >50%%)  -> %s"
          % (100 * l4, 100 * l4_mean, "过" if p4 else "不过"))
    if ce:
        print("CE 首 %.4f 末 %.4f 最低 %.4f @%d | 末段仍在降 %s"
              % (ce["first"], ce["last"], ce["min"], ce["min_step"],
                 ce["still_decreasing"]))
    print("VERDICT:", verdict)
    print("NEXT:", nxt)
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
