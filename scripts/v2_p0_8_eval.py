"""P0.8 评估：模板增广的三层判据（不训练）

数据前提：
  train = 4 种模板 (V0-V3) x 2300 组合
  dev   = 4 种模板 x 200 组合（800 行）
  V4    = 留出模板，全 2500 组合仅测试

三层判据（用户 2026-12-01 定）：
  L1 训练模板保持   V0-V3 平均 exact-match        > 50%
  L2 未见模板泛化   V4 exact-match                > 30%
  L3 算术捷径不出现 carry 差 / ones 差 / 1-10 差   全部 < 20pp

分支：
  三层全过                      -> 加减法（扩减法 2500 x 4 模板，留 1 种测试）
  L1 <50%                       -> 增广导致训练不充分：扩到 20000 步，或减到 3 种模板
  L2 <10%                       -> 增广不够：加更多样化模板，或加 CoT
  L3 >20pp                      -> 增广引入新捷径：先修捷径

输出 runs/v2_p0_8_template_aug.json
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
CKPT = os.path.join(RUNS, "v2_p0_8_tmpl_aug_last.pt")
OUT = os.path.join(RUNS, "v2_p0_8_template_aug.json")
CKPT_TAG = "12000 steps"

TRAIN_TMPL = {
    "V0": "计算 %d + %d。只输出数字。",
    "V1": "计算 %d+%d。只输出数字。",
    "V2": "计算 %d + %d。",
    "V3": "计算 %d + %d 是多少？只输出数字。",
}
HELDOUT_TMPL = ("V4", "%d 加 %d 是什么？")

N_DEV_PAIRS = 200       # dev 全部组合
N_V4 = 300              # 留出模板抽样
N_SHORTCUT = 200        # 捷径诊断（用 V0 的 dev 记录）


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


def eval_template(eng, pairs, tmpl, want_ce=False):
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
        rec = {"a": a, "b": b, "prompt": prompt, "gold": gold, "pred": pred,
               "ok": ok, "carry": (a % 10 + b % 10) >= 10,
               "ones_match": pv is not None and pv % 10 == (a + b) % 10,
               "band": ("1-10" if max(a, b) <= 10 else
                        "11-20" if max(a, b) <= 20 else
                        "21-30" if max(a, b) <= 30 else
                        "31-40" if max(a, b) <= 40 else "41-50")}
        recs.append(rec)
        if want_ce:
            ces.append(tc(eng, prompt, gold))
    n = len(pairs)
    return {"n": n, "exact": hit, "rate": round(hit / n, 4),
            "empty": empty, "empty_rate": round(empty / n, 4),
            "ce_mean": round(sum(ces) / len(ces), 4) if ces else None,
            "recs": recs}


def shortcut_of(recs):
    n = len(recs)
    carry = [r for r in recs if r["carry"]]
    nocar = [r for r in recs if not r["carry"]]
    cr = sum(r["ok"] for r in carry) / len(carry) if carry else 0.0
    nr = sum(r["ok"] for r in nocar) / len(nocar) if nocar else 0.0
    ones = sum(r["ones_match"] for r in recs) / n
    whole = sum(r["ok"] for r in recs) / n
    sub10 = [r for r in recs if r["band"] == "1-10"]
    rest = [r for r in recs if r["band"] != "1-10"]
    r10 = (sum(r["ok"] for r in sub10) / len(sub10)) if sub10 else None
    rr = (sum(r["ok"] for r in rest) / len(rest)) if rest else None
    gaps = {
        "carry_vs_nocarry_pp": round(100 * abs(nr - cr), 1),
        "ones_vs_whole_pp": round(100 * abs(ones - whole), 1),
        "band_1_10_vs_rest_pp": (round(100 * abs(r10 - rr), 1)
                                 if r10 is not None and rr is not None else None),
    }
    worst = max(v for v in gaps.values() if v is not None)
    return {
        "carry": {"n": len(carry), "hit": sum(r["ok"] for r in carry),
                  "rate": round(cr, 4)},
        "no_carry": {"n": len(nocar), "hit": sum(r["ok"] for r in nocar),
                     "rate": round(nr, 4)},
        "ones_digit_match": {"rate": round(ones, 4)},
        "whole_answer": {"rate": round(whole, 4)},
        "band_1_10": {"n": len(sub10), "rate": round(r10, 4) if r10 is not None else None},
        "gaps_pp": gaps,
        "worst_gap_pp": worst,
        "flag": worst > 20.0,
    }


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
    dv = D.load(os.path.join(RUNS, "simple_dev_add_aug.jsonl"))

    # dev 组合（去重）
    # 注意：模板有 V3「计算 40 + 11 是多少？只输出数字。」，不能用 split 取整，
    # 必须用正则抓「第一个整数 + 第二个整数」。
    import re as _re
    _pat = _re.compile(r"(\d+)\s*\+\s*(\d+)")
    pairs, seen = [], set()
    for r in dv:
        m = _pat.search(r["prompt"])
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if (a, b) not in seen:
            seen.add((a, b))
            pairs.append((a, b))
    pairs = pairs[:N_DEV_PAIRS]

    rng = random.Random(20261202)
    allpy = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    v4_pairs = rng.sample(allpy, N_V4)
    sc_pairs = rng.sample(allpy, N_SHORTCUT)

    # ---- L1：训练模板保持 ----
    per_tmpl = {}
    for k, tmpl in TRAIN_TMPL.items():
        r = eval_template(eng, pairs, tmpl)
        per_tmpl[k] = {kk: vv for kk, vv in r.items() if kk != "recs"}
    l1 = sum(per_tmpl[k]["rate"] for k in TRAIN_TMPL) / len(TRAIN_TMPL)

    # ---- L2：未见模板 V4 ----
    k4, t4 = HELDOUT_TMPL
    r4 = eval_template(eng, v4_pairs, t4, want_ce=True)
    l2 = r4["rate"]

    # ---- L3：捷径诊断 ----
    sc = shortcut_of(eval_template(eng, sc_pairs, TRAIN_TMPL["V0"])["recs"])
    l3 = sc["worst_gap_pp"]

    # ---- 判定 ----
    pass1, pass2, pass3 = l1 > 0.50, l2 > 0.30, not sc["flag"]
    if pass1 and pass2 and pass3:
        verdict = "AUGMENTATION_SUCCESS"
        nxt = ("加减法：扩减法 2500 x 4 训练模板，留 1 种做未见测试")
    elif not pass1:
        verdict = "UNDERTRAINED_BY_AUGMENTATION"
        nxt = "扩到 20000 步，或减到 3 种模板"
    elif l2 < 0.10:
        verdict = "AUGMENTATION_INSUFFICIENT"
        nxt = "需要更多样化模板（加符号变化、数字变化），或加 CoT"
    elif not pass3:
        verdict = "AUGMENTATION_INTRODUCED_SHORTCUT"
        nxt = "先修捷径（换任务表述或加 CoT）"
    else:
        verdict = "PARTIAL"
        nxt = ("L2 在 10-30% 区间：增广有效但不足，建议加模板多样性再测")

    ce = None
    rp = os.path.join(RUNS, "v2_p0_8_tmpl_aug_report.json")
    if os.path.exists(rp):
        rep = json.load(open(rp, encoding="utf-8"))
        curve = rep["curve"]
        ce = {"first": curve[0]["ce_probe"], "last": curve[-1]["ce_probe"],
              "min": min(c["ce_probe"] for c in curve),
              "min_step": min(curve, key=lambda c: c["ce_probe"])["step"],
              "n_points": len(curve),
              "curve": [{"step": c["step"], "ce": round(c["ce_probe"], 4)}
                        for c in curve]}

    out = {
        "experiment": "P0.8 · 模板增广（4 训练模板 + 1 留出）",
        "ckpt": os.path.basename(CKPT), "ckpt_tag": CKPT_TAG,
        "why": ("P0.7 判定 SURFACE_FORM_OVERFIT：59.0% 加法能力真实，"
                "但仅去掉 `+` 两侧空格就跌到 4.0%（空输出 0%）。"
                "本实验用模板增广让映射脱离字面形式。"),
        "config": {"preset": "0.25oc", "lr": 2e-5, "loss": "CE only",
                   "sea": False, "rope_theta": 10000, "steps": 12000,
                   "train_rows": 9200, "train_templates": 4,
                   "dev_rows": 800, "epochs": 1.3,
                   "train_file": "simple_train_add_aug.jsonl"},
        "layer1_train_templates": {
            "per_template": per_tmpl,
            "mean_rate": round(l1, 4),
            "criterion": ">50%", "passed": pass1},
        "layer2_heldout_template": {
            "template": t4, "probe": t4 % (38, 44),
            "n": r4["n"], "exact": r4["exact"], "rate": r4["rate"],
            "empty_rate": r4["empty_rate"], "ce_mean": r4["ce_mean"],
            "criterion": ">30%", "passed": pass2,
            "samples": [{k: v for k, v in x.items() if k != "ce"}
                        for x in r4["recs"][:12]]},
        "layer3_shortcut": {**sc, "criterion": "所有差距 <20pp", "passed": pass3},
        "ce_curve": ce,
        "verdict": verdict,
        "next_step": nxt,
        "layers_passed": {"L1": pass1, "L2": pass2, "L3": pass3},
        "conflict_note": (
            "用户指定 V2=`38 + 44 =`、V3=`请计算 ...`、V4=`38 加 44 等于几？`，"
            "但词表 108 token 缺 `=` `请` `于` `几` `等`，且约束为不换 BPE。"
            "已用词表内字符等价替换（见 v2_p0_8_data_check.json）。"),
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("L1 训练模板保持:")
    for k in TRAIN_TMPL:
        d = per_tmpl[k]
        print("   %s %3d/%-3d = %5.1f%% | 空 %4.1f%%  %s"
              % (k, d["exact"], d["n"], 100 * d["rate"],
                 100 * d["empty_rate"], TRAIN_TMPL[k] % (38, 44)))
    print("   平均 %.1f%%  (判据 >50%%)  -> %s"
          % (100 * l1, "过" if pass1 else "不过"))
    print("L2 未见模板 %s:" % (t4 % (38, 44)))
    print("   %3d/%-3d = %5.1f%% | 空 %4.1f%% | CE %.4f  (判据 >30%%)  -> %s"
          % (r4["exact"], r4["n"], 100 * l2, 100 * r4["empty_rate"],
             r4["ce_mean"] or 0, "过" if pass2 else "不过"))
    print("L3 捷径: carry 差 %.1fpp | ones 差 %.1fpp | 1-10 差 %s | 最大 %.1fpp -> %s"
          % (sc["gaps_pp"]["carry_vs_nocarry_pp"], sc["gaps_pp"]["ones_vs_whole_pp"],
             sc["gaps_pp"]["band_1_10_vs_rest_pp"], l3,
             "过" if pass3 else "不过"))
    if ce:
        print("CE: 首 %.4f 末 %.4f 最低 %.4f (step %d)"
              % (ce["first"], ce["last"], ce["min"], ce["min_step"]))
    print("VERDICT:", verdict)
    print("NEXT:", nxt)
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
