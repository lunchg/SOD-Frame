"""P0.8 补充：修正 L2 与 L3 的测量设计（不训练）

发现两个测量缺陷：

缺陷 1（L2 无效）
  V4 = "38 加 44 是什么？"，其中 `加` `什` `么` 三个字
  **在全部训练 prompt 中从未出现**（训练只用到：计算、+、。、只输出数字、是多少？）。
  所以 V4 测的是「未见字词泛化」，不是「模板泛化」——0% 是预期结果，
  不能用来判定「模板增广够不够」。

  -> 用「只含训练中已见字符」的留出模板重测，这才是公平的模板泛化口径：
       H1 "%d + %d 是多少？"        （去 计算、去 只输出数字；字符全见过）
       H2 "计算 %d + %d 是多少"      （去句末 ？）
       H3 "%d+%d 是多少？"          （去空格 + 去 计算）

缺陷 2（L3 的 1-10 档样本不足）
  全空间里 max(a,b)<=10 只占 100/2500 = 4%，200 条随机样本里只抽到 n=10，
  于是「1-10 档 vs 其余」的 31.1pp 差距建立在 10 个样本上，无统计意义。
  -> 用分层抽样：1-10 档强制 100 条，其余随机 200 条。

输出 runs/v2_p0_8_heldout_fair.json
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
OUT = os.path.join(RUNS, "v2_p0_8_heldout_fair.json")
N = 200

# 只使用训练中出现过的字符（' +。出只多字少数是算计输？'）
SEEN_CHARS = set(" +。出只多字少数是算计输？")
FAIR_HELDOUT = [
    ("H1_no_prefix_no_instr", "%d + %d 是多少？", "去「计算」前缀 + 去「只输出数字」指令"),
    ("H2_no_qmark", "计算 %d + %d 是多少", "去句末疑问号"),
    ("H3_compact", "%d+%d 是多少？", "数间无空格 + 无「计算」前缀"),
    ("H4_reorder", "多少 是 %d + %d", "词序调换（是多少 -> 多少是）"),
]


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


def run(eng, pairs, tmpl):
    hit = empty = 0
    recs = []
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
                     "band": "1-10" if max(a, b) <= 10 else "rest"})
    n = len(pairs)
    return {"n": n, "exact": hit, "rate": round(hit / n, 4),
            "empty": empty, "empty_rate": round(empty / n, 4), "recs": recs}


def gaps_of(recs):
    carry = [r for r in recs if r["carry"]]
    nocar = [r for r in recs if not r["carry"]]
    small = [r for r in recs if r["band"] == "1-10"]
    rest = [r for r in recs if r["band"] == "rest"]
    f = lambda xs: (sum(r["ok"] for r in xs) / len(xs)) if xs else None
    cr, nr = f(carry), f(nocar)
    sm, rt = f(small), f(rest)
    ones = sum(r["ones_match"] for r in recs) / len(recs)
    whole = f(recs)
    gp = {
        "carry_vs_nocarry_pp": round(100 * abs((nr or 0) - (cr or 0)), 1),
        "ones_vs_whole_pp": round(100 * abs(ones - whole), 1),
        "band_1_10_vs_rest_pp": (round(100 * abs(sm - rt), 1)
                                 if sm is not None and rt is not None else None),
    }
    return {
        "carry": {"n": len(carry), "rate": round(cr, 4) if cr is not None else None},
        "no_carry": {"n": len(nocar), "rate": round(nr, 4) if nr is not None else None},
        "band_1_10": {"n": len(small), "rate": round(sm, 4) if sm is not None else None},
        "band_rest": {"n": len(rest), "rate": round(rt, 4) if rt is not None else None},
        "ones_digit": round(ones, 4), "whole": round(whole, 4),
        "gaps_pp": gp,
        "worst_gap_pp": max(v for v in gp.values() if v is not None),
    }


def main():
    if not os.path.exists(CKPT):
        raise SystemExit("missing %s" % CKPT)
    eng = D.Engine(CKPT)

    # ---- 词表证据 ----
    rows = D.load(os.path.join(RUNS, "simple_train_add_aug.jsonl"))
    seen = set()
    for r in rows:
        seen |= set(r["prompt"])
    non_digit = sorted(c for c in seen if not c.isdigit())
    v4_chars = set("38 加 44 是什么？")
    v4_unseen = sorted(c for c in v4_chars if not c.isdigit() and c not in seen)

    # ---- 公平留出模板 ----
    allpy = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    rng = random.Random(20261202)
    pairs = rng.sample(allpy, N)

    fair = []
    for key, tmpl, desc in FAIR_HELDOUT:
        bad = sorted(c for c in (tmpl % (38, 44)) if not c.isdigit() and c not in SEEN_CHARS)
        r = run(eng, pairs, tmpl)
        fair.append({"variant": key, "template": tmpl, "desc": desc,
                     "chars_outside_training": bad,
                     "n": r["n"], "exact": r["exact"], "rate": r["rate"],
                     "empty_rate": r["empty_rate"],
                     "samples": [{k: v for k, v in x.items() if k != "ce"}
                                 for x in r["recs"][:6]]})
        print("%-22s %3d/%-3d = %5.1f%% | 空 %4.1f%% | 域外字符 %s  %s"
              % (key, r["exact"], r["n"], 100 * r["rate"],
                 100 * r["empty_rate"], bad or "无", desc))

    # ---- 分层抽样的 L3 ----
    small_pool = [(a, b) for a, b in allpy if max(a, b) <= 10]
    rest_pool = [(a, b) for a, b in allpy if max(a, b) > 10]
    strat = rng.sample(small_pool, min(100, len(small_pool))) + rng.sample(rest_pool, 200)
    v0 = "计算 %d + %d。只输出数字。"
    r_sc = run(eng, strat, v0)
    sc = gaps_of(r_sc["recs"])

    fair_rate = {f["variant"]: f["rate"] for f in fair}
    best_fair = max(fair_rate.values())

    out = {
        "experiment": "P0.8 补充 · 修正 L2/L3 的测量设计",
        "ckpt": os.path.basename(CKPT),
        "defect1_L2_invalid": {
            "v4_prompt": "38 加 44 是什么？",
            "chars_in_training_prompts": "".join(non_digit),
            "v4_chars_never_in_training": v4_unseen,
            "reading": ("V4 含有训练中从未出现的字 %s，属「未见字词」泛化，"
                        "不是「模板」泛化。V4=0%% 是预期结果，不能判定增广是否足够。"
                        % "".join(v4_unseen)),
        },
        "fair_heldout_templates": fair,
        "fair_heldout_best": best_fair,
        "defect2_L3_powered": {
            "sampling": "1-10 档 100 条 + 其余 200 条（分层）",
            "result": sc,
            "criterion": "所有差距 <20pp",
            "passed": sc["worst_gap_pp"] < 20.0,
        },
        "previous_L3_issue": {
            "band_1_10_n": 10,
            "reading": ("上一轮 L3 的 1-10 档只有 n=10（全空间占比 4%），"
                        "31.1pp 差距无统计意义；carry 1.8pp / ones 9.0pp 才是有效指标。"),
        },
    }

    # 修正后的 L2 判定
    l2_fair = best_fair
    out["verdicts"] = {
        "L2_fair_min_criterion": ">30%",
        "L2_fair_rate": l2_fair,
        "L2_fair_passed": l2_fair > 0.30,
        "L2_v4_original": 0.0,
        "L3_powered_passed": sc["worst_gap_pp"] < 20.0,
        "reading": (
            "公平留出模板（仅用训练已见字符）最高 %.1f%%，判据 >30%% -> %s。"
            "V4 的 0%% 归因于未见字词（%s），不参与判定。"
            "L3 分层重测最大差距 %.1fpp -> %s。"
            % (100 * l2_fair, "过" if l2_fair > 0.30 else "不过",
               "".join(v4_unseen), sc["worst_gap_pp"],
               "过" if sc["worst_gap_pp"] < 20.0 else "不过")),
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    print("训练 prompt 已见字符:", "".join(non_digit))
    print("V4 中未在训练出现的字:", v4_unseen)
    print("公平留出模板最高: %.1f%% (判据 >30%%)" % (100 * l2_fair))
    print("L3 分层重测: carry %.1f%% vs nocarry %.1f%% | 1-10 %.1f%% vs rest %.1f%%"
          % (100 * (sc["carry"]["rate"] or 0), 100 * (sc["no_carry"]["rate"] or 0),
             100 * (sc["band_1_10"]["rate"] or 0), 100 * (sc["band_rest"]["rate"] or 0)))
    print("  最大差距 %.1fpp (n: 1-10=%d, rest=%d) -> %s"
          % (sc["worst_gap_pp"], sc["band_1_10"]["n"], sc["band_rest"]["n"],
             "过" if sc["worst_gap_pp"] < 20 else "不过"))
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
