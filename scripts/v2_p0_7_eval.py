"""P0.7 检查：补满 2500 全组合后的三口径评估（不训练）

补满后「训练集外未见组合」口径消失，改用三个口径：

  T1 不同模板泛化（200 条）   训练 `计算 38 + 44。只输出数字。` / 测试 `38+44=`
     判据 >30%
  T2 域外 51-60（100 条）      操作数超出 1-50
     判据 >5%；不计入失败判据（没训练过属正常）
  T3 捷径诊断（200 条 dev + 400 条全空间采样）
     不进位 vs 进位差距、个位命中 vs 整答差距、1-10 档准确率
     判据：任一差距 >20pp -> 捷径学习仍在

分支（用户 2026-12-01 定）：
  T1>30% 且 T2>5% 且 捷径差距<20pp -> 真学会，加减法
  T1>30% 但 捷径差距>20pp           -> 走捷径，先修捷径，不加减法
  T1<30%                            -> 不是数据问题，转捷径诊断或解码头方向

输出：runs/v2_p0_7_add_full.json / runs/v2_p0_7_shortcut.json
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
TRAIN_F = "simple_train_add_full.jsonl"
DEV_F = "simple_dev_add_full.jsonl"
P_TRAIN = "计算 %d + %d。只输出数字。"      # 训练模板
P_ALT = "%d+%d="                            # 不同模板

CKPT = os.path.join(RUNS, "v2_p0_7_add_full_last.pt")
OUT_MAIN = os.path.join(RUNS, "v2_p0_7_add_full.json")
OUT_SC = os.path.join(RUNS, "v2_p0_7_shortcut.json")
CKPT_TAG = "12000 steps"

for _i, _a in enumerate(sys.argv):
    if _a == "--ckpt" and _i + 1 < len(sys.argv):
        v = sys.argv[_i + 1]
        CKPT = v if os.path.isabs(v) else os.path.join(RUNS, v)
    elif _a == "--tag" and _i + 1 < len(sys.argv):
        CKPT_TAG = sys.argv[_i + 1]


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


def run_pairs(eng, pairs, tmpl, label, want_ce=True):
    hit = 0
    recs = []
    for a, b in pairs:
        prompt = tmpl % (a, b)
        gold = str(a + b)
        pred = gen(eng, prompt)
        ok = pred == gold
        hit += ok
        try:
            pv = int(pred)
        except ValueError:
            pv = None
        recs.append({
            "a": a, "b": b, "prompt": prompt, "gold": gold, "pred": pred, "ok": ok,
            "ce": round(tc(eng, prompt, gold), 4) if want_ce else None,
            "carry": (a % 10 + b % 10) >= 10,
            "ones_match": pv is not None and pv % 10 == (a + b) % 10,
            "diff": (pv - (a + b)) if pv is not None else None,
            "band": ("1-10" if max(a, b) <= 10 else
                     "11-20" if max(a, b) <= 20 else
                     "21-30" if max(a, b) <= 30 else
                     "31-40" if max(a, b) <= 40 else "41-50"),
        })
    n = len(pairs)
    ces = [r["ce"] for r in recs if r["ce"] is not None]
    return {
        "label": label, "template": tmpl, "n": n, "exact": hit,
        "rate": round(hit / n, 4),
        "ce_mean": round(sum(ces) / len(ces), 4) if ces else None,
        "empty": sum(1 for r in recs if r["pred"] == ""),
        "recs": recs,
    }


def shortcut_stats(recs, tag):
    n = len(recs)
    carry = [r for r in recs if r["carry"]]
    nocar = [r for r in recs if not r["carry"]]
    cr = sum(r["ok"] for r in carry) / len(carry) if carry else None
    nr = sum(r["ok"] for r in nocar) / len(nocar) if nocar else None
    ones = sum(r["ones_match"] for r in recs) / n
    whole = sum(r["ok"] for r in recs) / n
    bands = {}
    for k in ("1-10", "11-20", "21-30", "31-40", "41-50"):
        sub = [r for r in recs if r["band"] == k]
        if sub:
            bands[k] = {"n": len(sub), "hit": sum(r["ok"] for r in sub),
                        "rate": round(sum(r["ok"] for r in sub) / len(sub), 4)}
    gaps = {
        "carry_vs_nocarry_pp": round(100 * abs((nr or 0) - (cr or 0)), 1),
        "ones_vs_whole_pp": round(100 * (ones - whole), 1),
        "band_1_10_vs_rest_pp": None,
    }
    rest = [r for r in recs if r["band"] != "1-10"]
    if bands.get("1-10") and rest:
        rr = sum(r["ok"] for r in rest) / len(rest)
        gaps["band_1_10_vs_rest_pp"] = round(
            100 * abs(bands["1-10"]["rate"] - rr), 1)

    active = [g for g in (gaps["carry_vs_nocarry_pp"],
                          gaps["ones_vs_whole_pp"],
                          gaps["band_1_10_vs_rest_pp"]) if g is not None]
    worst = max(active) if active else 0.0
    return {
        "tag": tag, "n": n,
        "carry": {"n": len(carry), "hit": sum(r["ok"] for r in carry),
                  "rate": round(cr, 4) if cr is not None else None},
        "no_carry": {"n": len(nocar), "hit": sum(r["ok"] for r in nocar),
                     "rate": round(nr, 4) if nr is not None else None},
        "ones_digit_match": {"hit": sum(r["ones_match"] for r in recs),
                             "n": n, "rate": round(ones, 4)},
        "whole_answer": {"hit": sum(r["ok"] for r in recs), "n": n,
                         "rate": round(whole, 4)},
        "operand_bands": bands,
        "gaps_pp": gaps,
        "shortcut_worst_gap_pp": worst,
        "shortcut_flag": worst > 20.0,
        "criteria": "任一差距 >20pp -> 捷径学习仍在",
    }


def main():
    if not os.path.exists(CKPT):
        raise SystemExit("missing %s" % CKPT)
    eng = D.Engine(CKPT)
    tr = D.load(os.path.join(RUNS, TRAIN_F))
    dv = D.load(os.path.join(RUNS, DEV_F))
    rng = random.Random(20261201)

    # ---- 训练模板：train 抽样 300 + dev 全量 200 ----
    tr_pairs = []
    for r in tr:
        body = r["prompt"].split("计算")[1].split("。")[0]
        a, b = [int(x.strip()) for x in body.split("+")]
        tr_pairs.append((a, b))
    tr_sample = rng.sample(tr_pairs, min(300, len(tr_pairs)))

    dv_pairs = []
    for r in dv:
        body = r["prompt"].split("计算")[1].split("。")[0]
        a, b = [int(x.strip()) for x in body.split("+")]
        dv_pairs.append((a, b))

    T0_train = run_pairs(eng, tr_sample, P_TRAIN, "T0_train_template_on_train_sample")
    T0_dev = run_pairs(eng, dv_pairs, P_TRAIN, "T0_dev_template_on_dev")

    # ---- T1 不同模板：同 200 条 dev，换格式 ----
    T1 = run_pairs(eng, dv_pairs, P_ALT, "T1_alt_template_200")

    # ---- T2 域外 51-60 ----
    extra = []
    seen = set()
    while len(extra) < 100:
        a, b = rng.randint(51, 60), rng.randint(51, 60)
        if (a, b) not in seen:
            seen.add((a, b))
            extra.append((a, b))
    T2 = run_pairs(eng, extra, P_TRAIN, "T2_out_of_range_51_60")

    # ---- T3 捷径诊断：dev 200 + 全空间 400 采样 ----
    allp = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    full_sample = rng.sample(allp, 400)
    T3_dev = run_pairs(eng, dv_pairs, P_TRAIN, "T3_dev", want_ce=True)
    T3_full = run_pairs(eng, full_sample, P_TRAIN, "T3_full_sample", want_ce=True)

    sc_dev = shortcut_stats(T3_dev["recs"], "dev_200")
    sc_full = shortcut_stats(T3_full["recs"], "full_sample_400")

    t1 = T1["rate"]
    t2 = T2["rate"]
    worst = max(sc_dev["shortcut_worst_gap_pp"], sc_full["shortcut_worst_gap_pp"])
    flag = worst > 20.0

    if t1 > 0.30 and t2 > 0.05 and not flag:
        verdict = "SINGLE_STEP_ADD_TRULY_LEARNED"
        branch = ("T1 %.1f%% >30%% 且 T2 %.1f%% >5%% 且 捷径最大差距 %.1fpp <20pp "
                  "-> 单步加法真学会" % (100 * t1, 100 * t2, worst))
        nxt = "加减法 12000 步（同步扩减法到 2500 全组合）"
    elif t1 > 0.30:
        verdict = "GENERALIZES_BUT_SHORTCUT"
        branch = ("T1 %.1f%% >30%% 但捷径差距 %.1fpp >20pp -> 能迁到不同模板，但走捷径"
                  % (100 * t1, worst))
        nxt = "不加减法，先修捷径（换任务表述或加 CoT）"
    else:
        verdict = "TEMPLATE_TRANSFER_FAILED"
        branch = "T1 %.1f%% <30%% -> 补满 2500 仍泛化差，不是数据问题" % (100 * t1)
        nxt = "转「捷径诊断」或「计算解码头」方向"

    if flag and verdict == "SINGLE_STEP_ADD_TRULY_LEARNED":
        verdict = "GENERALIZES_BUT_SHORTCUT"

    def strip(recs):
        return [{k: v for k, v in r.items() if k != "ce"} for r in recs]

    main_out = {
        "experiment": "P0.7 · 加法 2500 全组合（补满后改口径）",
        "ckpt": os.path.basename(CKPT), "ckpt_tag": CKPT_TAG,
        "why": ("P0.6/P0.6 检查用了 529/2500 覆盖，训练集外 55.7% 无法区分"
                "「能力上限」与「数据不够」。补满 2500 后该口径消失，"
                "改用不同模板 / 域外 / 捷径诊断三个口径。"),
        "config": {"preset": "0.25oc", "lr": 2e-5, "loss": "CE only",
                   "sea": False, "rope_theta": 10000,
                   "train_file": TRAIN_F, "dev_file": DEV_F,
                   "train_n": len(tr_pairs), "dev_n": len(dv_pairs),
                   "epochs_at_12000": round(12000 / len(tr_pairs), 1)},
        "T0_train_template": {k: v for k, v in T0_train.items() if k != "recs"},
        "T0_dev": {k: v for k, v in T0_dev.items() if k != "recs"},
        "T1_alt_template": {k: v for k, v in T1.items() if k != "recs"},
        "T2_out_of_range": {k: v for k, v in T2.items() if k != "recs"},
        "T1_samples": strip(T1["recs"])[:12],
        "T2_samples": strip(T2["recs"])[:8],
        "verdict": verdict,
        "branch": branch,
        "next_step": nxt,
        "criteria": {"T1": ">30%", "T2": ">5%", "shortcut": "任一差距 <20pp"},
    }
    json.dump(main_out, open(OUT_MAIN, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    sc_out = {
        "experiment": "P0.7 捷径诊断",
        "ckpt": os.path.basename(CKPT), "ckpt_tag": CKPT_TAG,
        "dev_200": sc_dev,
        "full_sample_400": sc_full,
        "worst_gap_pp": worst,
        "shortcut_flag": flag,
        "reading": (
            "carry 差距 %.1fpp / ones 差距 %.1fpp / 1-10 档差距 %s。"
            "最大 %.1fpp，%s 20pp 阈值。"
            % (sc_full["gaps_pp"]["carry_vs_nocarry_pp"],
               sc_full["gaps_pp"]["ones_vs_whole_pp"],
               sc_full["gaps_pp"]["band_1_10_vs_rest_pp"], worst,
               "超过" if flag else "未超过")),
    }
    json.dump(sc_out, open(OUT_SC, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("T0 train模板/train抽样 %d/%d = %.1f%%"
          % (T0_train["exact"], T0_train["n"], 100 * T0_train["rate"]))
    print("T0 train模板/dev全量   %d/%d = %.1f%%  (CE %.4f)"
          % (T0_dev["exact"], T0_dev["n"], 100 * T0_dev["rate"],
             T0_dev["ce_mean"] or 0))
    print("T1 不同模板 38+44=     %d/%d = %.1f%%  (CE %.4f)"
          % (T1["exact"], T1["n"], 100 * T1["rate"], T1["ce_mean"] or 0))
    print("T2 域外 51-60          %d/%d = %.1f%%."
          % (T2["exact"], T2["n"], 100 * T2["rate"]))
    print("--- 捷径诊断 ---")
    for s in (sc_dev, sc_full):
        print("%-14s carry %.1f%% vs nocarry %.1f%% (差 %.1fpp) | ones %.1f%% vs whole %.1f%% (差 %.1fpp)"
              % (s["tag"],
                 100 * (s["carry"]["rate"] or 0), 100 * (s["no_carry"]["rate"] or 0),
                 s["gaps_pp"]["carry_vs_nocarry_pp"],
                 100 * s["ones_digit_match"]["rate"], 100 * s["whole_answer"]["rate"],
                 s["gaps_pp"]["ones_vs_whole_pp"]))
        print("               1-10 档 %s | 最大差距 %.1fpp"
              % (("%.1f%%" % (100 * s["operand_bands"]["1-10"]["rate"]))
                 if "1-10" in s["operand_bands"] else "n/a",
                 s["shortcut_worst_gap_pp"]))
    print("VERDICT:", verdict)
    print("BRANCH:", branch)
    print("NEXT:", nxt)
    print("->", os.path.basename(OUT_MAIN), "/", os.path.basename(OUT_SC))


if __name__ == "__main__":
    main()
