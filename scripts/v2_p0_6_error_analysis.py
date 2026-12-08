"""P0.6 错误分析：把 53.5% / 12.5% 背后的错误结构量化。

用法:
    python v2_p0_6_error_analysis.py [--mini]

回答三个问题：
  1) 错误是「随机」还是「接近答案」（|pred-gold| 分布、off-by-one 占比）
  2) 错误集中在个位还是十位（进位是否是失败点）
  3) train 53.5% vs dev 12.5% 的 gap 是否只是样本量导致（训练集是见过的 600 条）

输出 runs/v2_p0_6_error_analysis.json（--mini 时写 v2_p0_6b_error_analysis.json）
"""
from __future__ import annotations

import json
import sys
from collections import Counter

import torch

import os

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

MAX_NEW = 16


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
    return eng.decode(out)


def analyse(eng, rows, n):
    recs = []
    for r in rows[:n]:
        pred = gen(eng, r["prompt"]).strip()
        gold = r["answer"].strip()
        rec = {"prompt": r["prompt"], "gold": gold, "pred": pred,
               "ok": pred == gold, "parsed": None, "diff": None}
        try:
            p = int(pred)
            g = int(gold)
            rec["parsed"] = p
            rec["diff"] = p - g
        except (TypeError, ValueError):
            rec["parsed"] = None
        recs.append(rec)
    return recs


def summarise(recs, label):
    ok = [r for r in recs if r["ok"]]
    bad = [r for r in recs if not r["ok"]]
    n = len(recs)
    parsed = [r for r in bad if r["parsed"] is not None]
    unparsed = len(bad) - len(parsed)

    diff = Counter()
    for r in parsed:
        d = r["diff"]
        if d == 0:
            key = "0(same-value,format差异)"
        elif abs(d) == 1:
            key = "+-1"
        elif abs(d) <= 2:
            key = "+-2"
        elif abs(d) <= 10:
            key = "3..10"
        elif abs(d) <= 20:
            key = "11..20"
        else:
            key = ">20"
        diff[key] += 1

    # 个位 / 十位分解
    ones_ok = tens_ok = 0
    for r in parsed:
        p, g = r["parsed"], int(r["gold"])
        if p % 10 == g % 10:
            ones_ok += 1
        if abs(p // 10 - g // 10) < 1:
            tens_ok += 1

    # 进位相关：gold 个位 < 操作数个位之和（即发生过进位）
    carry_rows = []
    for r in recs:
        pr = r["prompt"]
        try:
            body = pr.split("计算")[1].split("。")[0]
            a, b = [int(x.strip()) for x in body.split("+")]
        except (IndexError, ValueError):
            continue
        carry_rows.append((r, (a % 10 + b % 10) >= 10))
    carry_hit = sum(1 for r, c in carry_rows if c and r["ok"])
    carry_n = sum(1 for _, c in carry_rows if c)
    nocar_hit = sum(1 for r, c in carry_rows if not c and r["ok"])
    nocar_n = sum(1 for _, c in carry_rows if not c)

    return {
        "label": label,
        "n": n,
        "exact": len(ok),
        "rate": round(len(ok) / n, 4),
        "unparsed": unparsed,
        "diff_abs": dict(diff.most_common()),
        "off_by_one": sum(1 for r in parsed if abs(r["diff"]) == 1),
        "ones_digit_match": ones_ok,
        "tens_digit_match": tens_ok,
        "carry": {
            "needs_carry": "%d/%d = %.1f%%" % (carry_hit, carry_n, 100 * carry_hit / carry_n) if carry_n else "n/a",
            "no_carry": "%d/%d = %.1f%%" % (nocar_hit, nocar_n, 100 * nocar_hit / nocar_n) if nocar_n else "n/a",
        },
        "error_examples": [{"prompt": r["prompt"], "gold": r["gold"], "pred": r["pred"]}
                           for r in bad[:12]],
    }


def main():
    mini = "--mini" in sys.argv
    ckpt_override = out_override = None
    for i, a in enumerate(sys.argv):
        if a == "--ckpt" and i + 1 < len(sys.argv):
            ckpt_override = sys.argv[i + 1]
        if a == "--out" and i + 1 < len(sys.argv):
            out_override = sys.argv[i + 1]

    if mini:
        ckpt = os.path.join(RUNS, "v2_p0_6_minimal_add_last.pt")
        out = os.path.join(RUNS, "v2_p0_6b_error_analysis.json")
        train_file = "simple_train_mini_add.jsonl"
    else:
        ckpt = os.path.join(RUNS, "v2_p0_6_add_only_last.pt")
        out = os.path.join(RUNS, "v2_p0_6_error_analysis.json")
        train_file = "simple_train_add.jsonl"

    if ckpt_override:
        ckpt = (ckpt_override if os.path.isabs(ckpt_override)
                else os.path.join(RUNS, ckpt_override))
    if out_override:
        out = os.path.join(RUNS, out_override)

    if not os.path.exists(ckpt):
        raise SystemExit("missing %s" % ckpt)

    eng = D.Engine(ckpt)
    tr = D.load(os.path.join(RUNS, train_file))
    dv = D.load(os.path.join(RUNS, "simple_dev_add.jsonl"))

    tr_recs = analyse(eng, tr, 200)
    dv_recs = analyse(eng, dv, 200)
    body = {
        "ckpt": os.path.basename(ckpt),
        "train_file": train_file,
        "train": summarise(tr_recs, "train(%s)" % train_file),
        "dev": summarise(dv_recs, "dev(simple_dev_add.jsonl)"),
        "gap": {
            "train_rate": round(sum(r["ok"] for r in tr_recs) / len(tr_recs), 4),
            "dev_rate": round(sum(r["ok"] for r in dv_recs) / len(dv_recs), 4),
        },
    }
    body["reading"] = (
        "train-dev gap = %.1f 个百分点。train 样本在 600 条内被训练过 8 epoch，"
        "dev 是 75 条未见样本，因此 gap 是「记忆」与「泛化」的差。"
        % (100 * (body["gap"]["train_rate"] - body["gap"]["dev_rate"]))
    )
    json.dump(body, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for split in ("train", "dev"):
        s = body[split]
        print("%-42s exact %d/%d = %.1f%% | unparsed %d | off_by_one %d"
              % (s["label"], s["exact"], s["n"], 100 * s["rate"],
                 s["unparsed"], s["off_by_one"]))
        print("   |diff|:", s["diff_abs"], "| ones_match", s["ones_digit_match"],
              "tens_match", s["tens_digit_match"])
        print("   carry:", s["carry"])
    print(body["reading"])
    print("->", out)


if __name__ == "__main__":
    main()
