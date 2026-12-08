"""只计算 exact-match 曲线并补进已有产物（不重跑四层评估）

用法:
    python v2_p0_10_curve.py --prefix v2_p0_10b_add_sub_80k \
        --artifact v2_p0_10b_add_sub_80k.json --n 100 --points 10

背景：CE 最低点不是收敛判据，exact-match 曲线才是（见 CONFIG_BASELINE §0 三条基础规则②）。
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
PREFIX = "v2_p0_10b_add_sub_80k"
ARTIFACT = "v2_p0_10b_add_sub_80k.json"
N = 100
POINTS = 10

ADD_V0 = "计算 %d + %d。只输出数字。"
SUB_V0 = "计算 %d - %d。只输出数字。"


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


def rate(eng, pairs, tmpl, op):
    hit = 0
    for a, b in pairs:
        gold = str(a + b) if op == "+" else str(a - b)
        if gen(eng, tmpl % (a, b)) == gold:
            hit += 1
    return round(hit / len(pairs), 4)


def main():
    global PREFIX, ARTIFACT, N, POINTS
    for i, a in enumerate(sys.argv):
        if a == "--prefix" and i + 1 < len(sys.argv):
            PREFIX = sys.argv[i + 1]
        if a == "--artifact" and i + 1 < len(sys.argv):
            ARTIFACT = sys.argv[i + 1]
        if a == "--n" and i + 1 < len(sys.argv):
            N = int(sys.argv[i + 1])
        if a == "--points" and i + 1 < len(sys.argv):
            POINTS = int(sys.argv[i + 1])

    files = sorted(f for f in os.listdir(RUNS)
                   if f.startswith(PREFIX + "_ckpt_") and f.endswith(".pt"))
    pts = []
    for f in files:
        try:
            pts.append((int(f.rsplit("_", 1)[1].split(".")[0]), f))
        except (IndexError, ValueError):
            continue
    pts.sort()
    if not pts:
        raise SystemExit("no ckpt for prefix %s" % PREFIX)

    stride = max(1, len(pts) // max(1, POINTS - 1))
    picked = pts[::stride]
    if pts[-1] not in picked:
        picked.append(pts[-1])

    all_pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    rng = random.Random(20261204)
    pairs = rng.sample(all_pairs, N)

    curve = []
    print("== exact-match 曲线 %s（%d 个 ckpt / 共 %d）==" % (PREFIX, len(picked), len(pts)))
    for step, f in picked:
        eng = D.Engine(os.path.join(RUNS, f))
        ra = rate(eng, pairs, ADD_V0, "+")
        rs = rate(eng, pairs, SUB_V0, "-")
        curve.append({"step": step, "add_V0": ra, "sub_V0": rs,
                      "mean": round((ra + rs) / 2, 4),
                      "continuation": True})
        print("  step %6d | 加法 %5.1f%% | 减法 %5.1f%% | 均 %5.1f%%"
              % (step, 100 * ra, 100 * rs, 100 * (ra + rs) / 2))

    p = os.path.join(RUNS, ARTIFACT)
    d = json.load(open(p, encoding="utf-8"))
    d["exact_match_curve_continuation"] = curve
    d["exact_match_curve_note"] = (
        "step 为续训内部步数（总步数 = 42000 + step）。"
        "与 v2_p0_10_add_sub.json 的 exact_match_curve 合看。")
    json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("已补入", ARTIFACT)


if __name__ == "__main__":
    main()
