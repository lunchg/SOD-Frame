"""P0.7 补充：渐变式模板测试（不训练）——把「格式脆性」与「模板泛化」分开

问题：T1 用 `38+44=` 测，结果 0% 且 84/200 是**空输出**。
空输出意味着生成完全崩掉（模型没认出这是要输出的场景），
这与「算错了」是两回事。单看 T1=0% 会误判成「算术泛化失败」。

本脚本测一串由轻到重的模板变体，观察准确率随格式偏移的衰减曲线：

  V0 训练原格式   "计算 38 + 44。只输出数字。"     <- 基线
  V1 去空格       "计算 38+44。只输出数字。"       <- 仅表面变化
  V2 去句号       "计算 38 + 44。只输出数字"       <- 极小变化
  V3 换问法       "计算 38 + 44 等于多少？只输出数字。"
  V4 换前缀       "请计算 38 + 44。只输出数字。"
  V5 短格式       "38+44="                        <- 用户 T1 的口径
  V6 纯算式       "38 + 44 ="                     <- 更接近算式

同时记录每档的**空输出率**——空输出率暴涨即为「格式崩掉」，
而非「算不对」。判据区分：
  - 空输出率 <20% 时，准确率才可信地反映「模板泛化」
  - 空输出率 >50% 时，该档只能记为「格式不被接受」，不能记作泛化失败

输出 runs/v2_p0_7_template_gradient.json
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
CKPT = os.path.join(RUNS, "v2_p0_7_add_full_last.pt")
OUT = os.path.join(RUNS, "v2_p0_7_template_gradient.json")
N = 200

VARIANTS = [
    ("V0_train_format", "计算 %d + %d。只输出数字。", "训练原格式（基线）"),
    ("V1_no_spaces", "计算 %d+%d。只输出数字。", "去掉 + 两侧空格"),
    ("V2_no_period", "计算 %d + %d。只输出数字", "去掉句末句号"),
    ("V3_question", "计算 %d + %d 等于多少？只输出数字。", "换问法"),
    ("V4_prefix", "请计算 %d + %d。只输出数字。", "加「请」前缀"),
    ("V5_short_eq", "%d+%d=", "用户 T1 口径（无任何指令）"),
    ("V6_expr_eq", "%d + %d =", "纯算式加空格"),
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


def main():
    if not os.path.exists(CKPT):
        raise SystemExit("missing %s" % CKPT)
    eng = D.Engine(CKPT)
    dv = D.load(os.path.join(RUNS, "simple_dev_add_full.jsonl"))

    pairs = []
    for r in dv:
        body = r["prompt"].split("计算")[1].split("。")[0]
        a, b = [int(x.strip()) for x in body.split("+")]
        pairs.append((a, b))
    rng = random.Random(20261201)
    pairs = rng.sample(pairs, min(N, len(pairs)))

    rows = []
    for key, tmpl, desc in VARIANTS:
        hit = empty = 0
        samples = []
        for a, b in pairs:
            pred = gen(eng, tmpl % (a, b))
            gold = str(a + b)
            ok = pred == gold
            hit += ok
            empty += (pred == "")
            if len(samples) < 6:
                samples.append({"prompt": tmpl % (a, b), "gold": gold,
                                "pred": pred, "ok": ok})
        n = len(pairs)
        rows.append({
            "variant": key, "template": tmpl, "desc": desc, "n": n,
            "exact": hit, "rate": round(hit / n, 4),
            "empty": empty, "empty_rate": round(empty / n, 4),
            "samples": samples,
        })
        print("%-16s %3d/%-3d = %5.1f%% | 空输出 %3d (%5.1f%%)  %s"
              % (key, hit, n, 100 * hit / n, empty, 100 * empty / n, desc))

    base = rows[0]["rate"]
    for r in rows:
        r["drop_vs_V0_pp"] = round(100 * (base - r["rate"]), 1)
        r["verdict"] = (
            "格式不被接受（空输出为主，不算泛化失败）" if r["empty_rate"] > 0.50
            else "可信的模板泛化测点" if r["empty_rate"] < 0.20
            else "混合：部分格式崩坏")

    # 只看「空输出 <20%」的档位，问真正的问题：模板变了还算不算得对
    clean = [r for r in rows if r["empty_rate"] < 0.20 and r["variant"] != "V0_train_format"]
    robust_rate = min((r["rate"] for r in clean), default=None)

    out = {
        "experiment": "P0.7 补充 · 渐变式模板测试",
        "ckpt": os.path.basename(CKPT),
        "why": ("T1 用 `38+44=` 测得 0% 但 84/200 为空输出，无法区分"
                "「格式崩掉」与「算术泛化失败」。本测试用由轻到重的模板变体分离两者。"),
        "n_per_variant": len(pairs),
        "variants": rows,
        "baseline_rate": base,
        "clean_variants_min_rate": robust_rate,
        "reading": None,
        "direction_note": (
            "用户 T1 指定「训练 38+44=，测试 计算 38+44。只输出数字。」，"
            "但为与 P0.6 可比，本次训练用的是 P0.6 的长格式，"
            "因此 V5 是「训练长→测试短」的反向迁移，不是用户原意的正向迁移。"),
    }

    v1 = next(r for r in rows if r["variant"] == "V1_no_spaces")
    v5 = next(r for r in rows if r["variant"] == "V5_short_eq")
    out["reading"] = (
        "极轻的格式变化（去空格）%.1f%%、去句号 %.1f%%；"
        "去掉全部指令（V5 短格式）%.1f%% 且空输出 %.1f%%。"
        "说明：%s"
        % (100 * v1["rate"],
           100 * next(r for r in rows if r["variant"] == "V2_no_period")["rate"],
           100 * v5["rate"], 100 * v5["empty_rate"],
           "模型对「指令段」有硬依赖——没有「。只输出数字。」就不进入生成状态，"
           "这是格式脆性，不是算术能力问题"
           if v5["empty_rate"] > 0.5 else
           "模板变化对准确率的影响以算术能力为主"))

    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("空输出<20% 的清洁档位最低准确率:", robust_rate)
    print(out["reading"])
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
