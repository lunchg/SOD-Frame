"""检查 1 续：训练集外泛化的错误结构拆解（不训练）

目的：G1 = 55.7% 但 CE 双峰（对 0.028 / 错 3.44）。需判断这 55.7% 是
「学会了加法」还是「查表 + 启发式」。拆四个维度：

  D1 进位 vs 不进位      —— 真加法必须两种都会
  D2 操作数大小档位      —— 训练集在 1-50 内是均匀的，若精度随量级掉，是外推失败
  D3 和的位数（2 位/3 位）—— 100 是三位，3..100 覆盖
  D4 个位命中率          —— 若个位远高于整答，说明只学会了一半

同时给出答错样本的 |pred - gold| 分布：近失（±1..2）比例高 = 部分学会；
偏差大 = 纯猜。

输出 runs/v2_p0_6_heldout_breakdown.json
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter, defaultdict

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

MAX_NEW = 16
N_SAMPLE = 400
PROMPT = "计算 %d + %d。只输出数字。"
CKPT = os.path.join(RUNS, "v2_p0_6_add_long_last.pt")
OUT = os.path.join(RUNS, "v2_p0_6_heldout_breakdown.json")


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
        ids = list(eng.encode(prompt) + [eng.eos]) + list(eng.encode(answer))
        lg = eng.model(torch.tensor([ids], device="cuda"))
        logp = torch.log_softmax(lg[0], dim=-1)
        base = len(eng.encode(prompt)) + 1
        ans = eng.encode(answer)
        tot = sum(float(-logp[base - 1 + i, t]) for i, t in enumerate(ans))
        return tot / max(1, len(ans))


def main():
    eng = D.Engine(CKPT)
    tr = D.load(os.path.join(RUNS, "simple_train_add.jsonl"))
    seen = set()
    for r in tr:
        body = r["prompt"].split("计算")[1].split("。")[0]
        a, b = [int(x.strip()) for x in body.split("+")]
        seen.add((a, b))

    unseen = [(a, b) for a in range(1, 51) for b in range(1, 51) if (a, b) not in seen]
    rng = random.Random(20261201)
    sample = rng.sample(unseen, min(N_SAMPLE, len(unseen)))

    recs = []
    for a, b in sample:
        prompt = PROMPT % (a, b)
        gold = str(a + b)
        pred = gen(eng, prompt)
        ces = tc(eng, prompt, gold)
        ok = pred == gold
        try:
            pv = int(pred)
        except ValueError:
            pv = None
        recs.append({
            "a": a, "b": b, "gold": gold, "pred": pred, "ok": ok, "ce": ces,
            "carry": (a % 10 + b % 10) >= 10,
            "sum": a + b,
            "ones_match": (pv is not None and pv % 10 == (a + b) % 10),
            "diff": (pv - (a + b)) if pv is not None else None,
            "max_operand_band": ("1-10" if max(a, b) <= 10 else
                                 "11-20" if max(a, b) <= 20 else
                                 "21-30" if max(a, b) <= 30 else
                                 "31-40" if max(a, b) <= 40 else "41-50"),
        })

    def rate_of(pred_fn):
        sub = [r for r in recs if pred_fn(r)]
        if not sub:
            return None
        return {"n": len(sub), "hit": sum(r["ok"] for r in sub),
                "rate": round(sum(r["ok"] for r in sub) / len(sub), 4),
                "ce": round(sum(r["ce"] for r in sub) / len(sub), 4)}

    d1 = {"carry": rate_of(lambda r: r["carry"]),
          "no_carry": rate_of(lambda r: not r["carry"])}
    d2 = {k: rate_of(lambda r, k=k: r["max_operand_band"] == k)
          for k in ("1-10", "11-20", "21-30", "31-40", "41-50")}
    d3 = {"sum<100": rate_of(lambda r: r["sum"] < 100),
          "sum==100": rate_of(lambda r: r["sum"] == 100)}
    ones = sum(r["ones_match"] for r in recs)
    wrong = [r for r in recs if not r["ok"]]
    diffc = Counter()
    for r in wrong:
        d = r["diff"]
        if d is None:
            diffc["unparsed"] += 1
        elif abs(d) == 1:
            diffc["+-1"] += 1
        elif abs(d) <= 2:
            diffc["+-2"] += 1
        elif abs(d) <= 10:
            diffc["3..10"] += 1
        elif abs(d) <= 20:
            diffc["11..20"] += 1
        else:
            diffc[">20"] += 1

    total = len(recs)
    overall = {"n": total, "hit": sum(r["ok"] for r in recs),
               "rate": round(sum(r["ok"] for r in recs) / total, 4)}

    out = {
        "experiment": "P0.6 检查 1 续 · 训练集外泛化错误结构（不训练）",
        "ckpt": os.path.basename(CKPT),
        "overall": overall,
        "D1_carry": d1,
        "D2_operand_band": d2,
        "D3_sum_digits": d3,
        "D4_ones_digit_match": {"hit": ones, "n": total,
                                "rate": round(ones / total, 4)},
        "wrong_diff_dist": dict(diffc.most_common()),
        "wrong_n": len(wrong),
        "near_miss_rate_of_wrong": round(
            (diffc["+-1"] + diffc["+-2"]) / max(1, len(wrong)), 4),
        "sample_errors": [{"a": r["a"], "b": r["b"], "gold": r["gold"],
                           "pred": r["pred"], "diff": r["diff"],
                           "ce": round(r["ce"], 3)} for r in wrong[:15]],
    }

    # 判读
    cr = (d1["carry"] or {}).get("rate")
    nc = (d1["no_carry"] or {}).get("rate")
    if cr is not None and nc is not None:
        out["reading_carry"] = (
            "进位 %.1f%% vs 不进位 %.1f%%，差 %.1fpp。真加法两者都该会；"
            "若进位显著更低，说明模型只掌握了一半。"
            % (100 * cr, 100 * nc, 100 * (nc - cr)))
    bands = [(k, v["rate"]) for k, v in d2.items() if v]
    if bands:
        out["reading_band"] = (
            "按操作数量级：%s。训练集 1-50 内均匀，若大数位明显更差，"
            "说明外推靠的是「小数目」模板。"
            % "，".join("%s=%.1f%%" % (k, 100 * v) for k, v in bands))
    out["reading_ones"] = (
        "个位命中 %.1f%% vs 整答 %.1f%%：差值 %.1fpp 说明「只算对个位、"
        "十位靠猜」的程度。"
        % (100 * ones / total, 100 * overall["rate"],
           100 * (ones / total - overall["rate"])))

    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("overall %d/%d = %.1f%%" % (overall["hit"], total, 100 * overall["rate"]))
    print("D1 carry   ", d1["carry"])
    print("D1 no_carry", d1["no_carry"])
    for k, v in d2.items():
        if v:
            print("D2 %-6s %3d/%-3d = %5.1f%% | CE %.4f"
                  % (k, v["hit"], v["n"], 100 * v["rate"], v["ce"]))
    for k, v in d3.items():
        if v:
            print("D3 %-9s %3d/%-3d = %5.1f%%" % (k, v["hit"], v["n"], 100 * v["rate"]))
    print("D4 ones %d/%d = %.1f%%" % (ones, total, 100 * ones / total))
    print("wrong", len(wrong), "diff", dict(diffc.most_common()))
    print("near_miss_of_wrong %.1f%%" % (100 * out["near_miss_rate_of_wrong"]))
    print(out["reading_carry"])
    print(out["reading_band"])
    print(out["reading_ones"])
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
