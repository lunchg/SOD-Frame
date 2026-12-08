"""检查 1：训练集外泛化（纯推理，不训练）

训练集实际覆盖 1-50 x 1-50 中的 529 个唯一 (a,b) 组合（2500 空间的 21%）。
因此「训练集外」= 同分布内的 1971 个未见过组合。这比「换一个更大的数域」更严格：
它直接测「同一操作数范围内，模型是学会了加法，还是背下了 529 个答案」。

三组测试：
  G1 in-range_unseen : 1..50 内训练集未出现的 (a,b)   <- 主判据
  G2 in-range_seen   : 训练集出现过的组合（作为上限参照，去重）
  G3 extrapolate     : 操作数 51..60（超出训练域，单独标注，不计入主判据）

判据（用户 2026-12-01 定）：
  G1 >40%  -> 泛化真，可加减法
  G1 <30%  -> 记忆主导，先扩加法数据
  30-40%   -> 灰区

输出 runs/v2_p0_6_heldout_test.json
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
N_EVAL = 300
PROMPT = "计算 %d + %d。只输出数字。"
CKPT = os.path.join(RUNS, "v2_p0_6_add_long_last.pt")
OUT = os.path.join(RUNS, "v2_p0_6_heldout_test.json")

for _i, _a in enumerate(sys.argv):
    if _a == "--ckpt" and _i + 1 < len(sys.argv):
        v = sys.argv[_i + 1]
        CKPT = v if os.path.isabs(v) else os.path.join(RUNS, v)
    elif _a == "--out" and _i + 1 < len(sys.argv):
        OUT = os.path.join(RUNS, sys.argv[_i + 1])


def parse_pair(row):
    body = row["prompt"].split("计算")[1].split("。")[0]
    a, b = [int(x.strip()) for x in body.split("+")]
    return a, b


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


def ce_of(eng, prompt, answer):
    """teacher-forcing 下答案 token 的平均交叉熵（真·泛化 CE，不看生成）。"""
    with torch.no_grad():
        ids = list(eng.encode(prompt) + [eng.eos]) + list(eng.encode(answer))
        x = torch.tensor([ids], device="cuda")
        lg = eng.model(x)
        logp = torch.log_softmax(lg[0], dim=-1)
        n_prompt = len(eng.encode(prompt)) + 1
        ans_ids = eng.encode(answer)
        total = 0.0
        for i, tid in enumerate(ans_ids):
            pos = n_prompt - 1 + i
            total += float(-logp[pos, tid])
        return total / max(1, len(ans_ids))


def gen_uncertainty(eng, prompt):
    """最后一个 prompt token 上的预测熵 + top1 概率：区分「知道」与「在猜」。"""
    with torch.no_grad():
        ids = list(eng.encode(prompt) + [eng.eos])
        lg = eng.model(torch.tensor([ids], device="cuda"))
        logp = torch.log_softmax(lg[0, -1], dim=-1)
        p = logp.exp()
        ent = float(-(p * logp).sum())
        top1 = float(p.max())
        return ent, top1


def evaluate(eng, items, name, note):
    hit = 0
    ces, ents, top1s = [], [], []
    recs = []
    for a, b in items:
        prompt = PROMPT % (a, b)
        gold = str(a + b)
        pred = gen(eng, prompt)
        ok = pred == gold
        hit += ok
        ces.append(ce_of(eng, prompt, gold))
        ent, t1 = gen_uncertainty(eng, prompt)
        ents.append(ent)
        top1s.append(t1)
        recs.append({"a": a, "b": b, "gold": gold, "pred": pred, "ok": ok,
                     "entropy": round(ent, 3), "top1_p": round(t1, 3)})
    n = len(items)
    wrong = [r for r in recs if not r["ok"]]
    return {
        "name": name, "note": note, "n": n, "exact": hit,
        "rate": round(hit / n, 4),
        "ce_mean": round(sum(ces) / len(ces), 4),
        "ce_correct": round(sum(c for c, r in zip(ces, recs) if r["ok"]) /
                            max(1, sum(1 for r in recs if r["ok"])), 4),
        "ce_wrong": round(sum(c for c, r in zip(ces, recs) if not r["ok"]) /
                          max(1, sum(1 for r in recs if not r["ok"])), 4),
        "entropy_mean": round(sum(ents) / len(ents), 3),
        "top1_p_mean": round(sum(top1s) / len(top1s), 3),
        "errors": wrong[:15],
        "correct_examples": [r for r in recs if r["ok"]][:8],
    }


def main():
    if not os.path.exists(CKPT):
        raise SystemExit("missing %s" % CKPT)
    eng = D.Engine(CKPT)
    tr = D.load(os.path.join(RUNS, "simple_train_add.jsonl"))
    seen = set(parse_pair(r) for r in tr)

    all_in = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    unseen = [p for p in all_in if p not in seen]
    seen_list = [p for p in all_in if p in seen]

    rng = random.Random(20261201)
    sample_unseen = rng.sample(unseen, min(N_EVAL, len(unseen)))
    sample_seen = rng.sample(seen_list, min(N_EVAL, len(seen_list)))

    # 外推：操作数 51..60（训练域外）
    extra = []
    while len(extra) < 100:
        a, b = rng.randint(51, 60), rng.randint(51, 60)
        if (a, b) not in extra:
            extra.append((a, b))

    g1 = evaluate(eng, sample_unseen, "G1_in_range_unseen",
                  "1..50 内训练集未出现过的组合 —— 主判据")
    g2 = evaluate(eng, sample_seen, "G2_in_range_seen",
                  "训练集出现过的组合 —— 上限参照（含记忆成分）")
    g3 = evaluate(eng, extra, "G3_extrapolate_51_60",
                  "操作数 51..60，超出训练域 —— 单独标注，不计入主判据")

    rate = g1["rate"]
    if rate > 0.40:
        verdict = "GENERALIZATION_REAL"
        reading = ("训练集外 exact %.1f%% > 40%% -> 泛化是真的，不是背答案。" % (100 * rate))
        nxt = "可启动加减法（但数据量仍需同时扩到 1500+ 条）"
    elif rate < 0.30:
        verdict = "MEMORIZATION_DOMINANT"
        reading = ("训练集外 exact %.1f%% < 30%% -> 记忆主导。" % (100 * rate))
        nxt = "先扩加法数据，重训后再测训练集外"
    else:
        verdict = "GREY_ZONE"
        reading = ("训练集外 exact %.1f%% 落在 30-40%% 灰区。" % (100 * rate))
        nxt = "看错误模式与 CE 再定"

    out = {
        "experiment": "P0.6 检查 1 · 训练集外泛化（不训练）",
        "ckpt": os.path.basename(CKPT),
        "ckpt_step_note": "12000 步（4800 续训 7200）",
        "why": ("严格留出只有 54 条（CI 42-69%），且 train-dev gap 36.9pp，"
                "无法区分「学会加法」与「背下 529 个答案」。本检查用同分布内"
                "未出现过的组合做真正泛化测试。"),
        "train_coverage": {
            "unique_pairs_seen": len(seen),
            "space_size": 50 * 50,
            "coverage_pct": round(100 * len(seen) / 2500, 1),
            "unseen_pairs": len(unseen),
        },
        "G1_in_range_unseen": g1,
        "G2_in_range_seen": g2,
        "G3_extrapolate_51_60": g3,
        "verdict": verdict,
        "reading": reading,
        "next_step": nxt,
        "caveat": ("G3 是域外外推，不作为判据；即使 G1 高而 G3 低也属正常"
                   "（训练域 1-50，未提供 51+ 的任何样本）。"),
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("train unique pairs %d / 2500 (%.1f%%), unseen %d"
          % (len(seen), 100 * len(seen) / 2500, len(unseen)))
    for g in (g1, g2, g3):
        print("%-24s %3d/%-3d = %5.1f%% | CE %.4f (correct %.4f / wrong %.4f)"
              % (g["name"], g["exact"], g["n"], 100 * g["rate"],
                 g["ce_mean"], g["ce_correct"], g["ce_wrong"]))
        print("    entropy %.3f | top1_p %.3f" % (g["entropy_mean"], g["top1_p_mean"]))
    print("VERDICT:", verdict)
    print(reading)
    print("NEXT:", nxt)
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
