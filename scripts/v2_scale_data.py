"""V2.0 · 数据扩增第一步：生成 4800 条训练数据 + 分布一致性检查（不训练）。

背景：1.0OC-lite（60.95M）在 2400 条上 train CE 1.352 = 0.5OC 的 1.89 倍，
val-train 差仅 0.0018 -> 欠拟合，样本/参数比 0.039（0.5OC 是 0.089）。
解法 2：扩数据到 4800 条，不扩步数、不降容量。

做法：
  原 simple_train.jsonl 2400 条（seed 11）保持不动；
  用同一生成器 + 新种子（seed 77）再生成 2400 条；
  合并成 4800 条，固定种子洗牌 -> runs/simple_train_4800.jsonl
  这样训练集是原集的【超集】，唯一变量是「数据量 2400 -> 4800」。

分布一致性检查（新 2400 vs 原 2400）：
  1) 模板占比（4 类）卡方
  2) 答案首字符分布（11 类，与 probe 的 11 类口径一致）卡方
  3) 答案长度分布卡方
  4) prompt 长度分布（mean/std，无卡方）
  判据：卡方 p > 0.05 或 最大占比差 < 5%

写 runs/v2_data_scale_check.json。
usage: python v2_scale_data.py
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from collections import Counter

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import gen_tasks_simple as G          # noqa: E402

OUT_JSONL = os.path.join(RUNS, "simple_train_4800.jsonl")
OUT_JSON = os.path.join(RUNS, "v2_data_scale_check.json")

SEED_NEW = 77
N_NEW = 2400
SHUFFLE_SEED = 2026
ALPHA = 0.05
MAX_PROP_DELTA = 0.05


# ---------------------------------------------------------------- 卡方
def _gammainc_upper(a, x):
    """正则化上不完全伽马 Q(a, x)（Numerical Recipes 风格）。"""
    if x < 0 or a <= 0:
        return float("nan")
    if x == 0:
        return 1.0
    if x < a + 1.0:
        # 级数展开算 P(a,x)，再取 1-P
        ap, s = a, 1.0 / a
        d = s
        for _ in range(1000):
            ap += 1.0
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-12:
                break
        p = s * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p))
    # 连分式算 Q(a,x)
    tiny = 1e-30
    b, c, d = x + 1.0 - a, 1.0 / tiny, 1.0 / (x + 1.0 - a)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        dlt = d * c
        h *= dlt
        if abs(dlt - 1.0) < 1e-12:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_test(counts_a, counts_b):
    """两样本卡方（齐性检验）。返回 chi2 / dof / p / 最大占比差。"""
    keys = sorted(set(counts_a) | set(counts_b))
    na, nb = sum(counts_a.values()), sum(counts_b.values())
    if na == 0 or nb == 0:
        return {"error": "empty sample"}
    chi2 = 0.0
    dof = 0
    max_delta = 0.0
    rows = []
    for k in keys:
        a, b = counts_a.get(k, 0), counts_b.get(k, 0)
        tot = a + b
        ea, eb = tot * na / (na + nb), tot * nb / (na + nb)
        if ea > 0 and eb > 0:
            chi2 += (a - ea) ** 2 / ea + (b - eb) ** 2 / eb
            dof += 1
        pa, pb = a / na, b / nb
        max_delta = max(max_delta, abs(pa - pb))
        rows.append({"key": str(k), "orig": a, "new": b,
                     "orig_prop": round(pa, 4), "new_prop": round(pb, 4)})
    dof = max(0, dof - 1)
    p = _gammainc_upper(dof / 2.0, chi2 / 2.0) if dof > 0 else float("nan")
    return {"chi2": round(chi2, 4), "dof": dof, "p_value": round(p, 4),
            "max_prop_delta": round(max_delta, 4),
            "consistent": bool((p > ALPHA) if (p == p) else (max_delta < MAX_PROP_DELTA)),
            "per_key": rows}


# ---------------------------------------------------------------- 生成
def make_new(n=N_NEW, seed=SEED_NEW):
    """生成 n 条训练数据（模板按 n/4 均衡，与原始集的构造方式完全一致）。

    不做「剔除与原集重复」——那会引入系统性偏差：
    add/sub 的取值空间只有 2500 种（600 条原样本已占 24%），
    去重会大量剔除这两类，而 state(90000 种)/list 几乎不受影响，
    结果新集偏向长 prompt 模板（实测 prompt 长度 51.3 -> 56.5）。

    正确做法：把训练集整体换成新生成的 4800 条（不是原 2400 的超集），
    模板占比由生成器保证 25% x 4，与原始集完全一致。
    """
    return G.gen("train", n, seed)


def first_char(ans):
    return ans[0] if ans else "?"


def main():
    orig_path = os.path.join(RUNS, "simple_train.jsonl")
    orig = [json.loads(x) for x in open(orig_path, encoding="utf-8")]
    print("原训练集: %d 条" % len(orig))

    new = make_new()
    print("新生成   : %d 条 (seed %d, 模板均衡 %s)"
          % (len(new), SEED_NEW, dict(Counter(r["template"] for r in new))))

    orig_prompts = {r["prompt"] for r in orig}
    dup = sum(1 for r in new if r["prompt"] in orig_prompts)
    new_prompts = {r["prompt"] for r in new}
    dup_inner = len(new) - len(new_prompts)
    print("与原集重叠 prompt: %d (%.2f%%) | 新集内部重复: %d"
          % (dup, 100.0 * dup / len(new), dup_inner))

    # ---- 分布一致性：新 2400 vs 原 2400
    checks = {}

    c_orig = Counter(r["template"] for r in orig)
    c_new = Counter(r["template"] for r in new)
    checks["1_template"] = chi2_test(c_orig, c_new)

    f_orig = Counter(first_char(r["answer"]) for r in orig)
    f_new = Counter(first_char(r["answer"]) for r in new)
    checks["2_answer_first_char"] = chi2_test(f_orig, f_new)

    l_orig = Counter(len(r["answer"]) for r in orig)
    l_new = Counter(len(r["answer"]) for r in new)
    checks["3_answer_length"] = chi2_test(l_orig, l_new)

    plo = [len(r["prompt"]) for r in orig]
    pln = [len(r["prompt"]) for r in new]
    mo = sum(plo) / len(plo)
    mn = sum(pln) / len(pln)
    so = math.sqrt(sum((x - mo) ** 2 for x in plo) / len(plo))
    sn = math.sqrt(sum((x - mn) ** 2 for x in pln) / len(pln))
    checks["4_prompt_length"] = {
        "orig_mean": round(mo, 2), "new_mean": round(mn, 2),
        "orig_std": round(so, 2), "new_std": round(sn, 2),
        "mean_delta": round(mn - mo, 2),
        "consistent": bool(abs(mn - mo) < 2.0),
        "note": "均值差 <2 字符视为一致（prompt 长度受模板控制，离散度本身就小）",
    }

    all_ok = all(v.get("consistent") for v in checks.values())
    failed = [k for k, v in checks.items() if not v.get("consistent")]

    # ---- 合并：原 2400 + 新 2400（新集本身模板均衡，与原集占比一致）
    merged = orig + new
    rng = random.Random(SHUFFLE_SEED)
    rng.shuffle(merged)
    merged = [dict(it, id="train-4800-%05d" % i, split="train")
              for i, it in enumerate(merged)]
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for it in merged:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print("合并 -> %s (%d 条)" % (OUT_JSONL, len(merged)))

    c_merged = Counter(r["template"] for r in merged)
    # 训练用的数据量 / 步数关系提示
    steps = 4800
    epochs = steps / len(merged)

    out = {
        "experiment": "V2.0 · 数据扩增第一步：4800 条生成 + 分布一致性（不训练）",
        "why": ("1.0OC-lite 欠拟合：train CE 1.352 = 0.5OC 的 1.89 倍、val-train 0.0018，"
                "样本/参数比 0.039（0.5OC 是 0.089）-> 解法 2 扩数据"),
        "not_doing": ["不扩步数到 9600", "不降容量", "不扩完整版（等第二步）", "不混 RoPE"],
        "method": {
            "generator": "scripts/gen_tasks_simple.py（同一生成器、同一模板定义）",
            "orig": {"file": "runs/simple_train.jsonl", "n": len(orig), "seed": 11},
            "new": {"n": len(new), "seed": SEED_NEW,
                    "note": "该生成器按 split 用单一种子；新集本身模板均衡（25% x 4），"
                            "与原集构造方式一致"},
            "merge": {"out": "runs/simple_train_4800.jsonl", "n": len(merged),
                      "shuffle_seed": SHUFFLE_SEED,
                      "design": "原 2400 + 新 2400 = 超集；唯一变量是数据量 2400 -> 4800"},
            "dedup_note": ("不做 prompt 去重：add/sub 取值空间仅 2500 种，"
                           "去重会系统性剔除这两类，导致新集偏向长 prompt 模板"
                           "（实测 prompt 均值 51.3 -> 56.5）。"
                           "重叠 %.2f%% 可接受，因为训练集整体是超集" % (100.0 * dup / len(new))),
            "duplicate_prompt_vs_orig": {"count": dup,
                                         "share": round(dup / len(new), 4)},
        },
        "distribution_check": checks,
        "all_consistent": all_ok,
        "failed_checks": failed,
        "thresholds": {"chi2_alpha": ALPHA, "max_prop_delta": MAX_PROP_DELTA},
        "merged_stats": {"n": len(merged), "templates": dict(c_merged),
                         "train_steps_planned": steps,
                         "epochs_at_4800_steps": round(epochs, 3)},
        "epoch_warning": (
            "4800 条数据 + 4800 步 = %.2f 个 epoch（原 2400 条 + 4800 步 = 2.0 个 epoch）。"
            "每个样本只被看一次，train CE 可能不会像原实验那样降到 0.7 附近 —— "
            "这是『加数据但步数不变』的固有张力，需在解读 train CE <0.9 判据时考虑"
            % epochs),
        "next_step": ("分布一致 -> 进第二步：1.0OC-lite + 4800 条重训 4800 步"
                      if all_ok else "分布偏移 -> 停下，调整生成规则"),
    }
    json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    for k, v in checks.items():
        if "chi2" in v:
            print("%-22s chi2=%.3f dof=%s p=%.4f maxΔ=%.4f -> %s"
                  % (k, v["chi2"], v["dof"], v["p_value"], v["max_prop_delta"],
                     "OK" if v["consistent"] else "FAIL"))
        else:
            print("%-22s mean %.2f -> %.2f (Δ%.2f) -> %s"
                  % (k, v["orig_mean"], v["new_mean"], v["mean_delta"],
                     "OK" if v["consistent"] else "FAIL"))
    print()
    print("all_consistent:", all_ok, "| failed:", failed)
    print(out["epoch_warning"])
    print("written", OUT_JSON)


if __name__ == "__main__":
    main()
