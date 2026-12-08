"""P0.8 数据生成：模板增广（4 种参与训练 + 1 种留出测试）

背景：P0.7 判定 SURFACE_FORM_OVERFIT——近 60% 加法能力真实，但锁死在精确字符串上
（去掉 `+` 两侧空格就从 59.0% 跌到 4.0%，空输出率 0%）。

★ 与用户指令的两处冲突（以仓库现状为准）★

冲突 1：词表缺字符。
  用户指定的 V2 `38 + 44 =`、V3 `请计算 ...`、V4 `38 加 44 等于几？`
  分别需要 `=` `请` `于` `几` `等`，而 sod_v1_vocab.json 只有 108 个 token，全都没有。
  约束明确「不换 BPE、不动词表」，所以不能加 token。
  -> 用词表内已有字符做等价替换，保留「表面多样性 + 一种口语化留出」的原意：
       V2 由 `38 + 44 =`            -> `计算 %d + %d。`            （去掉输出指令段）
       V3 由 `请计算 38 + 44。只输出数字。` -> `计算 %d + %d 是多少？只输出数字。`（换问法）
       V4 由 `38 加 44 等于几？`      -> `%d 加 %d 是什么？`          （中文运算符 + 问句，留出）

冲突 2：训练条数。
  用户写「12500 条 = 5 种 × 2500」，但 V4 要留出，且 dev 需 200 条不参与训练。
  -> 训练 = 4 种 × 2300 = 9200 条；dev = 4 种 × 200 = 800 条；V4 全 2500 条仅测试。

输出：
    runs/simple_train_add_aug.jsonl      (9200, 4 种模板 × 2300)
    runs/simple_dev_add_aug.jsonl        (800,  4 种模板 × 200)
    runs/simple_test_add_v4.jsonl        (2500, V4 留出模板，仅测试)
    runs/v2_p0_8_data_check.json         (检查产物)
"""
from __future__ import annotations

import json
import os
import random
import time
from math import gcd

RUNS = r"D:\SeaCoT\runs"
VOCAB = os.path.join(RUNS, "sod_v1_vocab.json")

TRAIN_OUT = os.path.join(RUNS, "simple_train_add_aug.jsonl")
DEV_OUT = os.path.join(RUNS, "simple_dev_add_aug.jsonl")
TEST_OUT = os.path.join(RUNS, "simple_test_add_v4.jsonl")
CHECK_OUT = os.path.join(RUNS, "v2_p0_8_data_check.json")

N_DEV = 200
LO, HI = 1, 50
SEED = 20261202

# (key, 模板, 说明, 是否参与训练)
TEMPLATES = [
    ("V0", "计算 %d + %d。只输出数字。", "原格式（P0.6/P0.7 基线）", True),
    ("V1", "计算 %d+%d。只输出数字。", "去掉 + 两侧空格", True),
    ("V2", "计算 %d + %d。", "去掉「只输出数字」指令段", True),
    ("V3", "计算 %d + %d 是多少？只输出数字。", "换问法（疑问句）", True),
    ("V4", "%d 加 %d 是什么？", "中文运算符 + 问句 —— 留出，不参与训练", False),
]
HELDOUT = "V4"


def main():
    t0 = time.time()
    vocab = set(json.load(open(VOCAB, encoding="utf-8"))["tokens"])

    # ---- 断言：所有模板字符都在词表内 ----
    report = []
    for key, tmpl, desc, in_train in TEMPLATES:
        probe = tmpl % (38, 44)
        missing = sorted(set(c for c in probe if c not in vocab))
        report.append({"key": key, "template": tmpl, "desc": desc,
                       "in_train": in_train, "probe": probe,
                       "missing_chars": missing})
        if missing:
            raise SystemExit("模板 %s 含词表外字符 %s，无法训练" % (key, missing))
    print("词表字符校验: 全部通过（%d 个 token，5 个模板无缺字）" % len(vocab))

    # ---- 划分 dev / train 组合（沿用 P0.7 的 200/2300 划分逻辑）----
    all_pairs = [(a, b) for a in range(LO, HI + 1) for b in range(LO, HI + 1)]
    rng = random.Random(SEED)
    remaining = set(all_pairs)
    dev = []
    for v in range(LO, HI + 1):
        for pos in ("a", "b"):
            cands = [(a, b) for (a, b) in remaining
                     if (a == v if pos == "a" else b == v)]
            if not cands:
                continue
            pick = rng.choice(cands)
            dev.append(pick)
            remaining.discard(pick)
            if len(dev) >= N_DEV:
                break
        if len(dev) >= N_DEV:
            break
    pool = sorted(remaining)
    while len(dev) < N_DEV:
        pick = pool.pop(rng.randrange(len(pool)))
        dev.append(pick)
        remaining.discard(pick)

    dev_set = set(dev)
    train = [p for p in all_pairs if p not in dev_set]
    assert len(train) == 2300 and len(dev) == 200

    def write(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 训练集：4 种模板 × 2300，逐模板打散后再交错 ----
    train_rows = []
    for key, tmpl, desc, in_train in TEMPLATES:
        if not in_train:
            continue
        order = list(train)
        rng.shuffle(order)
        n = len(order)
        stride = n // 7 if n % 7 else 7
        while gcd(stride, n) != 1:
            stride += 1
        order = [order[(i * stride) % n] for i in range(n)]
        for i, (a, b) in enumerate(order):
            train_rows.append({"prompt": tmpl % (a, b), "answer": str(a + b),
                               "template": "add", "tmpl_id": key,
                               "steps": 1, "split": "train",
                               "id": "train-aug-%s-%05d" % (key, i)})
    # 最终再整体打散，避免模板成块出现（训练循环按文件顺序循环）
    rng.shuffle(train_rows)
    write(TRAIN_OUT, train_rows)

    # ---- dev：4 种训练模板 × 200 ----
    dev_rows = []
    for key, tmpl, desc, in_train in TEMPLATES:
        if not in_train:
            continue
        for i, (a, b) in enumerate(dev):
            dev_rows.append({"prompt": tmpl % (a, b), "answer": str(a + b),
                             "template": "add", "tmpl_id": key,
                             "steps": 1, "split": "dev",
                             "id": "dev-aug-%s-%05d" % (key, i)})
    rng.shuffle(dev_rows)
    write(DEV_OUT, dev_rows)

    # ---- 留出模板 V4：全部 2500 条，仅测试 ----
    v4_tmpl = next(t for k, t, d, tr in TEMPLATES if k == HELDOUT)
    test_rows = [{"prompt": v4_tmpl % (a, b), "answer": str(a + b),
                  "template": "add", "tmpl_id": HELDOUT, "steps": 1,
                  "split": "test", "id": "test-v4-%05d" % i}
                 for i, (a, b) in enumerate(all_pairs)]
    write(TEST_OUT, test_rows)

    elapsed = time.time() - t0

    # ---- 打散校验 ----
    def first_int(prompt):
        digits = []
        for ch in prompt:
            if ch.isdigit():
                digits.append(ch)
            elif digits:
                break
        return int("".join(digits)) if digits else None

    a_vals = [v for v in (first_int(r["prompt"]) for r in train_rows) if v is not None]
    desc_cnt = sum(1 for i in range(1, len(a_vals)) if a_vals[i] < a_vals[i - 1])
    head_asc = all(a_vals[i] >= a_vals[i - 1] for i in range(1, 20))

    # 模板交错度：前 200 条里各模板出现次数
    from collections import Counter
    head_tmpl = Counter(r["tmpl_id"] for r in train_rows[:200])

    v4_overlap = 0  # V4 不参与训练，故与训练集无同模板样本
    check = {
        "experiment": "P0.8 前置检查 · 模板增广数据",
        "check1_shuffle": {
            "train_rows": len(train_rows),
            "first_20_a_values": a_vals[:20],
            "a_decreasing": desc_cnt,
            "a_decreasing_pct": round(100 * desc_cnt / max(1, len(a_vals) - 1), 1),
            "first_20_strictly_ascending": head_asc,
            "verdict": ("已打散" if desc_cnt > 0.2 * (len(a_vals) - 1)
                        else "警告：疑似升序"),
            "head_200_template_mix": dict(head_tmpl),
        },
        "check2_volume": {
            "templates_total": len(TEMPLATES),
            "combinations": len(all_pairs),
            "theoretical_5x2500": len(TEMPLATES) * len(all_pairs),
            "actual_train_rows": len(train_rows),
            "actual_dev_rows": len(dev_rows),
            "actual_test_rows": len(test_rows),
            "generation_seconds": round(elapsed, 2),
            "epochs_at_12000_steps": round(12000 / len(train_rows), 2),
            "note": ("用户口径 12500 = 5x2500；因 V4 留出且 dev 200 不参与训练，"
                     "实际训练 9200 = 4x2300。"),
        },
        "check3_heldout": {
            "heldout_template": HELDOUT,
            "heldout_prompt": v4_tmpl % (38, 44),
            "in_train": False,
            "train_contains_v4_prompts": v4_overlap,
            "test_rows": len(test_rows),
            "note": "V4 全 2500 组合仅用于测试，训练与 dev 均为 V0-V3。",
        },
        "templates": report,
        "vocab_conflict": {
            "user_specified": {
                "V2": "38 + 44 =", "V3": "请计算 38 + 44。只输出数字。",
                "V4": "38 加 44 等于几？"},
            "missing_chars": ["=", "请", "于", "几", "等"],
            "resolution": ("词表 108 token 无上述字符，且约束为不换 BPE/不动词表，"
                           "故用词表内字符等价替换，保留原意（表面多样性 + 一种口语化留出）。"),
        },
    }
    json.dump(check, open(CHECK_OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("train %d | dev %d | test(V4) %d"
          % (len(train_rows), len(dev_rows), len(test_rows)))
    print("前 20 条 a 值:", a_vals[:20])
    print("a 递减 %d/%d (%.1f%%) -> %s"
          % (desc_cnt, len(a_vals) - 1,
             100 * desc_cnt / max(1, len(a_vals) - 1), check["check1_shuffle"]["verdict"]))
    print("前 200 条模板分布:", dict(head_tmpl))
    print("生成耗时 %.2f 秒 | 12000 步 = %.2f epoch"
          % (elapsed, 12000 / len(train_rows)))
    print("留出模板 V4 =", v4_tmpl % (38, 44))
    print("-> simple_train_add_aug.jsonl / simple_dev_add_aug.jsonl / "
          "simple_test_add_v4.jsonl / v2_p0_8_data_check.json")


if __name__ == "__main__":
    main()
