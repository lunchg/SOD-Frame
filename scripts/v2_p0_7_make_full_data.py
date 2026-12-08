"""P0.7 数据生成：加法 2500 全组合（1..50 x 1..50），2300 train / 200 dev。

格式冲突说明（重要）：
    用户指令写「格式 38+44=（和 P0.6 一致）」，但 P0.6 的实际格式是
    「计算 38 + 44。只输出数字。」（见 runs/simple_train_add.jsonl）。
    按「以仓库现状为准」原则：训练沿用 P0.6 的真实格式以保持可比性；
    「38+44=」改为 P0.7 的「不同模板」测试项。

dev 抽样策略：200 条，保证 1..50 每个值至少作为 a 和作为 b 各出现一次
（覆盖边界值 1 和 50），其余随机补齐，避免 dev 变成「只有边界值」的偏态集。

输出：
    runs/simple_train_add_full.jsonl  (2300)
    runs/simple_dev_add_full.jsonl    (200)
    runs/v2_p0_7_add_full_data.json   (数据说明)
"""
from __future__ import annotations

import json
import os
import random
from math import gcd as _gcd

RUNS = r"D:\SeaCoT\runs"
TRAIN_OUT = os.path.join(RUNS, "simple_train_add_full.jsonl")
DEV_OUT = os.path.join(RUNS, "simple_dev_add_full.jsonl")
META_OUT = os.path.join(RUNS, "v2_p0_7_add_full_data.json")

PROMPT = "计算 %d + %d。只输出数字。"     # 与 P0.6 完全一致
N_DEV = 200
LO, HI = 1, 50
SEED = 20261201


def main():
    all_pairs = [(a, b) for a in range(LO, HI + 1) for b in range(LO, HI + 1)]
    assert len(all_pairs) == 2500

    rng = random.Random(SEED)
    remaining = set(all_pairs)
    dev = []

    # 阶段 1：保证每个值 v 至少一次作为 a、一次作为 b（覆盖边界 1 与 50）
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

    # 阶段 2：随机补齐到 200
    pool = sorted(remaining)
    while len(dev) < N_DEV:
        pick = pool.pop(rng.randrange(len(pool)))
        dev.append(pick)
        remaining.discard(pick)

    dev_set = set(dev)
    train = [p for p in all_pairs if p not in dev_set]
    assert len(train) + len(dev) == 2500
    assert len(set(train)) == len(train) == 2300
    assert len(set(dev)) == len(dev) == 200

    # ---- 关键：训练循环是 data[step % len(data)]，按文件顺序循环且不 shuffle ----
    # 若按 (a,b) 升序写盘，模型会每轮先看全部 1+x、再看全部 2+x，
    # 造成周期性灾难性遗忘（实测 CE 在 1.3~4.3 间以 2300 步为周期振荡，
    # train exact 仅 10%、dev 1%）。这里做两层打散：
    #   1) 随机置换，保证每个 epoch 内部无序
    #   2) 用与 2300 互质的步长做「拉丁式」交错，保证任意连续窗口都覆盖全域
    rng.shuffle(train)

    def row(pair, split, idx):
        a, b = pair
        return {"prompt": PROMPT % (a, b), "answer": str(a + b),
                "template": "add", "steps": 1, "split": split,
                "id": "%s-full-%05d" % (split, idx)}

    n = len(train)
    stride = n // 7 if n % 7 else 7
    while _gcd(stride, n) != 1:
        stride += 1
    train = [train[(i * stride) % n] for i in range(n)]
    assert len(set(train)) == n

    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for i, p in enumerate(train):
            f.write(json.dumps(row(p, "train", i), ensure_ascii=False) + "\n")
    with open(DEV_OUT, "w", encoding="utf-8") as f:
        for i, p in enumerate(dev):
            f.write(json.dumps(row(p, "dev", i), ensure_ascii=False) + "\n")

    # 校验：dev 覆盖 1..50
    da = set(a for a, _ in dev)
    db = set(b for _, b in dev)
    missing_a = [v for v in range(LO, HI + 1) if v not in da]
    missing_b = [v for v in range(LO, HI + 1) if v not in db]

    # 进位占比
    def carry_rate(ps):
        c = sum(1 for a, b in ps if (a % 10 + b % 10) >= 10)
        return round(c / len(ps), 4)

    meta = {
        "experiment": "P0.7 数据：加法 2500 全组合",
        "format": PROMPT,
        "format_note": ("与 P0.6 一致。用户指令中的「38+44=」与 P0.6 实际格式不符，"
                        "按仓库现状以 P0.6 格式训练，「38+44=」用于不同模板测试。"),
        "total_pairs": 2500,
        "train": {"file": "simple_train_add_full.jsonl", "n": len(train),
                  "unique": len(set(train)), "carry_rate": carry_rate(train)},
        "dev": {"file": "simple_dev_add_full.jsonl", "n": len(dev),
                "unique": len(set(dev)), "carry_rate": carry_rate(dev),
                "covers_all_operands": not missing_a and not missing_b,
                "missing_a": missing_a, "missing_b": missing_b,
                "boundary_covered": {"1_in_dev": 1 in da or 1 in db,
                                     "50_in_dev": 50 in da or 50 in db}},
        "coverage_pct": round(100 * len(train) / 2500, 1),
        "epochs_at_12000_steps": 12000 / len(train),
        "note": ("2500 全组合后「训练集外未见组合」这一口径不再存在；"
                 "泛化改由「不同模板」「域外 51-60」「捷径诊断」三个口径衡量。"),
    }
    json.dump(meta, open(META_OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("全组合 %d -> train %d / dev %d" % (2500, len(train), len(dev)))
    print("dev 覆盖 a:%d/50 b:%d/50 | 缺 a %s | 缺 b %s"
          % (len(da), len(db), missing_a or "无", missing_b or "无"))
    print("进位占比 train %.1f%% / dev %.1f%%"
          % (100 * meta["train"]["carry_rate"], 100 * meta["dev"]["carry_rate"]))
    print("12000 步 = %.1f epoch" % meta["epochs_at_12000_steps"])
    print("->", os.path.basename(TRAIN_OUT), "/", os.path.basename(DEV_OUT))


if __name__ == "__main__":
    main()
