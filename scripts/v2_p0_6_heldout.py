"""P0.6 · 严格留出集测量（去 leakage + 去重）

背景：simple_dev_add.jsonl 有 75 条，其中 21 条与 simple_train_add.jsonl 的 prompt
完全重叠；simple_train_add.jsonl 600 条只有 529 个唯一 prompt。
因此「dev 33.3%」不是纯泛化数，本脚本给出三个口径：

  A  dev_all      : 75 条全部
  B  dev_heldout  : 剔除与 train 重叠后的子集（真正的泛化口径）
  C  train_dedup  : 训练集按唯一 prompt 去重后重测（排除重复计分）

输出 runs/v2_p0_6_heldout.json
"""
from __future__ import annotations

import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

MAX_NEW = 16
CKPT = os.path.join(RUNS, "v2_p0_6_add_only_last.pt")
TRAIN_F = os.path.join(RUNS, "simple_train_add.jsonl")
DEV_F = os.path.join(RUNS, "simple_dev_add.jsonl")

# 可选覆盖：--ckpt X --out Y  （用于「更多步数」等后续 ckpt 复用同一口径）
OUT_NAME = "v2_p0_6_heldout.json"
for _i, _a in enumerate(sys.argv):
    if _a == "--ckpt" and _i + 1 < len(sys.argv):
        CKPT = (sys.argv[_i + 1] if os.path.isabs(sys.argv[_i + 1])
                else os.path.join(RUNS, sys.argv[_i + 1]))
    elif _a == "--out" and _i + 1 < len(sys.argv):
        OUT_NAME = sys.argv[_i + 1]


def key(row):
    """prompt 的规范化 key（去掉空格，避免格式差异造成假重叠）。"""
    return row["prompt"].replace(" ", "").strip()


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


def run(eng, rows, name):
    hit = 0
    recs = []
    for r in rows:
        pred = gen(eng, r["prompt"])
        ok = pred == r["answer"].strip()
        hit += ok
        recs.append({"gold": r["answer"], "pred": pred, "ok": ok})
    n = len(rows)
    return {"name": name, "n": n, "exact": hit,
            "rate": round(hit / n, 4) if n else None,
            "wrong_examples": [x for x in recs if not x["ok"]][:10]}


def main():
    if not os.path.exists(CKPT):
        raise SystemExit("missing %s" % CKPT)
    eng = D.Engine(CKPT)
    tr = D.load(TRAIN_F)
    dv = D.load(DEV_F)

    tr_keys = set(key(r) for r in tr)
    dev_held = [r for r in dv if key(r) not in tr_keys]

    # 训练集去重：每个唯一 prompt 只测一次
    seen = set()
    tr_dedup = []
    for r in tr:
        k = key(r)
        if k in seen:
            continue
        seen.add(k)
        tr_dedup.append(r)

    A = run(eng, dv, "dev_all")
    B = run(eng, dev_held, "dev_heldout_no_leak")
    C = run(eng, tr_dedup, "train_dedup")

    out = {
        "ckpt": os.path.basename(CKPT),
        "leakage": {
            "train_rows": len(tr), "train_unique": len(tr_keys),
            "dev_rows": len(dv), "dev_in_train": len(dv) - len(dev_held),
            "dev_heldout": len(dev_held),
        },
        "A_dev_all": A, "B_dev_heldout": B, "C_train_dedup": C,
        "reading": None,
    }
    if B["rate"] is not None:
        out["reading"] = (
            "严格留出集（%d 条，与训练集无重叠）exact = %.1f%%；"
            "训练集去重后 %.1f%%。两者差距是记忆/泛化差，"
            "但 train_dedup 仍是在训练中见过的 prompt，不是泛化数。"
            % (B["n"], 100 * B["rate"], 100 * (C["rate"] or 0))
        )
    json.dump(out, open(os.path.join(RUNS, OUT_NAME), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

    print("train rows %d / unique %d" % (len(tr), len(tr_keys)))
    print("dev rows %d / in-train overlap %d / heldout %d"
          % (len(dv), len(dv) - len(dev_held), len(dev_held)))
    for r in (A, B, C):
        print("  %-22s %3d/%3d = %5.1f%%" % (r["name"], r["exact"], r["n"],
                                             100 * (r["rate"] or 0)))
    print(out["reading"])
    print("-> v2_p0_6_heldout.json")


if __name__ == "__main__":
    main()
