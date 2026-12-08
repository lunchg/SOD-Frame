"""V2.0 · 测 train CE vs val CE（判据 2/3：train CE<0.9、val-train<0.15）。

关键：train CE 必须用【训练集】测，不能用 dev。
但训练集是 4800 条、模型是 1 epoch 过的，直接测 train CE 会偏低（同批数据刚见过）。
按用户口径就是要 train CE（拟合度），所以照测，同时记录 val（dev，未见数据）。

用法: python v2_measure_ce.py <ckpt> <out.json> [--train-file simple_train_4800.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

N_TRAIN = 200
N_VAL = 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--train-file", default="simple_train_4800.jsonl")
    args = ap.parse_args()

    path = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(RUNS, args.ckpt)
    eng = D.Engine(path)

    toks = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"),
                          encoding="utf-8"))["tokens"]
    stoi = {t: i for i, t in enumerate(toks)}

    def ce_of(rows, n):
        s, cnt = 0.0, 0
        with torch.no_grad():
            for r in rows[:n]:
                p = [stoi.get(c, 1) for c in r["prompt"]] + [2]
                a = [stoi.get(c, 1) for c in r["answer"]] + [2]
                ids = torch.tensor([p + a], device="cuda")
                labels = torch.tensor([[-100] * len(p) + a], device="cuda")
                loss, _ = eng.model(ids, labels)
                s += float(loss)
                cnt += 1
        return s / max(1, cnt)

    train_rows = D.load(os.path.join(RUNS, args.train_file))
    dev_rows = D.load(os.path.join(RUNS, "simple_dev.jsonl"))

    tr = ce_of(train_rows, N_TRAIN)
    va = ce_of(dev_rows, N_VAL)

    out = {
        "ckpt": os.path.basename(path), "step": eng.step,
        "train_file": args.train_file,
        "n_train_samples": N_TRAIN, "n_val_samples": N_VAL,
        "train_ce": round(tr, 4),
        "val_ce": round(va, 4),
        "val_minus_train": round(va - tr, 4),
        "criterion_train_ce_lt_0_9": bool(tr < 0.9),
        "criterion_val_minus_train_lt_0_15": bool((va - tr) < 0.15),
    }
    json.dump(out, open(os.path.join(RUNS, args.out), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
