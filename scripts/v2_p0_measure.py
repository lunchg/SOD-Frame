"""P0 四对照 · 统一的 exact-match 测量脚本。

用法:
    python v2_p0_measure.py <ckpt_basename> <out_basename> [--dev-file ...]

口径与 P0 主实验完全一致：
    greedy 解码，max_new=16
    exact-match = 去首尾空格后与 answer 完全相等
    同时报空输出率、退化串率、平均输出长度、逐模板命中
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

N_TRAIN = 200
N_DEV = 200
MAX_NEW = 16


def eval_rows(eng, rows, n, want_samples=False):
    n = min(n, len(rows))          # 数据文件不足 n 条时用真实条数做分母
    hit = 0
    empty = 0
    degen = 0
    lens = []
    by_t = Counter()
    ok_t = Counter()
    samples = []
    with torch.no_grad():
        for r in rows[:n]:
            cur = list(eng.encode(r["prompt"]) + [eng.eos])
            gen = []
            for _ in range(MAX_NEW):
                lg = eng.model(torch.tensor([cur], device="cuda"))
                nx = int(lg[0, -1].argmax())
                if nx == eng.eos:
                    break
                gen.append(nx)
                cur.append(nx)
            pred = eng.decode(gen)
            lens.append(len(pred))
            if pred == "":
                empty += 1
            body = pred.replace(",", "").replace("-", "")
            if body and len(set(body)) <= 1 and len(pred) > 1:
                degen += 1
            t = r.get("template", "?")
            by_t[t] += 1
            ok = pred.strip() == r["answer"].strip()
            if ok:
                hit += 1
                ok_t[t] += 1
            if want_samples and len(samples) < 8:
                samples.append({"prompt": r["prompt"][:38], "gold": r["answer"],
                                "pred": pred, "ok": ok})
    return {
        "n": n,
        "exact_match": hit,
        "rate": round(hit / n, 4),
        "empty": empty,
        "empty_rate": round(empty / n, 4),
        "degen": degen,
        "degen_rate": round(degen / n, 4),
        "avg_len": round(sum(lens) / len(lens), 2),
        "by_template": {t: "%d/%d" % (ok_t[t], by_t[t]) for t in sorted(by_t)},
        "samples": samples if want_samples else None,
    }


def main():
    ckpt = sys.argv[1]
    outname = sys.argv[2]
    dev_file = "simple_dev.jsonl"
    train_file = "simple_train.jsonl"
    for i, a in enumerate(sys.argv):
        if a == "--dev-file" and i + 1 < len(sys.argv):
            dev_file = sys.argv[i + 1]
        if a == "--train-file" and i + 1 < len(sys.argv):
            train_file = sys.argv[i + 1]

    path = ckpt if os.path.isabs(ckpt) else os.path.join(RUNS, ckpt)
    if not os.path.exists(path):
        raise SystemExit("missing %s" % path)

    eng = D.Engine(path)
    tr = D.load(os.path.join(RUNS, train_file))
    dv = D.load(os.path.join(RUNS, dev_file))

    r_tr = eval_rows(eng, tr, N_TRAIN, want_samples=True)
    r_dev = eval_rows(eng, dv, N_DEV)

    out = {"ckpt": os.path.basename(path), "step": eng.step,
           "dev_file": dev_file, "train_file": train_file,
           "train": r_tr, "dev": r_dev}
    json.dump(out, open(os.path.join(RUNS, outname), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("TRAIN exact %d/%d = %.1f%% | empty %.1f%% | degen %.1f%% | len %.1f"
          % (r_tr["exact_match"], r_tr["n"], 100 * r_tr["rate"],
             100 * r_tr["empty_rate"], 100 * r_tr["degen_rate"], r_tr["avg_len"]))
    print("DEV   exact %d/%d = %.1f%% | empty %.1f%% | degen %.1f%% | len %.1f"
          % (r_dev["exact_match"], r_dev["n"], 100 * r_dev["rate"],
             100 * r_dev["empty_rate"], 100 * r_dev["degen_rate"], r_dev["avg_len"]))
    print("by_template(train):", r_tr["by_template"])
    print("samples:")
    for s in r_tr["samples"]:
        print("   %-40s gold=%-9s pred=%-9s %s"
              % (s["prompt"], s["gold"], s["pred"], "OK" if s["ok"] else "x"))
    print("->", outname)


if __name__ == "__main__":
    main()
