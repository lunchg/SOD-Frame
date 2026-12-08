# -*- coding: utf-8 -*-
"""
P0.73  提批探针（零训练，只测「换一批要多久」）

回答一个问题：**现在「100k 步才 1 个 epoch」到底是数据多，还是每步只喂 1 条？**
做法：加载真实 ckpt 的 cfg 建 SODModel，在真实序列长度上跑「前向+反向+优化器一步」，
B 从 1 到 32，各测 10 步取中位数，记录显存峰值。

不训练、不改任何已有文件；只写 runs/v2_p0_73_batch_probe.json。

用法：
    py -3.11 scripts/v2_p0_73_batch_probe.py
    py -3.11 scripts/v2_p0_73_batch_probe.py --batches 1,2,4,8,16 --steps 10
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RUNS = os.path.join(os.path.dirname(HERE), "runs")

import sod_layer as SL  # noqa: E402

CKPT = os.path.join(RUNS, "v2_native_0_base_last.pt")
TRAIN_JSONL = os.path.join(RUNS, "simple_split_v1_train.jsonl")


def seq_len_stats(path, q=0.95):
    """从真实数据算字符级序列长度（prompt+answer），取 q 分位当探针长度。"""
    lens = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            lens.append(len(d["prompt"]) + len(d["answer"]) + 1)   # +1 给 EOS
    lens.sort()
    n = len(lens)
    return {
        "n": n,
        "mean": sum(lens) / n,
        "p50": lens[int(0.50 * n)],
        "p95": lens[min(n - 1, int(q * n))],
        "p99": lens[min(n - 1, int(0.99 * n))],
        "max": lens[-1],
    }


def make_model(cfg_dict, sea_all=False, matrix_sea=False):
    cfg = SimpleNamespace(**cfg_dict)
    if sea_all:
        cfg.sea_all = True
        cfg.no_sea = False
    if matrix_sea:
        cfg.write_mode = "matrix"          # 若实现里叫别的名，下面会打印实际值
    m = SL.SODModel(cfg).cuda()
    m.train()
    return m, cfg


def bench(m, B, L, steps, vocab):
    opt = torch.optim.AdamW(m.parameters(), lr=1e-5)
    ids = torch.randint(0, vocab, (B, L), device="cuda")
    labels = ids.clone()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    times = []
    try:
        for i in range(steps + 3):                     # 前 3 步热身不计
            t0 = time.perf_counter()
            loss, _ = m(ids, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            if i >= 3:
                times.append((time.perf_counter() - t0) * 1000.0)
    except torch.cuda.OutOfMemoryError:
        return {"B": B, "L": L, "oom": True}
    ms = statistics.median(times)
    return {
        "B": B,
        "L": L,
        "ms_per_step": round(ms, 2),
        "samples_per_s": round(B / (ms / 1000.0), 1),
        "peak_MB": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "last_loss": round(float(loss.detach()), 4),
        "oom": False,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--data", default=TRAIN_JSONL)
    ap.add_argument("--batches", default="1,2,4,8,16,32")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--len-quantile", type=float, default=0.95)
    args = ap.parse_args()

    sl = seq_len_stats(args.data, args.len_quantile)
    L = int(sl["p95"])
    print(f"[data] 序列长度(字符级) mean={sl['mean']:.1f} p50={sl['p50']} "
          f"p95={sl['p95']} p99={sl['p99']} max={sl['max']} → 探针 L={L}")

    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg_dict = dict(blob["cfg"])
    vocab = int(cfg_dict["vocab_size"])
    print(f"[ckpt] {os.path.basename(args.ckpt)} step={blob.get('step')} "
          f"d_model={cfg_dict.get('d_model')} n_layers={cfg_dict.get('n_layers')} "
          f"no_sea={cfg_dict.get('no_sea')} sea_all={cfg_dict.get('sea_all')} "
          f"grad_checkpoint={cfg_dict.get('grad_checkpoint')}")

    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    arms = [("base_no_sea", dict(sea_all=False, matrix_sea=False)),
            ("sea_all", dict(sea_all=True, matrix_sea=False))]

    out = {"experiment": "P0.73 提批探针", "ckpt": os.path.basename(args.ckpt),
           "seq_len_stats": sl, "L_used": L, "steps_timed": args.steps,
           "gpu": torch.cuda.get_device_name(0),
           "vram_MB": round(torch.cuda.get_device_properties(0).total_memory / 2**20),
           "arms": {}}

    for name, kw in arms:
        print(f"\n=== {name} ===")
        rows = []
        for B in batches:
            m, cfg = make_model(cfg_dict, **kw)
            n_par = sum(p.numel() for p in m.parameters())
            r = bench(m, B, L, args.steps, vocab)
            r["params_M"] = round(n_par / 1e6, 2)
            rows.append(r)
            print(f"  B={B:>3}  {r.get('ms_per_step','-')} ms/step  "
                  f"{r.get('samples_per_s','-')} smp/s  peak {r.get('peak_MB','-')} MB"
                  + ("  [OOM]" if r.get("oom") else ""))
            del m
            torch.cuda.empty_cache()
        out["arms"][name] = rows

    # ---- 换成「每个 epoch 要多久」 ----
    # 训练集唯一算式 12298 个、行 59010 行（见 simple_split_v1_manifest.json）
    with open(os.path.join(RUNS, "simple_split_v1_manifest.json"), encoding="utf-8") as f:
        mf = json.load(f)
    rows_train = mf["counts"]["rows"]["train"]
    base_rows = [r for r in out["arms"]["base_no_sea"] if not r.get("oom")]
    if base_rows:
        out["epoch_cost"] = {
            "train_rows": rows_train,
            "note": "epoch 时间 = 训练行数 / (samples_per_s × B) × B；即 行数/每步行数 × 步时。",
            "per_batch": {
                str(r["B"]): {
                    "steps_per_epoch": int(round(rows_train / r["B"])),
                    "hours_per_epoch": round(rows_train / r["B"] * r["ms_per_step"] / 1000 / 3600, 2),
                } for r in base_rows
            },
        }

    p = os.path.join(RUNS, "v2_p0_73_batch_probe.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[out] {p}")
    if "epoch_cost" in out:
        print("[epoch] " + json.dumps(out["epoch_cost"]["per_batch"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
