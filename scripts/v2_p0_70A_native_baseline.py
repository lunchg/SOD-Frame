"""P0.70-A 原生框架可信基线：修掉「评测模板错配」后重测。

旧评测器（v2_native_summary.py）的问题（已实测确认）：
  TMPL = "计算 %d + %d。只输出数字。"   ——只有一个模板
  但训练集 simple_train_asls.jsonl 有 24 个 (task, tmpl_id) 组合：
    add/sub 各 7 种（H1/H3/H4/V0/V1/V2/V3），list 3 种，state 7 种
  且训练用的是 "24+34 是多少？" 这类写法，与旧 TMPL 不同。
  → 旧脚本在 no_ffn_4k 上报 exact=0%，而该 ckpt 在自己训练集上有 57.5%。

本脚本：
  1) 从 simple_train_asls.jsonl 的**留出 split** 取样本（若无则从 train 里按模板分层抽样）
  2) 按 task × tmpl_id 分层评测，报每格 exact + 汇总
  3) 同一批样本评四个原生 ckpt（base10k / base4k / noffn4k / oc_direct4k）
  4) 明确标注每个数的来源 ckpt 与样本集合

判据（沿用用户 2026-12-01 定的口径，但基改为配对基线）：
  - 组件① no_ffn 相对 base_4k 掉 <10pp
  - 组件② oc_direct 相对 base_4k 掉 <5pp
"""
from __future__ import annotations

import collections
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

CKPTS = [
    ("base_10k",      "v2_native_0_base_last.pt",       "纯 Transformer 基线 10000 步"),
    ("base_4k",       "v2_native0b_base4k_last.pt",     "纯 Transformer 基线 4000 步（配对基线）"),
    ("no_ffn_4k",     "v2_native1b_noffn4k_last.pt",    "组件① 无 FFN + 每层海流"),
    ("oc_direct_4k",  "v2_native2b_direct4k_last.pt",   "组件② OC→OC 直连"),
]
TRAIN_JSONL = os.path.join(RUNS, "simple_train_asls.jsonl")
N_PER_CELL = 12          # 每 (task, tmpl_id) 取多少条
MAX_NEW = 8


def load_engine(ckpt_path):
    from types import SimpleNamespace
    import sod_layer as SL
    blob = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    cfg = SimpleNamespace(**blob["cfg"])
    model = SL.SODModel(cfg).cuda()
    miss, unexp = model.load_state_dict(blob["model"], strict=False)
    model.eval()
    return model, cfg, blob.get("step"), list(miss), list(unexp)


def make_vocab():
    """直接读 runs/sod_v1_vocab.json（108 个字符级 token），不依赖任何 ckpt。"""
    blob = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"), encoding="utf-8"))
    tokens = blob["tokens"]
    return tokens, {t: i for i, t in enumerate(tokens)}


def build_eval_set(vocab):
    """按 (task, tmpl_id) 分层抽样，优先用 split != train。"""
    rows = [json.loads(l) for l in open(TRAIN_JSONL, encoding="utf-8")]
    held = [r for r in rows if r.get("split") not in (None, "train")]
    seen = set()
    for r in held:
        seen.add((r["task"], r["tmpl_id"]))
    use = held if len(seen) >= 20 else rows
    src = "held_out" if use is held else "train(分层抽样)"

    buckets = collections.defaultdict(list)
    for r in use:
        buckets[(r["task"], r["tmpl_id"])].append(r)
    ev = {}
    for k, v in sorted(buckets.items()):
        # 取分布末尾的样本，减少与训练早期 batch 的重叠
        ev[k] = v[-N_PER_CELL:]
    return ev, src, len(rows)


def gen(model, prompt, tokens, stoi, eos, max_new=MAX_NEW):
    cur = [stoi.get(c, stoi.get("<UNK>", 3)) for c in prompt] + [eos]
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            lg = model(torch.tensor([cur], device="cuda"))
            nx = int(lg[0, -1].argmax())
            if nx == eos:
                break
            out.append(nx)
            cur.append(nx)
    return "".join(tokens[i] for i in out if 0 <= i < len(tokens) and i > 2).strip()


def main():
    tokens, stoi = make_vocab()
    eos = stoi["<EOS>"]

    ev, src, n_total = build_eval_set(tokens)
    print("训练集 %d 行；评测样本来源=%s；%d 个 (task,tmpl) 格；每格 %d 条"
          % (n_total, src, len(ev), N_PER_CELL))
    if src.startswith("train"):
        print("  ⚠ 该数据集没有留出 split（全 65600 行都是 split=train），")
        print("    因此本表是「训练集自测」，只能用于相对比较（配对基线），不能当泛化率。")
    cells = list(ev.keys())
    print("  格: %s" % ", ".join("%s/%s" % c for c in cells[:8]))

    out = {"experiment": "P0.70-A 原生框架可信基线（修评测模板错配）",
           "eval_source": src, "cells": ["%s/%s" % c for c in cells],
           "n_per_cell": N_PER_CELL, "results": {}}

    for tag, fn, desc in CKPTS:
        p = os.path.join(RUNS, fn)
        if not os.path.exists(p):
            out["results"][tag] = {"status": "MISSING"}
            print("\n%-14s MISSING" % tag)
            continue
        try:
            model, cfg, step, miss, unexp = load_engine(p)
        except Exception as e:
            out["results"][tag] = {"status": "LOAD_FAIL", "err": str(e)}
            print("\n%-14s LOAD_FAIL %s" % (tag, e))
            continue

        per_cell, tot_hit, tot_n = {}, 0, 0
        for cell, samples in ev.items():
            hit = 0
            for r in samples:
                pred = gen(model, r["prompt"], tokens, stoi, eos)
                if pred == r["answer"]:
                    hit += 1
            per_cell["%s/%s" % cell] = {"n": len(samples), "exact": hit,
                                        "rate": round(hit / len(samples), 3)}
            tot_hit += hit
            tot_n += len(samples)

        # 分 task 汇总
        by_task = collections.defaultdict(lambda: [0, 0])
        for cell, d in per_cell.items():
            t = cell.split("/")[0]
            by_task[t][0] += d["exact"]
            by_task[t][1] += d["n"]

        overall = round(tot_hit / tot_n, 4) if tot_n else 0.0
        out["results"][tag] = {
            "desc": desc, "ckpt": fn, "step": step,
            "params_M": round(sum(q.numel() for q in model.parameters()) / 1e6, 2),
            "overall_exact": overall, "n": tot_n,
            "by_task": {t: {"exact": round(v[0] / v[1], 3), "n": v[1]}
                        for t, v in by_task.items()},
            "per_cell": per_cell,
            "load_missing": len(miss),
        }
        print("\n%-14s step=%-6s params=%.2fM  overall=%.2f%%  (n=%d)"
              % (tag, step, out["results"][tag]["params_M"], 100 * overall, tot_n))
        print("   by task: " + "  ".join("%s=%.1f%%" % (t, 100 * v["exact"])
                                         for t, v in out["results"][tag]["by_task"].items()))
        del model
        torch.cuda.empty_cache()

    # ---- 配对差值（这才是主判据）----
    b4 = out["results"].get("base_4k", {}).get("overall_exact")
    b10 = out["results"].get("base_10k", {}).get("overall_exact")
    crit = {}
    if b4 is not None:
        for tag, thr in (("no_ffn_4k", 10.0), ("oc_direct_4k", 5.0)):
            v = out["results"].get(tag, {}).get("overall_exact")
            if v is not None:
                d = (b4 - v) * 100
                crit[tag] = {"base_4k": b4, "this": v, "delta_pp": round(d, 2),
                             "threshold_drop_pp": thr,
                             "pass": d < thr}
    out["paired"] = {"base_4k": b4, "base_10k": b10, "criteria": crit}

    print("\n" + "=" * 70)
    print("配对判据（主判据；base_4k 是同数据同步数的纯 Transformer 基线）")
    for tag, c in crit.items():
        print("  %-14s base_4k=%.2f%%  本臂=%.2f%%  掉 %+.2fpp (阈值 <%gpp) -> %s"
              % (tag, 100 * c["base_4k"], 100 * c["this"], -c["delta_pp"],
                 c["threshold_drop_pp"], "过" if c["pass"] else "不过"))

    json.dump(out, open(os.path.join(RUNS, "v2_p0_70A_native_baseline.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n-> runs/v2_p0_70A_native_baseline.json")


if __name__ == "__main__":
    main()
