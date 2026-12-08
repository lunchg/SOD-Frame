"""P5d3a counterfactual 1: self-readout (three tiers), inference only, ckpt_p5c1.

Tier 1a: Q/K/V all from S_K, residual cut          H' = tanh(a_r) * R
Tier 1b: Q/K/V all from S_K, residual kept         H' = H + tanh(a_r) * R
Tier 1c: attention kept but query from S_K (state_query), residual kept

Because any readout with Q,K,V from S alone is token-independent, 1b/1c return a
per-sample vector broadcast over tokens; they differ only in how the 8 slots are
mixed (plain mean vs slot self-attention). Reported as required, with that caveat.

Baseline: the original readout (token query from H) measured in the same process.
Output: runs/p5d3a_counterfactual_1_{a,b,c}.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
MAX_NEW = 24


def norm(s):
    import re
    s = s.strip().lower()
    s = re.sub(r"\s+", "", s)
    return s.rstrip("。.!?；;，,")


def bootstrap_paired(ok_a, ok_b, n_boot=10000, seed=0):
    a, b = np.asarray(ok_a, float), np.asarray(ok_b, float)
    d = a - b
    rng = np.random.RandomState(seed)
    bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"diff": float(d.mean()),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = [json.loads(x) for x in open(os.path.join(DATA, "dev.jsonl"), encoding="utf-8")]
    if args.limit:
        dev = dev[:args.limit]

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5c1.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode=cfg.get("write_mode", "token_soft"),
                  update_mode=cfg.get("update_mode", "p5c1"),
                  use_rmsnorm=cfg.get("use_rmsnorm", True))
    sq.sea.qk_norm = bool(cfg.get("qk_norm", False))
    sq.sea.use_s0_norm = bool(cfg.get("use_s0_norm", False))
    sq.sea.eval()
    print("ckpt_p5c1 native config: qk_norm=%s use_s0_norm=%s"
          % (sq.sea.qk_norm, sq.sea.use_s0_norm), flush=True)

    def run_dev():
        rows, lat, ratio, rmax = [], [], [], []
        for it in dev:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)],
                               device=sq.device)
            sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen = sq.generate_greedy(ids, max_new_tokens=MAX_NEW,
                                     eos_id=tok.eos_token_id, use_sea=True)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000)
            if sq.last_inject_ratio is not None:
                ratio.append(float(sq.last_inject_ratio))
            if sq.last_R_max is not None:
                rmax.append(float(sq.last_R_max))
            sq.disable_sea()
            pred = tok.decode(gen[0], skip_special_tokens=True)
            rows.append({"id": it["id"], "steps": int(it["steps"]), "task": it["task"],
                         "gold": it["answer"], "raw": pred,
                         "ok": bool(norm(pred) == norm(it["answer"]))})
        by_steps = {}
        for r in rows:
            by_steps.setdefault(r["steps"], [0, 0])
            by_steps[r["steps"]][0] += int(r["ok"])
            by_steps[r["steps"]][1] += 1
        return {"n": len(rows), "accuracy": sum(r["ok"] for r in rows) / len(rows),
                "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                             for k, v in sorted(by_steps.items())},
                "latency_ms_mean": round(float(np.mean(lat)), 1),
                "inject_ratio_mean": round(float(np.mean(ratio)), 5) if ratio else None,
                "R_absmax_mean": round(float(np.mean(rmax)), 3) if rmax else None,
                "samples": rows}

    print("baseline (orig readout) ...", flush=True)
    base = run_dev()
    print("baseline acc %.4f" % base["accuracy"], flush=True)

    variants = [
        ("a", "state_only", True, "档 1a：Q/K/V 全来自 S_K，且切断残差 H'=tanh(a_r)·R"),
        ("b", "state_only", False, "档 1b：Q/K/V 全来自 S_K（无 attention），保留残差 H'=H+tanh(a_r)·R"),
        ("c", "state_query", False, "档 1c：保留 attention 但 query 来自 S_K，保留残差"),
    ]
    for tag, variant, drop, desc in variants:
        print("counterfactual 1%s ..." % tag, flush=True)
        sq.set_readout_variant(variant, drop_residual=drop)
        r = run_dev()
        sq.set_readout_variant("orig", drop_residual=False)
        out = {"counterfactual": "1" + tag, "description": desc,
               "checkpoint": "ckpt_p5c1.pt",
               "config": {"readout_variant": variant, "drop_residual": bool(drop)},
               "caveat": ("Q/K/V 全部来自 S 时读出必然与 token 位置无关，"
                          "因此 1b/1c 的 R 是 per-sample 向量；两者只差槽混合方式。"),
               "result": {k: v for k, v in r.items() if k != "samples"},
               "samples": r["samples"],
               "baseline": {k: v for k, v in base.items() if k != "samples"},
               "vs_baseline": bootstrap_paired([int(x["ok"]) for x in r["samples"]],
                                              [int(x["ok"]) for x in base["samples"]])}
        json.dump(out, open(os.path.join(RUNS, "p5d3a_counterfactual_1_%s.json" % tag),
                            "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("1%s acc %.4f  (baseline %.4f, drop %.2f pp)  inject_ratio %s"
              % (tag, r["accuracy"], base["accuracy"],
                 100 * (base["accuracy"] - r["accuracy"]), r["inject_ratio_mean"]),
              flush=True)


if __name__ == "__main__":
    main()
