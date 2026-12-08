"""Evaluate a P2 checkpoint on dev (P2 does not touch test).

Modes: sea (fixed K steps, no CoT tokens) and nosea (frozen backbone, direct answer).
Reports accuracy by 2/3/4 steps and by task, latency, peak memory, generated tokens.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")


def norm(s):
    s = s.strip().lower()
    s = re.sub(r"\s+", "", s)
    return s.rstrip("。.!?；;，,")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--mode", choices=["sea", "nosea"], default="sea")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=24)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    items = [json.loads(x) for x in open(os.path.join(DATA, args.split + ".jsonl"), encoding="utf-8")]
    if args.limit:
        items = items[:args.limit]

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", insert_layer=12,
                 n_slots=8, d_slot=128, K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_%s.pt" % args.run), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    _cfg = ck.get("config", {})
    if _cfg.get("write_mode"):
        sq.set_update(write_mode=_cfg["write_mode"], update_mode=_cfg.get("update_mode"),
                      use_rmsnorm=_cfg.get("use_rmsnorm"))
    sq.sea.eval()

    correct = 0
    per_step = {}
    per_task = {}
    lat = []
    gen_tokens = []
    peak_mb = None
    samples = []
    for idx, it in enumerate(items):
        msgs = [{"role": "user", "content": it["prompt"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")

        if args.mode == "sea":
            sq.enable_sea(torch.ones_like(p, dtype=torch.bool))
        else:
            sq.disable_sea()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = sq.generate_greedy(p, max_new_tokens=args.max_new, eos_id=tok.eos_token_id,
                                 use_sea=(args.mode == "sea"))
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000
        lat.append(dt)
        gen_tokens.append(int(out.shape[1]))
        sq.disable_sea()

        pred = tok.decode(out[0], skip_special_tokens=True)
        ok = norm(pred) == norm(it["answer"])
        samples.append({"id": it["id"], "steps": it["steps"], "task": it["task"],
                        "gold": it["answer"], "raw": pred, "pred": pred, "ok": bool(ok)})
        correct += int(ok)
        per_step.setdefault(it["steps"], [0, 0])
        per_step[it["steps"]][0] += int(ok)
        per_step[it["steps"]][1] += 1
        per_task.setdefault(it["task"], [0, 0])
        per_task[it["task"]][0] += int(ok)
        per_task[it["task"]][1] += 1
        if idx == 0:
            torch.cuda.reset_peak_memory_stats()
            if args.mode == "sea":
                sq.enable_sea(torch.ones_like(p, dtype=torch.bool))
            else:
                sq.disable_sea()
            sq.generate_greedy(p, max_new_tokens=args.max_new, eos_id=tok.eos_token_id,
                               use_sea=(args.mode == "sea"))
            torch.cuda.synchronize()
            peak_mb = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
            sq.disable_sea()

    rep = {
        "generated": "2026-11-29 (Asia/Shanghai) P2",
        "run": args.run, "mode": args.mode, "split": args.split, "n": len(items),
        "accuracy": correct / len(items),
        "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                     for k, v in sorted(per_step.items())},
        "by_task": {k: {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                    for k, v in sorted(per_task.items())},
        "latency_ms_mean": round(sum(lat) / len(lat), 2),
        "latency_ms_p50": round(sorted(lat)[len(lat) // 2], 2),
        "generated_tokens_mean": round(sum(gen_tokens) / len(gen_tokens), 2),
        "sea_steps": 4 if args.mode == "sea" else 0,
        "peak_mem_mb": peak_mb,
        "device": "cuda", "dtype": "bf16",
        "samples": samples,
    }
    out_path = os.path.join(RUNS, "eval_%s_%s_%s.json" % (args.run, args.mode, args.split))
    json.dump(rep, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
