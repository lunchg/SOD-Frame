"""P5d3c9c eval: Pareto point (simple_dev, arith_dev) for ckpt_p5d3c9c."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
D_SIMPLE = os.environ.get("SEACOT_DATA") or RUNS
D_ARITH = os.path.join(ROOT, "data")


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def norm(s):
    s = re.sub(r"\s+", "", s.strip().lower())
    return s.rstrip("。.!?；;，,")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    sd = load_jsonl(os.path.join(D_SIMPLE, "simple_dev.jsonl"))[:args.n]
    ad = load_jsonl(os.path.join(D_ARITH, "dev.jsonl"))[:args.n]
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3c9c.pt"), map_location="cuda",
                    weights_only=False)
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sea = sq.sea
    sea.qk_norm = True
    sea.use_s0_norm = True
    sea.readout_token = False
    sea.readout_mix = True
    sea.readout_stateq = False
    sea.readout_normR = True
    sea.r_center = True
    sea.use_state_readout = False
    sea.state_inject = False
    sea.ar_temp_learnable = True
    sea.eval()
    sea.h_calib = 1.0
    sea.h_dropout_p = 0.0

    def ev(items, use_sea=True):
        ok = 0
        for it in items:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
            if use_sea:
                sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
            else:
                sq.disable_sea()
            g = sq.generate_greedy(ids, max_new_tokens=24, eos_id=tok.eos_token_id,
                                   use_sea=use_sea)
            sq.disable_sea()
            ok += int(norm(tok.decode(g[0], skip_special_tokens=True)) == norm(it["answer"]))
        return ok / len(items)

    print("simple_dev(sea) ...", flush=True)
    s_acc = ev(sd, True)
    print("  %.4f" % s_acc, flush=True)
    print("arith_dev(sea) ...", flush=True)
    a_acc = ev(ad, True)
    print("  %.4f" % a_acc, flush=True)
    print("arith_dev(no-sea) ...", flush=True)
    a_ns = ev(ad, False)
    print("  %.4f" % a_ns, flush=True)

    win1 = (s_acc >= 0.80 and a_acc >= 0.10)
    win2 = (s_acc >= 0.85 and a_acc >= 0.08)
    fail = (s_acc < 0.70 and a_acc < 0.08)
    out = {"checkpoint": "ckpt_p5d3c9c.pt", "n": len(sd),
           "pareto": {"simple_dev": s_acc, "arith_dev": a_acc},
           "arith_dev_no_sea": a_ns,
           "acceptable": bool(win1 or win2),
           "acceptable_rule": {"A": "simple>=80 & arith>=10", "B": "simple>=85 & arith>=8"},
           "failed": bool(fail), "train": cfg}
    json.dump(out, open(os.path.join(RUNS, "p5d3c9c_pareto.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(out["pareto"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
