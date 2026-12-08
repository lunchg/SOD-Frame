"""P5d3b addendum: how large is the sea's actual perturbation of the residual stream?

For the three eval variants, run the prefill forward on dev[:50] and record
mean |gate*R| / mean |H| (the hook's last_inject_ratio) and |R|_max.
Output: runs/p5d3b_inject_ratio.json
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = [json.loads(x) for x in open(os.path.join(DATA, "dev.jsonl"), encoding="utf-8")][:50]
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3b.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sq.sea.qk_norm = bool(cfg.get("qk_norm", True))
    sq.sea.use_s0_norm = bool(cfg.get("use_s0_norm", True))
    sq.sea.readout_mix = bool(cfg.get("readout_mix", True))
    sq.sea.eval()
    out = {}
    for tag, calib, drop in (("full", 1.0, 0.0), ("calib", 0.7, 0.0),
                             ("calib_drop30", 0.7, 0.3)):
        sq.sea.h_calib = calib
        sq.sea.h_dropout_p = drop
        sq.sea.h_dropout_eval = drop > 0
        if drop > 0:
            torch.manual_seed(0)
        ratios, rmax = [], []
        with torch.no_grad():
            for it in dev:
                text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                               tokenize=False, add_generation_prompt=True)
                ids = torch.tensor([tok.encode(text, add_special_tokens=False)],
                                   device=sq.device)
                sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
                sq.forward(ids)
                sq.disable_sea()
                if sq.last_inject_ratio is not None:
                    ratios.append(float(sq.last_inject_ratio))
                if sq.last_R_max is not None:
                    rmax.append(float(sq.last_R_max))
        out[tag] = {"inject_ratio_mean": round(float(np.mean(ratios)), 6),
                    "R_absmax_mean": round(float(np.mean(rmax)), 3),
                    "gate": round(sq.sea.gate_value(), 6)}
        print(tag, out[tag], flush=True)
    json.dump(out, open(os.path.join(RUNS, "p5d3b_inject_ratio.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
