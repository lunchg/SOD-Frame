"""P5d3c6 step 0 · build ckpt_p5d3c6_clean.pt (no training).

Removes the two proven-dead readout branches from the *inference* graph:
  - W_q^r[:, H:] (the S_pool segment of the mixed query) -> zeroed
  - beta * R_state (explicit state injection) -> beta = 0, state_inject = False
The training-time injector (W_lm_state + L_state) is kept in the checkpoint so that
P5d3c7b can resume from it.

Verifies dev 300 accuracy stays within +-1pp of ckpt_p5d3c5 (11.33%); aborts otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
MAX_NEW = 24
REF_ACC = 0.1133


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def norm(s):
    s = re.sub(r"\s+", "", s.strip().lower())
    return s.rstrip("。.!?；;，,")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dev", type=int, default=300)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))[:args.n_dev]

    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3c5.pt"), map_location="cpu",
                    weights_only=False)
    sd = dict(ck["sea"])
    cfg = dict(ck.get("config", {}))
    H = 896
    Wq = sd["wq_r_mix.weight"].clone()
    assert Wq.shape[1] == H + 128, Wq.shape
    seg_before = float(Wq[:, H:].norm())
    Wq[:, H:] = 0.0
    sd["wq_r_mix.weight"] = Wq
    sd["beta_state"] = torch.zeros_like(sd["beta_state"])
    cfg.update({"state_inject": False, "beta_fixed": 0.0, "cleaned": "p5d3c6",
                "use_state_readout": True, "readout_mix": True, "readout_token": False,
                "readout_normR": True, "r_center": True})
    out_path = os.path.join(RUNS, "ckpt_p5d3c6_clean.pt")
    torch.save({"sea": sd, "config": cfg, "cleaned_from": "ckpt_p5d3c5.pt"}, out_path)
    print("clean ckpt written: %s (S_pool seg ||W|| %.3f -> 0, beta -> 0)"
          % (out_path, seg_before), flush=True)

    # ---- verify on dev ----
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    sq.sea.load_state_dict(sd, strict=False)      # no enable_state_readout: W_state unused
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
    assert sea.w_state is None, "W_state must not be instantiated for the clean inference path"
    ok, rows = 0, []
    for it in dev:
        text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                       tokenize=False, add_generation_prompt=True)
        ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
        sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
        gen = sq.generate_greedy(ids, max_new_tokens=MAX_NEW, eos_id=tok.eos_token_id,
                                 use_sea=True)
        sq.disable_sea()
        pred = tok.decode(gen[0], skip_special_tokens=True)
        good = bool(norm(pred) == norm(it["answer"]))
        ok += int(good)
        rows.append({"id": it["id"], "steps": int(it["steps"]), "ok": good})
    acc = ok / len(dev)
    by = {}
    for r in rows:
        by.setdefault(r["steps"], [0, 0])
        by[r["steps"]][0] += int(r["ok"])
        by[r["steps"]][1] += 1
    delta = 100 * (acc - REF_ACC)
    print("clean dev acc %.4f (ref %.4f, delta %+.2fpp)" % (acc, REF_ACC, delta), flush=True)
    res = {"checkpoint": out_path, "dev_acc": acc, "ref_acc": REF_ACC,
           "delta_pp": round(delta, 3), "n": len(dev),
           "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                        for k, v in sorted(by.items())},
           "wq_state_seg_norm_before": round(seg_before, 4),
           "beta_after": 0.0, "state_inject": False,
           "w_state_loaded": False, "verdict": "PASS" if abs(delta) <= 1.0 else "FAIL"}
    json.dump(res, open(os.path.join(RUNS, "p5d3c6_clean_check.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    if abs(delta) > 1.0:
        print("ABORT: clean path changed accuracy by more than 1pp", flush=True)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
