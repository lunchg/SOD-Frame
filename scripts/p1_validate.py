"""P1 validation: hook no-side-effect (layer A), near-zero gate (layer B), E-matrix smoke,
flag alternation, T=384 VRAM, warmup/steady timing. Inference only; no training.

Usage: python scripts/p1_validate.py --dtype bf16|cuda... (see argparse)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
CACHE_SNAP = (r"D:\SeaCoT\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
              r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
GEN = "2026-11-29 (Asia/Shanghai) P1"


def e_stats(E_list):
    """E_list: K x [1,N,N] fp32. Returns per-step and aggregate stats."""
    per_step = []
    all_rows = []
    for k, E in enumerate(E_list):
        p = E[0].double()                     # [N,N]
        rows = p.clamp_min(1e-30)
        ent = float((-(rows.log() * p).sum(-1)).mean())
        nz = float((p > 0).float().mean())
        per_step.append({
            "step": k,
            "min": float(p.min()),
            "max": float(p.max()),
            "entropy_mean": ent,
            "nonzero_frac": nz,
            "row_max_zero_frac": float((p == 0).float().mean(-1).max()),
            "row_sums_ok": bool(torch.allclose(p.sum(-1),
                                               torch.ones(p.shape[0], dtype=p.dtype, device=p.device),
                                               atol=1e-6)),
        })
        all_rows.append(p)
    allp = torch.stack(all_rows)              # [K,N,N]
    ent_rows = (-(allp.clamp_min(1e-30).log() * allp).sum(-1)).reshape(-1)
    zero_frac_rows = (allp == 0).float().mean(-1).reshape(-1)
    return {
        "steps": per_step,
        "aggregate": {
            "min": float(allp.min()),
            "max": float(allp.max()),
            "entropy_mean": float(ent_rows.mean()),
            "entropy_min_row": float(ent_rows.min()),
            "entropy_max_row": float(ent_rows.max()),
            "entropy_uniform_reference": math.log(allp.shape[-1]),
            "nonzero_frac": float((allp > 0).float().mean()),
            "rows_with_any_zero": int((zero_frac_rows > 0).sum()),
            "row_max_zero_frac": float(zero_frac_rows.max()),
            "rows_over_half_zero": int((zero_frac_rows > 0.5).sum()),
            "structural_mask_on_E": False,
            "topk_on_E": False,
            "dropout_on_E": False,
            "matrix_step0": all_rows[0].tolist(),
            "matrix_step_last": all_rows[-1].tolist(),
        },
    }


def build_long_ids(tok, target=384):
    base = ("请一步一步计算下面这道题，并把最终答案写在最后。"
            "小明有若干个苹果，先得到一些，又送出一些，再得到一些，请问最后有多少个？")
    ids = tok(base, return_tensors="pt", add_special_tokens=False).input_ids
    while ids.shape[1] < target:
        ids = torch.cat([ids, ids], dim=1)
    return ids[:, :target]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    out_path = args.out or os.path.join(RUNS, "p1_report_%s.json" % args.dtype)
    os.makedirs(RUNS, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CACHE_SNAP, local_files_only=True)

    t0 = time.time()
    sq = SeaQwen(CACHE_SNAP, dtype=dtype, device=args.device, insert_layer=12,
                 n_slots=8, d_slot=128, K=4, local_files_only=True)
    load_s = round(time.time() - t0, 2)

    messages = [{"role": "user", "content": "3 加 4 等于多少？"}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False)
    ids = enc["input_ids"].to(sq.device)
    am = enc["attention_mask"].to(sq.device)
    T = ids.shape[1]
    prompt_mask = torch.ones_like(ids, dtype=torch.bool)

    rep = {
        "generated": GEN, "stage": "P1", "dtype": args.dtype, "device": args.device,
        "model_path": CACHE_SNAP, "insert_layer": 12,
        "n_slots": 8, "d_slot": 128, "K": 4,
        "sea_param_count": sq.sea.param_count(),
        "model_load_seconds": load_s,
        "input_tokens": T,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "counts": {}, "layerA": {}, "layerB": {}, "E": {}, "flags": {},
        "timing": {}, "memory": {},
    }

    with torch.no_grad():
        # ---------- baseline: no hook at all ----------
        sq.reset_counters()
        base = sq.forward(ids, am)
        base_logits = base.logits.clone()

        # ---------- layer A: hook installed, sea disabled ----------
        sq.install_hook()
        sq.disable_sea()
        sq.reset_counters()
        a = sq.forward(ids, am)
        a_logits = a.logits.clone()
        dA = (base_logits.float() - a_logits.float()).abs()
        rep["layerA"] = {
            "hook_calls": sq.counters["hook_calls"],
            "sea_calls": sq.counters["sea_calls"],
            "max_abs_diff": float(dA.max()),
            "mean_abs_diff": float(dA.mean()),
            "exact_equal": bool(torch.equal(base_logits, a_logits)),
            "threshold": 1e-3 if args.dtype == "bf16" else 0.0,
            "pass": (float(dA.max()) <= (1e-3 if args.dtype == "bf16" else 0.0)),
        }

        # ---------- layer B: hook installed, sea enabled (alpha=-8, W_o zero) ----------
        sq.enable_sea(prompt_mask)
        sq.reset_counters()
        b = sq.forward(ids, am)
        b_logits = b.logits.clone()
        dB = (base_logits.float() - b_logits.float()).abs()
        rep["layerB"] = {
            "hook_calls": sq.counters["hook_calls"],
            "sea_calls": sq.counters["sea_calls"],
            "sea_steps": sq.counters["sea_steps"],
            "gate_tanh_alpha": sq.sea.gate_value(),
            "readout_abs_max": sq.last_R_max,
            "max_abs_diff": float(dB.max()),
            "mean_abs_diff": float(dB.mean()),
            "exact_equal": bool(torch.equal(base_logits, b_logits)),
            "threshold": 1e-2 if args.dtype == "bf16" else 1e-4,
            "pass": (float(dB.max()) < (1e-2 if args.dtype == "bf16" else 1e-4)),
        }
        rep["E"] = e_stats(sq.last_E)

        # ---------- flag alternation: F -> T -> F -> T ----------
        seq_logits = []
        seq_counts = []
        for flag in (False, True, False, True):
            if flag:
                sq.enable_sea(prompt_mask)
            else:
                sq.disable_sea()
            sq.reset_counters()
            o = sq.forward(ids, am)
            seq_logits.append(o.logits.clone())
            seq_counts.append(dict(sq.counters))
        rep["flags"] = {
            "sequence": ["F", "T", "F", "T"],
            "counters": seq_counts,
            "teacher_sea_calls_zero": all(c["sea_calls"] == 0 for c in seq_counts[0::2]),
            "student_sea_steps_4": all(c["sea_steps"] == 4 for c in seq_counts[1::2]),
            "F1_eq_F2": bool(torch.equal(seq_logits[0], seq_logits[2])),
            "T1_eq_T2": bool(torch.equal(seq_logits[1], seq_logits[3])),
            "F_max_abs_diff": float((seq_logits[0].float() - seq_logits[2].float()).abs().max()),
            "T_max_abs_diff": float((seq_logits[1].float() - seq_logits[3].float()).abs().max()),
            "no_state_leak": bool(torch.equal(seq_logits[0], seq_logits[2])
                                  and torch.equal(seq_logits[1], seq_logits[3])),
        }

        # ---------- timing: warmup + steady (student, T=39) ----------
        def timed_forward(ids_, am_):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t = time.perf_counter()
            sq.forward(ids_, am_)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            return (time.perf_counter() - t) * 1000

        sq.enable_sea(prompt_mask)
        warm = timed_forward(ids, am)
        steady = [timed_forward(ids, am) for _ in range(4)]
        rep["timing"]["T39"] = {"warmup_ms": round(warm, 2),
                                "steady_mean_ms": round(sum(steady) / len(steady), 2),
                                "steady_runs_ms": [round(x, 2) for x in steady]}

        # ---------- memory: T=39 ----------
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            sq.forward(ids, am)
            torch.cuda.synchronize()
            rep["memory"]["T39_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)

        # ---------- T=384 ----------
        long_ids = build_long_ids(tok, 384).to(sq.device)
        long_am = torch.ones_like(long_ids)
        long_mask = torch.ones_like(long_ids, dtype=torch.bool)
        sq.enable_sea(long_mask)
        warmL = timed_forward(long_ids, long_am)
        steadyL = [timed_forward(long_ids, long_am) for _ in range(3)]
        rep["timing"]["T384"] = {"warmup_ms": round(warmL, 2),
                                  "steady_mean_ms": round(sum(steadyL) / len(steadyL), 2),
                                  "steady_runs_ms": [round(x, 2) for x in steadyL]}
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            sq.forward(long_ids, long_am)
            torch.cuda.synchronize()
            rep["memory"]["T384_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
            rep["memory"]["delta_vs_T39_mb"] = round(
                rep["memory"]["T384_peak_mb"] - rep["memory"]["T39_peak_mb"], 1)
        rep["memory"]["limit_mb"] = 3072
        rep["memory"]["under_3gb"] = (rep["memory"].get("T384_peak_mb", 0) < 3072)
        rep["memory"]["T384_tokens"] = int(long_ids.shape[1])

    rep["counts"] = {"model_instances": 1, "sea_forwards_in_layerA": rep["layerA"]["sea_calls"]}
    rep["pass"] = (rep["layerA"]["pass"] and rep["layerB"]["pass"]
                   and rep["flags"]["no_state_leak"])
    rep["memory_flag"] = {
        "T384_under_3gb": rep["memory"].get("under_3gb", False),
        "action_if_over": "re-evaluate T / batch strategy before P2 training",
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: rep[k] for k in ("dtype", "layerA", "layerB", "flags", "timing", "memory")},
                     ensure_ascii=False, indent=2)[:4000])
    print("pass:", rep["pass"], "->", out_path)


if __name__ == "__main__":
    main()
