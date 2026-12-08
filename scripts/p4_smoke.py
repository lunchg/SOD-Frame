"""P4 forward smoke: rotation-block init equivalence, rotation numerics, A/B forward cost.

Inference only. No training, no evaluation. Run once per dtype:
    python scripts/p4_smoke.py --dtype bf16
    python scripts/p4_smoke.py --dtype fp32
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402
from seacot.rot_block import rotate_planes  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
T = 384


def build_long_ids(tok, target=T):
    base = ("请一步一步计算下面这道题，并把最终答案写在最后。"
            "小明有若干个苹果，先得到一些，又送出一些，再得到一些，请问最后有多少个？")
    ids = tok(base, return_tensors="pt", add_special_tokens=False).input_ids
    while ids.shape[1] < target:
        ids = torch.cat([ids, ids], dim=1)
    return ids[:, :target]


def timed(sq, ids, reps=3):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    sq.forward(ids, attention_mask=torch.ones_like(ids))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    warm = (time.perf_counter() - t) * 1000
    steady = []
    for _ in range(reps):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        sq.forward(ids, attention_mask=torch.ones_like(ids))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        steady.append((time.perf_counter() - t) * 1000)
    return round(warm, 2), round(sum(steady) / len(steady), 2)


def peak_mb(fn):
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = ap.parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    torch.manual_seed(0)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    sq = SeaQwen(SNAP, dtype=dtype, device="cuda", insert_layer=12, K=4,
                 local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p2b.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    sq.sea.eval()
    ids = build_long_ids(tok).to("cuda")
    pm = torch.ones_like(ids, dtype=torch.bool)
    rep = {"generated": "2026-11-29 (Asia/Shanghai) P4", "dtype": args.dtype,
           "T": int(ids.shape[1]), "k": 4, "n_slots": 8, "d_slot": 128}

    # 1) init equivalence: use_rot False vs True (lambda=0, W=0)
    sq.set_rot(False)
    sq.enable_sea(pm)
    with torch.no_grad():
        base = sq.forward(ids, attention_mask=torch.ones_like(ids)).logits.clone()
    sq.set_rot(True, "A")
    with torch.no_grad():
        rot = sq.forward(ids, attention_mask=torch.ones_like(ids)).logits.clone()
    dA = (base.float() - rot.float()).abs().max().item()
    sq.set_rot(True, "B")
    with torch.no_grad():
        rotB = sq.forward(ids, attention_mask=torch.ones_like(ids)).logits.clone()
    dB = (base.float() - rotB.float()).abs().max().item()
    lam = float(sq.sea.rot.lambda_rot.detach())
    rep["init_equivalence"] = {
        "lambda_rot": lam,
        "w_theta_norm": float(sq.sea.rot.w_theta.weight.detach().norm()),
        "variantA_max_abs_diff": dA, "variantA_exact": bool(torch.equal(base, rot)),
        "variantB_max_abs_diff": dB, "variantB_exact": bool(torch.equal(base, rotB)),
        "threshold": 1e-2 if args.dtype == "bf16" else 1e-4,
        "pass": dA < (1e-2 if args.dtype == "bf16" else 1e-4)
                and dB < (1e-2 if args.dtype == "bf16" else 1e-4),
    }

    # 2) rotation numerics on a standalone batch (fp32 path)
    x = torch.randn(8, 128, device="cuda", dtype=torch.float32)
    theta = (torch.rand(8, 64, device="cuda", dtype=torch.float32) - 0.5) * 2.0
    y = rotate_planes(x, theta)
    pairs_x = x.reshape(8, 64, 2)
    pairs_y = y.reshape(8, 64, 2)
    norm_x = (pairs_x ** 2).sum(-1).sqrt()
    norm_y = (pairs_y ** 2).sum(-1).sqrt()
    norm_err = (norm_x - norm_y).abs().max().item()
    # atan2 wraps at +-pi; compare angle differences modulo 2*pi
    ang = (torch.atan2(pairs_y[..., 1], pairs_y[..., 0])
           - torch.atan2(pairs_x[..., 1], pairs_x[..., 0]) - theta)
    angle_err = ((ang + math.pi) % (2 * math.pi) - math.pi).abs().max().item()
    planes = []
    for i in range(10):
        j = i * 6
        planes.append({
            "slot": i % 8, "plane": j,
            "theta": round(float(theta[i % 8, j]), 6),
            "before": [round(float(v), 6) for v in x[i % 8, 2 * j:2 * j + 2]],
            "after": [round(float(v), 6) for v in y[i % 8, 2 * j:2 * j + 2]],
        })
    sq.set_rot(True, "A")
    with torch.no_grad():
        sq.sea.rot.lambda_rot.fill_(1.0)
        torch.nn.init.normal_(sq.sea.rot.w_theta.weight, std=0.01)
        sq.forward(ids, attention_mask=torch.ones_like(ids))
        theta_live = None
    rep["rotation_numerics"] = {
        "norm_preservation_max_err": norm_err,
        "angle_error_max": angle_err,
        "threshold": 1e-5,
        "pass": norm_err < 1e-5 and angle_err < 1e-5,
        "planes": planes,
        "mode": "standalone rotate_planes, fp32",
    }

    # 3) A/B forward cost (rot active, lambda=1)
    def run(variant):
        sq.set_rot(True, variant)
        sq.enable_sea(pm)
        mem = peak_mb(lambda: sq.forward(ids, attention_mask=torch.ones_like(ids)))
        warm, steady = timed(sq, ids)
        with torch.no_grad():
            out = sq.forward(ids, attention_mask=torch.ones_like(ids))
        return {"logits_shape": list(out.logits.shape),
                "logits_dtype": str(out.logits.dtype).replace("torch.", ""),
                "finite": bool(torch.isfinite(out.logits.float()).all()),
                "peak_mem_mb": mem, "warmup_ms": warm, "steady_ms": steady}

    sq.set_rot(False)
    sq.enable_sea(pm)
    base_cost = {"logits_shape": list(sq.forward(ids, attention_mask=torch.ones_like(ids)).logits.shape),
                 "peak_mem_mb": peak_mb(lambda: sq.forward(ids, attention_mask=torch.ones_like(ids)))}
    base_cost["warmup_ms"], base_cost["steady_ms"] = timed(sq, ids)
    rep["forward_cost"] = {"no_rot": base_cost,
                           "variantA": run("A"),
                           "variantB": run("B")}
    path = os.path.join(RUNS, "p4_forward_smoke_%s.json" % args.dtype)
    json.dump(rep, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2)[:3500])


if __name__ == "__main__":
    main()
