"""P2 training: frozen Qwen2.5-0.5B + trainable sea block + distill projection.

Two runs, same data/scale:
  --run main     : lambda_d 1.0 (first 20% steps) -> linear to 0.2
  --run lambda0  : lambda_d = 0 (ablation)
Teacher forward is no_grad, H_T detached to CPU, precomputed once (backbone frozen => deterministic).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
MAX_LEN = 384
INSERT_LAYER = 12
K = 4


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def encode(tok, item):
    msgs = [{"role": "user", "content": item["prompt"]}]
    p_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p = tok(p_text, add_special_tokens=False).input_ids
    c = tok(item["cot"], add_special_tokens=False).input_ids
    a = tok(item["answer"], add_special_tokens=False).input_ids + [tok.eos_token_id]
    return p, c, a


def build_teacher_cache(sq, tok, items, cache_path, data_sha):
    if os.path.exists(cache_path):
        blob = torch.load(cache_path, map_location="cpu")
        if blob.get("data_sha") == data_sha and blob["H"].shape[0] == len(items):
            return blob["H"]
    H = []
    t0 = time.time()
    sq.disable_sea()
    sq.capture_hidden = True
    with torch.no_grad():
        for i, it in enumerate(items):
            p, c, a = encode(tok, it)
            ids = torch.tensor([p + c + a], device=sq.device)
            sq.forward(ids, attention_mask=torch.ones_like(ids))
            idx = len(p) + len(c) - 1
            H.append(sq.captured_H[0, idx].detach().float().cpu())
            if (i + 1) % 400 == 0:
                print("teacher cache %d/%d %.1fs" % (i + 1, len(items), time.time() - t0), flush=True)
    sq.capture_hidden = False
    sq.captured_H = None
    H = torch.stack(H)
    torch.save({"H": H, "data_sha": data_sha}, cache_path)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["main", "lambda0"], required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    os.makedirs(RUNS, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)

    train = load_jsonl(os.path.join(DATA, "train.jsonl"))
    data_sha = json.load(open(os.path.join(DATA, "manifest.json"), encoding="utf-8"))["splits"]["train"]["sha256"]

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", insert_layer=INSERT_LAYER,
                 n_slots=8, d_slot=128, K=K, local_files_only=True)
    sq.install_hook()
    proj = torch.nn.Linear(sq.d_model, sq.d_model).to("cuda")
    with torch.no_grad():
        proj.weight.copy_(torch.eye(sq.d_model))
        proj.bias.zero_()

    H_cache = build_teacher_cache(sq, tok, train, os.path.join(RUNS, "teacher_cache.pt"), data_sha)

    params = list(sq.trainable_parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    total_steps = len(train) * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    log_path = os.path.join(RUNS, "train_%s.jsonl" % args.run)
    logf = open(log_path, "w", encoding="utf-8")
    t_start = time.time()
    step = 0
    stop = False
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.Random(1000 + epoch).shuffle(order)
        # epoch-start flag leak check on one sample
        it = train[order[0]]
        p, c, a = encode(tok, it)
        ids = torch.tensor([p + a], device=sq.device)
        pm = torch.zeros_like(ids, dtype=torch.bool)
        pm[:, :len(p)] = True
        outs = []
        counts = []
        with torch.no_grad():
            for flag in (False, True, False, True):
                if flag:
                    sq.enable_sea(pm)
                else:
                    sq.disable_sea()
                sq.reset_counters()
                outs.append(sq.forward(ids).logits.clone())
                counts.append(dict(sq.counters))
        leak = {
            "epoch": epoch,
            "counters": counts,
            "F_eq": bool(torch.equal(outs[0], outs[2])),
            "T_eq": bool(torch.equal(outs[1], outs[3])),
        }
        logf.write(json.dumps({"type": "epoch_flag_check", **leak}, ensure_ascii=False) + "\n")
        print("epoch", epoch, "flag check", leak, flush=True)

        for si in order:
            if step >= total_steps:
                stop = True
                break
            it = train[si]
            p, c, a = encode(tok, it)
            s_ids = torch.tensor([p + a], device=sq.device)
            labels = torch.tensor([[-100] * len(p) + a], device=sq.device)
            pm = torch.zeros_like(s_ids, dtype=torch.bool)
            pm[:, :len(p)] = True

            if args.run == "main":
                frac = step / max(1, total_steps)
                lam = 1.0 if frac < 0.2 else 1.0 - 0.8 * (frac - 0.2) / 0.8
            else:
                lam = 0.0

            sq.enable_sea(pm)
            out = sq.forward(s_ids, labels=labels)
            ce = out.loss
            r = sq.last_R[0, len(p) - 1]
            dist = F.mse_loss(proj(r.float()), H_cache[si].to(r.device))
            loss = ce + lam * dist
            loss.backward()
            gnorm = 0.0
            for prm in sq.trainable_parameters():
                if prm.grad is not None:
                    gnorm += float(prm.grad.detach().norm() ** 2)
            gnorm = gnorm ** 0.5
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sq.last_R = None

            step += 1
            if step % args.log_every == 0 or step == 1:
                ent = None
                if sq.last_E:
                    ps = torch.stack([e[0].double() for e in sq.last_E])  # [K,N,N]
                    ent = float((-(ps.clamp_min(1e-30).log() * ps).sum(-1)).mean())
                rec = {
                    "type": "step", "run": args.run, "epoch": epoch, "step": step,
                    "lambda_d": lam,
                    "alpha_r": float(sq.sea.alpha_r.detach()),
                    "gate": sq.sea.gate_value(),
                    "wo_r_norm": float(sq.sea.wo_r.weight.detach().norm()),
                    "sea_grad_norm": gnorm,
                    "E_entropy": ent,
                    "E_entropy_baseline": 2.0768,
                    "entropy_alarm": bool(ent is not None and ent < 1.87),
                    "ce": float(ce.detach()), "distill": float(dist.detach()),
                    "stop_loss": 0.0, "lr": args.lr,
                    "elapsed_s": round(time.time() - t_start, 1),
                }
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                logf.flush()
                if step % (args.log_every * 4) == 0:
                    print("step %d ce %.4f distill %.5f lam %.3f ent %s gate %.6f wo %.3f"
                          % (step, rec["ce"], rec["distill"], lam,
                             "%.4f" % ent if ent else "na", rec["gate"], rec["wo_r_norm"]),
                          flush=True)
        if stop:
            break

    ckpt = os.path.join(RUNS, "ckpt_%s.pt" % args.run)
    torch.save({"sea": sq.sea.state_dict(), "proj": proj.state_dict(),
                "config": {"insert_layer": INSERT_LAYER, "K": K, "n_slots": 8,
                           "d_slot": 128, "run": args.run}}, ckpt)
    summary = {
        "run": args.run, "steps": step, "epochs": args.epochs, "lr": args.lr,
        "train_n": len(train), "total_steps_planned": total_steps,
        "elapsed_s": round(time.time() - t_start, 1), "checkpoint": ckpt,
        "log": log_path, "max_len": MAX_LEN,
    }
    with open(os.path.join(RUNS, "train_%s_summary.json" % args.run), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logf.close()
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
