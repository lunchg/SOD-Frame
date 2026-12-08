"""P2b: answer supervision + one-sided E-entropy regularizer. No distillation, no teacher pass.

L = CE(answer) + lam_ent * max(0, H_min - H(E))
H(E) = mean over K steps and rows of -sum E log E, per batch (B=1).
Same data / T=384 / B=1 / 4800 steps / seed as P2 for comparability.
"""
from __future__ import annotations

import argparse
import json
import os
import random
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
H_MIN = 1.4
INSERT_LAYER = 12
K = 4


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def encode(tok, item):
    msgs = [{"role": "user", "content": item["prompt"]}]
    p_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p = tok(p_text, add_special_tokens=False).input_ids
    a = tok(item["answer"], add_special_tokens=False).input_ids + [tok.eos_token_id]
    return p, a


def entropy_of(E_list):
    ps = torch.stack(E_list)                       # [K,1,N,N]
    ent = -(ps.clamp_min(1e-30).log() * ps).sum(-1)  # [K,1,N]
    return ent.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lam-ent", type=float, default=0.5)
    ap.add_argument("--h-min", type=float, default=H_MIN)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--tag", default="p2b")
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    os.makedirs(RUNS, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    train = load_jsonl(os.path.join(DATA, "train.jsonl"))

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", insert_layer=INSERT_LAYER,
                 n_slots=8, d_slot=128, K=K, local_files_only=True)
    sq.install_hook()
    params = sq.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    total_steps = len(train) * args.epochs
    log_path = os.path.join(RUNS, "train_%s.jsonl" % args.tag)
    logf = open(log_path, "w", encoding="utf-8")
    t_start = time.time()
    step = 0
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.Random(1000 + epoch).shuffle(order)
        # epoch-start flag leak check
        it = train[order[0]]
        p, a = encode(tok, it)
        ids = torch.tensor([p + a], device=sq.device)
        pm = torch.zeros_like(ids, dtype=torch.bool)
        pm[:, :len(p)] = True
        outs, counts = [], []
        with torch.no_grad():
            for flag in (False, True, False, True):
                if flag:
                    sq.enable_sea(pm)
                else:
                    sq.disable_sea()
                sq.reset_counters()
                outs.append(sq.forward(ids).logits.clone())
                counts.append(dict(sq.counters))
        logf.write(json.dumps({"type": "epoch_flag_check", "epoch": epoch,
                               "counters": counts,
                               "F_eq": bool(torch.equal(outs[0], outs[2])),
                               "T_eq": bool(torch.equal(outs[1], outs[3]))},
                              ensure_ascii=False) + "\n")
        print("epoch", epoch, "flag ok", flush=True)

        for si in order:
            it = train[si]
            p, a = encode(tok, it)
            ids = torch.tensor([p + a], device=sq.device)
            labels = torch.tensor([[-100] * len(p) + a], device=sq.device)
            pm = torch.zeros_like(ids, dtype=torch.bool)
            pm[:, :len(p)] = True

            sq.enable_sea(pm)
            out = sq.forward(ids, labels=labels)
            ce = out.loss
            H = entropy_of(sq.last_E_grad)
            l_ent = torch.clamp(args.h_min - H, min=0.0)
            loss = ce + args.lam_ent * l_ent
            loss.backward()
            gnorm = 0.0
            for prm in params:
                if prm.grad is not None:
                    gnorm += float(prm.grad.detach().norm() ** 2)
            gnorm = gnorm ** 0.5
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sq.last_E_grad = None
            step += 1
            if step % args.log_every == 0 or step == 1:
                rec = {
                    "type": "step", "run": args.tag, "epoch": epoch, "step": step,
                    "ce": float(ce.detach()), "H_E": float(H.detach()),
                    "L_ent_raw": float(l_ent.detach()),
                    "L_ent": float(args.lam_ent * l_ent.detach()),
                    "lam_ent": args.lam_ent,
                    "gate": sq.sea.gate_value(),
                    "wo_r_norm": float(sq.sea.wo_r.weight.detach().norm()),
                    "sea_grad_norm": gnorm,
                    "stop_loss": 0.0,
                    "elapsed_s": round(time.time() - t_start, 1),
                }
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                logf.flush()
                if step % (args.log_every * 4) == 0:
                    print("step %d ce %.4f H %.4f Lent %.4f gate %.6f wo %.2f"
                          % (step, rec["ce"], rec["H_E"], rec["L_ent"],
                             rec["gate"], rec["wo_r_norm"]), flush=True)
        if step >= total_steps:
            break

    ckpt = os.path.join(RUNS, "ckpt_%s.pt" % args.tag)
    torch.save({"sea": sq.sea.state_dict(),
                "config": {"insert_layer": INSERT_LAYER, "K": K, "n_slots": 8,
                           "d_slot": 128, "run": args.tag,
                           "lam_ent": args.lam_ent, "h_min": args.h_min}}, ckpt)
    summary = {"run": args.tag, "steps": step, "epochs": args.epochs, "lr": args.lr,
               "lam_ent": args.lam_ent, "h_min": args.h_min,
               "train_n": len(train), "elapsed_s": round(time.time() - t_start, 1),
               "checkpoint": ckpt, "log": log_path}
    json.dump(summary, open(os.path.join(RUNS, "train_%s_summary.json" % args.tag),
                            "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    logf.close()
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
