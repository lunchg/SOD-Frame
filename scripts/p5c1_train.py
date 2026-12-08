"""P5c1 training: token_soft write + slot-specific QKV + RMSNorm + multiplicative identity,
bidirectional entropy band + slot-diversity loss. No rotation, no distill, no stop loss.

L = CE + 0.5*(H(E)-1.4)^2 + 0.1*L_div,  L_div = mean_{i!=j} cos(S_i, S_j) at S_K.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
K = 4
H_TARGET = 1.4


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def encode(tok, item):
    msgs = [{"role": "user", "content": item["prompt"]}]
    p_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p = tok(p_text, add_special_tokens=False).input_ids
    a = tok(item["answer"], add_special_tokens=False).input_ids + [tok.eos_token_id]
    return p, a


def entropy(E_list):
    ps = torch.stack(E_list)
    return -(ps.clamp_min(1e-30).log() * ps).sum(-1).mean()


def slot_div(S):
    v = S[0].float()
    v = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
    C = v @ v.T
    n = C.shape[0]
    off = [C[i, j] for i in range(n) for j in range(i + 1, n)]
    return torch.stack(off).mean()


def param_cos(w):
    """w: [N,D,E] -> (mean off-diagonal cosine, 8x8 matrix as numpy)."""
    M = w.detach().float().reshape(w.shape[0], -1)
    M = M / (M.norm(dim=-1, keepdim=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    off = [C[i, j] for i in range(n) for j in range(i + 1, n)]
    return float(torch.stack(off).mean()), C.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--snap-every", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    os.makedirs(RUNS, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    train = load_jsonl(os.path.join(DATA, "train.jsonl"))

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", insert_layer=12, K=K,
                 local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p2b.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sq.set_rot(False)
    params = sq.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    total = len(train) * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    log_path = os.path.join(RUNS, "train_p5c1.jsonl")
    logf = open(log_path, "w", encoding="utf-8")
    wq_snaps, e_snaps = [], []
    t0 = time.time()
    step = 0
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.Random(1000 + epoch).shuffle(order)
        for si in order:
            if step >= total:
                break
            it = train[si]
            p, a = encode(tok, it)
            ids = torch.tensor([p + a], device=sq.device)
            labels = torch.tensor([[-100] * len(p) + a], device=sq.device)
            pm = torch.zeros_like(ids, dtype=torch.bool)
            pm[:, :len(p)] = True

            sq.enable_sea(pm)
            out = sq.forward(ids, labels=labels)
            ce = out.loss
            H = entropy(sq.last_E_grad)
            l_ent = 0.5 * (H - H_TARGET) ** 2
            l_div = slot_div(sq.last_S)
            loss = ce + l_ent + 0.1 * l_div
            loss.backward()
            gnorm = 0.0
            for prm in params:
                if prm.grad is not None:
                    gnorm += float(prm.grad.detach().norm() ** 2)
            gnorm = gnorm ** 0.5
            e_snap = (sq.last_E[0][0].detach().cpu().numpy()
                      if (step + 1) % args.snap_every == 0 else None)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sq.last_E_grad = None
            sq.last_S = None
            step += 1

            if step % args.log_every == 0 or step == 1:
                wq_mean, wq_mat = param_cos(sq.sea.wq_slot)
                wk_mean, _ = param_cos(sq.sea.wk_slot)
                wv_mean, _ = param_cos(sq.sea.wv_slot)
                rec = {
                    "type": "step", "step": step, "epoch": epoch,
                    "ce": float(ce.detach()), "H_E": float(H.detach()),
                    "L_ent": float(l_ent.detach()), "L_div": float(l_div.detach()),
                    "slot_cos_SK": float(l_div.detach()),
                    "wq_cos_mean": wq_mean, "wk_cos_mean": wk_mean, "wv_cos_mean": wv_mean,
                    "gate": sq.sea.gate_value(),
                    "wo_r_norm": float(sq.sea.wo_r.weight.detach().norm()),
                    "sea_grad_norm": gnorm,
                    "elapsed_s": round(time.time() - t0, 1),
                }
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                logf.flush()
                if step % (args.log_every * 4) == 0:
                    print("step %d ce %.4f H %.3f Lent %.4f div %.4f wq %.3f slot %.3f"
                          % (step, rec["ce"], rec["H_E"], rec["L_ent"], rec["L_div"],
                             rec["wq_cos_mean"], rec["slot_cos_SK"]), flush=True)
            if step % args.snap_every == 0:
                _, wq_mat = param_cos(sq.sea.wq_slot)
                wq_snaps.append(wq_mat)
                e_snaps.append(e_snap)

    ckpt = os.path.join(RUNS, "ckpt_p5c1.pt")
    torch.save({"sea": sq.sea.state_dict(),
                "config": {"write_mode": "token_soft", "update_mode": "p5c1",
                           "use_rmsnorm": True, "K": K, "insert_layer": 12,
                           "h_target": H_TARGET}}, ckpt)
    _, wq_final = param_cos(sq.sea.wq_slot)
    np.save(os.path.join(RUNS, "p5c1_wq_cos_matrix.npy"), wq_final)
    last_e = next((x for x in reversed(e_snaps) if x is not None), None)
    if last_e is not None:
        np.save(os.path.join(RUNS, "p5c1_e_matrix_snapshot.npy"), last_e)
    summary = {"steps": step, "epochs": args.epochs, "lr": args.lr,
               "elapsed_s": round(time.time() - t0, 1), "checkpoint": ckpt,
               "wq_cos_final_mean": float((wq_final.sum() - 8) / 56),
               "wq_snapshots": len(wq_snaps), "e_snapshots": len(e_snaps)}
    json.dump(summary, open(os.path.join(RUNS, "train_p5c1_summary.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
    logf.close()
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
