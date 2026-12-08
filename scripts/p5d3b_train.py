"""P5d3b training: mixed-query readout + progressive H dropout + write-consistency loss.

From ckpt_p5c1 (write params NOT frozen; the point is to test whether L_write stops the
collapse). Four changes vs P5c1:

1. Readout: Q = concat(H, RMSNorm(mean_pool(S_K)) * s_pool) @ W_q^r,
   W_q^r: (d_model + d_slot) -> d_slot.  (The spec writes "896+128 -> 896"; the query
   must live in d_slot=128 to attend over S's 128-dim keys, so the output dim is
   d_slot -- documented deviation.)
   s_pool init = mean||H||_2 / mean||RMSNorm(mean_pool(S_K))||_2 estimated on dev[:50]
   with the P5c1 ckpt, then a learnable scalar.  K/V still from S_K; residual
   H' = H + tanh(alpha_r) * R keeps H unscaled.
   W_q^r init: first d_model columns = ckpt's wq_r.weight, state columns = 0
   (so the model starts exactly at the P5c1 readout).
2. Progressive per-token H dropout on the concat-H component only (no rescaling):
   0% / 10% / 20% / 30% over 0-1000 / 1000-2000 / 2000-3000 / 3000+ steps.
3. Eval calibration (patch 2): eval mode multiplies the concat-H component by
   (1 - p_final) = 0.7; the residual H is untouched.
4. L_write = mean_{i!=j} cos(S0_i, S0_j), per-slot then averaged, lambda = 0.1,
   computed against a 16-sample memory queue (B=1).

Rest as P5c1: token_soft / slot QKV / RMSNorm / QK-Norm / multiplicative identity,
entropy band 1.95, L_div 0.1, B=1 T<=384 bf16, 4800 steps, seed 0, lr 5e-4, clip 1.0.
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

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
K = 4
ENT_TARGET = 1.95
LAMBDA_WRITE = 0.1
QUEUE_N = 16
DROP_SCHEDULE = ((1000, 0.0), (2000, 0.1), (3000, 0.2), (10 ** 9, 0.3))


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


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
    M = w.detach().float().reshape(w.shape[0], -1)
    M = M / (M.norm(dim=-1, keepdim=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    off = [C[i, j] for i in range(n) for j in range(i + 1, n)]
    return float(torch.stack(off).mean())


def flat_cos(states):
    M = np.stack([s.reshape(-1) for s in states])
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    return float((C.sum() - n) / (n * (n - 1)))


def slot_cos(states):
    A = np.stack(states)
    A = A / (np.linalg.norm(A, axis=2, keepdims=True) + 1e-12)
    n = A.shape[0]
    vals = []
    for i in range(A.shape[1]):
        C = A[:, i, :] @ A[:, i, :].T
        vals.append(float((C.sum() - n) / (n * (n - 1))))
    return float(np.mean(vals))


def rank_of(mat, frac=0.01):
    s = np.linalg.svd(mat, compute_uv=False)
    return int((s > frac * s[0]).sum()) if s[0] > 0 else 0


def l_write_loss(S0, queue):
    """Per-slot cross-sample pairwise cos, averaged over slots (anchor = S0 with grad)."""
    if not queue:
        return None
    M = torch.stack(list(queue) + [S0[0].float()])       # [n,8,128]
    Mn = M / (M.norm(dim=-1, keepdim=True) + 1e-12)
    n = Mn.shape[0]
    total = 0.0
    for i in range(Mn.shape[1]):
        C = Mn[:, i, :] @ Mn[:, i, :].T
        total = total + (C.sum() - n) / (n * (n - 1))
    return total / Mn.shape[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--ent-target", type=float, default=ENT_TARGET)
    ap.add_argument("--lambda-write", type=float, default=LAMBDA_WRITE)
    ap.add_argument("--mon-n", type=int, default=16)
    ap.add_argument("--s-init-n", type=int, default=50)
    ap.add_argument("--out-tag", default="p5d3b")
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    train = load_jsonl(os.path.join(DATA, "train.jsonl"))
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", insert_layer=12, K=K,
                 local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5c1.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sq.sea.qk_norm = True
    sq.sea.use_s0_norm = True
    sq.set_rot(False)

    # ---- s_pool init on dev[:s_init_n] (P5c1 write, gamma=1) ----
    h_norms, p_norms = [], []
    with torch.no_grad():
        for it in dev[:args.s_init_n]:
            p, a = encode(tok, it)
            ids = torch.tensor([p + a], device=sq.device)
            pm = torch.zeros_like(ids, dtype=torch.bool)
            pm[:, :len(p)] = True
            sq.disable_sea()
            sq.capture_hidden = True
            sq.forward(ids)
            H = sq.captured_H
            sq.capture_hidden = False
            sq.captured_H = None
            Hf = H.float()
            h_norms.append(float(Hf.norm(dim=-1).mean()))
            S0 = sq.sea.write_state(Hf, pm)
            S, _ = sq.sea._recur(S0)
            pooled = sq.sea.rmsnorm_pool(S.mean(dim=1))
            p_norms.append(float(pooled.norm(dim=-1).mean()))
    s_init = float(np.mean(h_norms) / (np.mean(p_norms) + 1e-12))
    print("s_pool_init = %.4f  (mean||H||=%.3f, mean||RMSNorm(pool)||=%.3f)"
          % (s_init, np.mean(h_norms), np.mean(p_norms)), flush=True)

    # ---- switch to the mixed-query readout, warm-started from wq_r ----
    sea = sq.sea
    sea.readout_mix = True
    with torch.no_grad():
        sea.wq_r_mix.weight.zero_()
        sea.wq_r_mix.weight[:, :sea.d_model] = sea.wq_r.weight
        sea.rmsnorm_pool.weight.fill_(1.0)
        sea.s_pool.fill_(s_init)
        sea.h_dropout_p = 0.0
        sea.h_calib = 1.0
    params = sq.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    print("mixed readout on; trainable tensors %d" % len(params), flush=True)

    # ---------------- monitor cache ----------------
    mon = []
    for it in dev[:args.mon_n]:
        p, a = encode(tok, it)
        ids = torch.tensor([p + a], device=sq.device)
        pm = torch.zeros_like(ids, dtype=torch.bool)
        pm[:, :len(p)] = True
        sq.disable_sea()
        sq.capture_hidden = True
        with torch.no_grad():
            sq.forward(ids)
        H = sq.captured_H
        sq.captured_H = None
        sq.capture_hidden = False
        mon.append({"ids": ids, "pm": pm, "Hf": H.float(), "steps": int(it["steps"])})

    def state_probe():
        s0, s4, s8 = [], [], []
        ranks = []
        with torch.no_grad():
            for m in mon:
                S0 = sq.sea.write_state(m["Hf"], m["pm"])
                _, _, states = sq.sea._recur(S0, collect_states=True)
                s0.append(states[0][0].float().cpu().numpy())
                s4.append(states[K][0].float().cpu().numpy())
                s8.append(states[K][0].float().cpu().numpy())
                ranks.append(rank_of(states[K][0].float().cpu().numpy()))
        return {"flat_cos": {"S0": round(flat_cos(s0), 5), "S4": round(flat_cos(s4), 5),
                             "S8": round(flat_cos(s8), 5)},
                "slot_cos_S0": round(slot_cos(s0), 5),
                "rank_S8_mean": round(float(np.mean(ranks)), 3)}

    queue = []
    total = len(train) * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    log_path = os.path.join(RUNS, "train_%s.jsonl" % args.out_tag)
    logf = open(log_path, "w", encoding="utf-8")
    records, scale_curve, sk_curve = [], [], []
    t0 = time.time()
    step = 0
    last = {}
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.Random(1000 + epoch).shuffle(order)
        for si in order:
            if step >= total:
                break
            p, a = encode(tok, train[si])
            ids = torch.tensor([p + a], device=sq.device)
            labels = torch.tensor([[-100] * len(p) + a], device=sq.device)
            pm = torch.zeros_like(ids, dtype=torch.bool)
            pm[:, :len(p)] = True
            drop_p = next(dp for lim, dp in DROP_SCHEDULE if step < lim)
            sq.sea.h_dropout_p = drop_p
            sq.sea.h_calib = 1.0
            sq.capture_hidden = True
            sq.enable_sea(pm)
            out = sq.forward(ids, labels=labels)
            H = sq.captured_H
            sq.captured_H = None
            sq.capture_hidden = False
            Hf = H.float()
            S_K = sq.last_S
            ce = out.loss
            Hent = entropy(sq.last_E_grad)
            l_ent = 0.5 * (Hent - args.ent_target) ** 2
            l_div = slot_div(sq.last_S)
            S0 = sq.sea.write_state(Hf, pm)          # fresh graph for L_write
            lw = l_write_loss(S0, queue)
            loss = ce + l_ent + 0.1 * l_div
            if lw is not None:
                loss = loss + args.lambda_write * lw
            loss.backward()
            gnorm = sum(float(pr.grad.detach().norm() ** 2) for pr in params
                        if pr.grad is not None) ** 0.5
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            queue.append(S0.detach()[0])
            if len(queue) > QUEUE_N:
                queue.pop(0)
            sq.last_E_grad = None
            sq.last_S = None
            step += 1
            if step % args.log_every == 0 or step == 1:
                met = state_probe()
                with torch.no_grad():
                    skc = sq.sea.readout_mix_contribution(Hf, S_K.detach())
                    h_norm = float(Hf.norm(dim=-1).mean())
                    spool_norm = float((sq.sea.rmsnorm_pool(S_K.detach().mean(dim=1))
                                        * sq.sea.s_pool).norm(dim=-1).mean())
                rec = {"step": step, "epoch": epoch,
                       "ce": round(float(ce.detach()), 5),
                       "l_write": None if lw is None else round(float(lw.detach()), 5),
                       "H_E": round(float(Hent.detach()), 5),
                       "L_ent": round(float(l_ent.detach()), 5),
                       "L_div": round(float(l_div.detach()), 5),
                       "qk_gamma": round(float(sq.sea.qk_gamma.detach()), 5),
                       "wq_cos": round(param_cos(sq.sea.wq_slot), 5),
                       "s_pool": round(float(sq.sea.s_pool.detach()), 5),
                       "h_norm": round(h_norm, 4), "spool_norm": round(spool_norm, 4),
                       "h_dropout_p": drop_p, "sk_contrib": round(skc, 4),
                       "gate": round(sq.sea.gate_value(), 5),
                       "sea_grad_norm": round(gnorm, 5),
                       "elapsed_s": round(time.time() - t0, 1)}
                rec.update(met)
                records.append(rec)
                scale_curve.append({"step": step, "h_norm": h_norm,
                                    "spool_norm": spool_norm,
                                    "s_pool": float(sq.sea.s_pool.detach()),
                                    "h_dropout_p": drop_p})
                sk_curve.append({"step": step, "sk_contrib": skc})
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                logf.flush()
                print("step %d ce %.4f lw %.4f H %.3f s_pool %.3f hnorm %.2f spnorm %.2f "
                      "sk %.3f cos %.3f/%.3f/%.3f slot0 %.3f rank %s p %.2f"
                      % (step, rec["ce"], rec["l_write"] or 0.0, rec["H_E"],
                         rec["s_pool"], h_norm, spool_norm, skc, met["flat_cos"]["S0"],
                         met["flat_cos"]["S4"], met["flat_cos"]["S8"],
                         met["slot_cos_S0"], met["rank_S8_mean"], drop_p), flush=True)
                last = {"ce": rec["ce"], "l_write": rec["l_write"], "s_pool": rec["s_pool"],
                        "sk_contrib": skc}
            if step >= total:
                break
        if step >= total:
            break

    ckpt_path = os.path.join(RUNS, "ckpt_%s.pt" % args.out_tag)
    torch.save({"sea": sq.sea.state_dict(),
                "config": {"write_mode": "token_soft", "update_mode": "p5c1",
                           "use_rmsnorm": True, "qk_norm": True, "use_s0_norm": True,
                           "readout_mix": True, "K": K, "insert_layer": 12,
                           "h_target": args.ent_target, "s_pool_init": s_init,
                           "h_dropout_schedule": [[int(a), float(b)] for a, b in DROP_SCHEDULE
                                                  if a < 10 ** 8],
                           "h_calib_eval": 0.7, "lambda_write": args.lambda_write,
                           "queue_n": QUEUE_N, "steps": step, "seed": 0, "lr": args.lr,
                           "init": "ckpt_p5c1.pt"}}, ckpt_path)
    final = state_probe()
    json.dump({"steps": step, "elapsed_s": round(time.time() - t0, 1),
               "checkpoint": ckpt_path, "log": log_path, "s_pool_init": s_init,
               "ent_target": args.ent_target, "lambda_write": args.lambda_write,
               "queue_n": QUEUE_N, "drop_schedule": [[int(a), float(b)]
                                                      for a, b in DROP_SCHEDULE
                                                      if a < 10 ** 8],
               "final_metrics": final, "last": last,
               "scale_curve": scale_curve, "sk_curve": sk_curve},
              open(os.path.join(RUNS, "%s_scale_curves.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"definition": "||R(state-only query)|| / ||R(mixed query)|| per log point",
               "points": sk_curve},
              open(os.path.join(RUNS, "%s_sk_contribution.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    logf.close()
    print(json.dumps({"steps": step, "s_pool_init": s_init, "final": final, "last": last},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
