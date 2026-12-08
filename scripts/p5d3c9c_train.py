"""P5d3c9c: 1:1 interleaved mixed training (simple_train + arith_train), 4800 steps.

- LR 2e-4 (P5d3c9 was 5e-4; lowered 2.5x) with 10% linear warmup (480 steps).
- Sampling: strict interleave simple/arith per step; the ratio can switch to 2:1 by breaker.
- Monitors every 50 steps: loss_simple, loss_arith (means over the window), teacher-forced
  dev accuracy on 30 items of each dev set, S8 slot-cos, A_r entropy.
- Breakers (never both at once):
    arith_dev < 8% at two consecutive probes  -> LR x0.5
    simple_dev > 95% and arith_dev < 10%      -> sampling 2:1 (simple:arith)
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
DATA_SIMPLE = os.environ.get("SEACOT_DATA") or os.path.join(ROOT, "runs")
DATA_ARITH = os.path.join(ROOT, "data")
K = 4
LR = 2e-4
WARMUP = 480
ENT_TARGET = 1.95
LAMBDA_WRITE = 0.5
WRITE_THR = 0.3
LAMBDA_DEP = 0.1
AR_ENT_FLOOR = 0.5
LAMBDA_AR_ENT = 0.1
LAMBDA_STATE = 0.1
QUEUE_N = 16
DROP_SCHEDULE = ((1000, 0.0), (2000, 0.1), (3000, 0.2), (10 ** 9, 0.3))
RANK_TOP_K = 5


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def encode(tok, item):
    text = tok.apply_chat_template([{"role": "user", "content": item["prompt"]}],
                                   tokenize=False, add_generation_prompt=True)
    p = tok(text, add_special_tokens=False).input_ids
    a = tok(item["answer"], add_special_tokens=False).input_ids + [tok.eos_token_id]
    return p, a


def att_ent(A):
    A = A.double()
    return (-(A.clamp_min(1e-30).log()) * A).sum(-1).mean()


def slot_cos_t(S):
    v = S[0].float()
    v = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
    C = v @ v.T
    n = C.shape[0]
    off = [C[i, j] for i in range(n) for j in range(i + 1)]
    return float(torch.stack(off).mean())


def l_rank(w, k=RANK_TOP_K):
    s = torch.linalg.svdvals(w.float())
    s1 = s[0].clamp_min(1e-12)
    return -torch.log((s[1:k] / s1).clamp_min(1e-3)).sum()


def l_write_multi(states, queue, thr=WRITE_THR):
    if not queue:
        return None, None
    tot, viol, cnt = 0.0, 0.0, 0
    for k in range(len(states)):
        M = torch.stack([q[k] for q in queue] + [states[k][0].float()])
        Mn = M / (M.norm(dim=-1, keepdim=True) + 1e-12)
        n = Mn.shape[0]
        eye = torch.eye(n, dtype=torch.bool, device=Mn.device)
        for i in range(Mn.shape[1]):
            C = Mn[:, i, :] @ Mn[:, i, :].T
            c = C[~eye]
            tot = tot + torch.clamp(c - thr, min=0.0).pow(2).mean()
            viol = viol + float((c > thr).float().sum())
            cnt += int(c.numel())
    return tot / len(states), viol / max(1, cnt)


def tf_acc(sq, tok, items, n):
    """Teacher-forced exact-match accuracy on n items (argmax at answer tokens)."""
    ok = 0
    with torch.no_grad():
        for it in items[:n]:
            p, a = encode(tok, it)
            ids = torch.tensor([p + a], device=sq.device)
            labels = torch.tensor([[-100] * len(p) + a], device=sq.device)
            pm = torch.zeros_like(ids, dtype=torch.bool)
            pm[:, :len(p)] = True
            sq.enable_sea(pm)
            out = sq.forward(ids)
            sq.disable_sea()
            pred = out.logits[0, len(p) - 1:len(p) - 1 + len(a)].argmax(-1)
            ok += int(bool((pred == torch.tensor(a, device=pred.device)).all()))
    return ok / min(n, len(items))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4800)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--proxy-n", type=int, default=30)
    ap.add_argument("--ratio", type=float, default=1.0, help="simple:arith = ratio:1")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--out-tag", default="p5d3c9c")
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    steps = min(args.steps, args.max_steps) if args.max_steps else args.steps

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    simple = load_jsonl(os.path.join(DATA_SIMPLE, "simple_train.jsonl"))
    arith = load_jsonl(os.path.join(DATA_ARITH, "train.jsonl"))
    simple_dev = load_jsonl(os.path.join(DATA_SIMPLE, "simple_dev.jsonl"))
    arith_dev = load_jsonl(os.path.join(DATA_ARITH, "dev.jsonl"))
    print("mixed: simple %d + arith %d | ratio %.0f:1 | lr %.1e warmup %d | steps %d"
          % (len(simple), len(arith), args.ratio, args.lr, args.warmup, steps), flush=True)

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", insert_layer=12, K=K,
                 local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3c6_clean.pt"), map_location="cuda",
                    weights_only=False)
    sq.sea.enable_state_readout(len(tok))
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg0 = ck.get("config", {})
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sea = sq.sea
    sea.qk_norm = True
    sea.use_s0_norm = True
    sea.readout_token = False
    sea.readout_mix = True
    sea.readout_stateq = False
    sea.readout_normR = True
    sea.r_center = True
    sea.use_state_readout = True
    sea.state_inject = False
    sea.use_pool_q = False
    sea.ar_temp_learnable = True
    sea.beta_override = 0.0
    sea.eval()
    sea.h_calib = 1.0
    sea.h_dropout_p = 0.0
    HID = int(sq.model.config.hidden_size)

    params = sq.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        return args.lr

    sched = []                      # 0 = simple, 1 = arith
    si = ai = 0
    n_simple = max(1, int(round(args.ratio)))
    while len(sched) < steps:
        for _ in range(n_simple):
            sched.append(0)
        sched.append(1)
    random.Random(7).shuffle(sched)

    queue, r_q = [], []
    logf = open(os.path.join(RUNS, "train_%s.jsonl" % args.out_tag), "w", encoding="utf-8")
    traj = []
    t0 = time.time()
    win = {"s": [], "a": []}
    lr_now = args.lr
    low_arith_streak = 0
    ratio_switched = False
    lr_cut = False
    for step in range(steps):
        kind = sched[step]
        it = simple[si % len(simple)] if kind == 0 else arith[ai % len(arith)]
        if kind == 0:
            si += 1
        else:
            ai += 1
        p, a = encode(tok, it)
        ids = torch.tensor([p + a], device=sq.device)
        labels = torch.tensor([[-100] * len(p) + a], device=sq.device)
        pm = torch.zeros_like(ids, dtype=torch.bool)
        pm[:, :len(p)] = True
        drop_p = next(dp for lim, dp in DROP_SCHEDULE if step < lim)
        sea.h_dropout_p = drop_p
        sea.h_calib = 1.0
        sq.capture_hidden = True
        sq.enable_sea(pm)
        out = sq.forward(ids, labels=labels)
        H = sq.captured_H
        sq.captured_H = None
        sq.capture_hidden = False
        Hf = H.float()
        R_state = sea.last_R_state
        ce = out.loss
        mask = labels[0] != -100
        logits_s = sea.w_lm_state(R_state)[0]
        tgt = labels[0][mask]
        l_state = F.cross_entropy(logits_s.unsqueeze(0).expand(tgt.numel(), -1), tgt)
        Hent = -(torch.stack(sq.last_E_grad).clamp_min(1e-30).log()
                 * torch.stack(sq.last_E_grad)).sum(-1).mean()
        l_ent = 0.5 * (Hent - ENT_TARGET) ** 2
        v = sq.last_S[0].float()
        vn = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
        C = vn @ vn.T
        nS = C.shape[0]
        l_div = torch.stack([C[i, j] for i in range(nS) for j in range(i + 1)]).mean()
        A_r = sea.last_A_r
        h_ar = att_ent(A_r)
        l_ar = torch.clamp(AR_ENT_FLOOR - h_ar, min=0.0)
        S0 = sea.write_state(Hf, pm)
        _, _, st5 = sea._recur(S0, collect_states=True)
        lw_raw, lw_viol = l_write_multi(st5, queue)
        r_bar = sea.last_R_centered[0].float().mean(dim=0)
        loss = ce + l_ent + 0.1 * l_div
        loss = loss + 0.05 * (l_rank(sea.wv_r.weight) + l_rank(sea.wo_r.weight))
        loss = loss + LAMBDA_AR_ENT * l_ar + LAMBDA_STATE * l_state
        if lw_raw is not None:
            loss = loss + LAMBDA_WRITE * lw_raw
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for g in opt.param_groups:
            g["lr"] = lr_at(step) if not lr_cut else lr_now
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            sea.wq_r_mix.weight[:, HID:].zero_()
        queue.append([s.detach()[0] for s in st5])
        if len(queue) > QUEUE_N:
            queue.pop(0)
        r_q.append(r_bar.detach())
        if len(r_q) > QUEUE_N:
            r_q.pop(0)
        sq.last_E_grad = None
        sq.last_S = None
        win["s" if kind == 0 else "a"].append(float(ce.detach()))
        if (step + 1) % args.log_every == 0:
            sea.eval()
            with torch.no_grad():
                S0p = sea.write_state(Hf, pm)
                _, _, st8 = sea._recur(S0p, collect_states=True, n_steps=8)
                slot8 = slot_cos_t(st8[8])
            a_s = tf_acc(sq, tok, simple_dev, args.proxy_n)
            a_a = tf_acc(sq, tok, arith_dev, args.proxy_n)
            sea.train()
            rec = {"step": step + 1, "loss_simple": round(float(np.mean(win["s"])), 4)
                   if win["s"] else None,
                   "loss_arith": round(float(np.mean(win["a"])), 4) if win["a"] else None,
                   "simple_dev": a_s, "arith_dev": a_a,
                   "s8_slot_cos": round(slot8, 4),
                   "A_r_entropy": round(float(att_ent(sea.last_A_r)), 4),
                   "lr": round(float(opt.param_groups[0]["lr"]), 7),
                   "ratio": args.ratio, "ratio_switched": ratio_switched,
                   "elapsed_s": round(time.time() - t0, 1)}
            win = {"s": [], "a": []}
            logf.write(json.dumps(rec, ensure_ascii=False) + "\n"); logf.flush()
            traj.append(rec)
            print("step %d Ls %.3f La %.3f | simple %.2f arith %.2f | lr %.1e | %.0fs"
                  % (step + 1, rec["loss_simple"] or 0, rec["loss_arith"] or 0,
                     a_s, a_a, rec["lr"], rec["elapsed_s"]), flush=True)
            # breakers (only after warmup + 200 steps, otherwise "not learned yet" trips them)
            if step + 1 >= args.warmup + 200:
                if a_a < 0.08:
                    low_arith_streak += 1
                else:
                    low_arith_streak = 0
                if (not ratio_switched) and a_s > 0.95 and a_a < 0.10:
                    ratio_switched = True
                    args.ratio = 2.0
                    n_simple = 2
                    sched2 = []
                    while len(sched2) < steps - step - 1:
                        for _ in range(2):
                            sched2.append(0)
                        sched2.append(1)
                    sched = sched[:step + 1] + sched2
                    print("  [breaker] ratio -> 2:1 (simple:arith)", flush=True)
                elif low_arith_streak >= 2 and not lr_cut and not ratio_switched:
                    lr_cut = True
                    lr_now = float(opt.param_groups[0]["lr"]) * 0.5
                    print("  [breaker] LR x0.5 -> %.2e" % lr_now, flush=True)

    ckpt_path = os.path.join(RUNS, "ckpt_%s.pt" % args.out_tag)
    torch.save({"sea": sea.state_dict(), "config": {
        "write_mode": "token_soft", "update_mode": "p5c1", "use_rmsnorm": True,
        "qk_norm": True, "use_s0_norm": True, "readout_token": False, "readout_mix": True,
        "readout_stateq": False, "readout_normR": True, "K": K, "insert_layer": 12,
        "h_target": ENT_TARGET, "h_calib_eval": 1.0,
        "s_pool_init": float(sea.s_pool.detach()),
        "s_R_init": float(cfg0.get("s_R_init", 0.0) or 0.0),
        "use_state_readout": True, "state_inject": False, "use_pool_q": False,
        "lambda_state": LAMBDA_STATE, "lr": args.lr, "warmup": args.warmup,
        "mix_ratio": args.ratio, "steps": steps, "seed": 0,
        "init": "ckpt_p5d3c6_clean.pt"}}, ckpt_path)
    json.dump({"checkpoint": ckpt_path, "steps": steps, "lr": args.lr,
               "warmup": args.warmup, "ratio_final": args.ratio,
               "lr_cut": lr_cut, "ratio_switched": ratio_switched,
               "elapsed_s": round(time.time() - t0, 1), "trajectory": traj},
              open(os.path.join(RUNS, "%s_train_summary.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    logf.close()
    print("done: %s | lr_cut=%s ratio_switched=%s" % (ckpt_path, lr_cut, ratio_switched),
          flush=True)


if __name__ == "__main__":
    main()
