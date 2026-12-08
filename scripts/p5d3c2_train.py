"""P5d3c2 training: rank constraint on W_v^r / W_o + R-norm control, 4800 steps.

Starts from ckpt_p5c1 with the startup strategy from p5d3c2_startup_spectrum.json
(W_o top-1 0.9999 -> gentle W_o re-init + lambda_rank warmup 0.01->0.05 over 500 steps).

Five changes:
1. R = RMSNorm(R_raw) * s_R before injection; s_R init so ||tanh(a_r) R|| ~ 0.3 ||H||.
2. L_rank = -sum_{i=2..5} log(clamp(sigma_i/sigma_1, min=1e-3)) on W_v^r and W_o.
3. Eval calibration off (concat H x1.0).
4. Keep P5d3b: mixed query, progressive H dropout, L_write 0.1.
5. Rest as P5c1 (token_soft, slot QKV, RMSNorm, QK-Norm, multiplicative identity,
   B=1 T<=384 bf16, 4800 steps, seed 0, lr 5e-4, clip 1.0, entropy 1.95, L_div 0.1).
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
RANK_TOP_K = 5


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


def top1_share(w):
    s = torch.linalg.svdvals(w.detach().float())
    e = s ** 2
    return float(e[0] / e.sum()), [round(float(x), 5) for x in (e[:5] / e.sum())]


def l_rank(w, k=RANK_TOP_K):
    """-sum_{i=2..k} log(clamp(sigma_i/sigma_1, min=1e-3))"""
    s = torch.linalg.svdvals(w.float())
    s1 = s[0].clamp_min(1e-12)
    r = (s[1:k] / s1).clamp_min(1e-3)
    return -torch.log(r).sum()


def l_write_loss(S0, queue):
    if not queue:
        return None
    M = torch.stack(list(queue) + [S0[0].float()])
    Mn = M / (M.norm(dim=-1, keepdim=True) + 1e-12)
    n = Mn.shape[0]
    total = 0.0
    for i in range(Mn.shape[1]):
        C = Mn[:, i, :] @ Mn[:, i, :].T
        total = total + (C.sum() - n) / (n * (n - 1))
    return total / Mn.shape[1]


def reinit_wo(sea, factor=0.3):
    """Keep the top direction, lift sigma_2..5 to factor*sigma_1."""
    W = sea.wo_r.weight.detach().float()
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    S2 = S.clone()
    S2[1:5] = factor * S[0]
    W2 = (U * S2) @ Vh
    sea.wo_r.weight.data.copy_(W2.to(sea.wo_r.weight.dtype))
    return float(S[0]), [round(float(x), 3) for x in S2[:5]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lambda-rank", type=float, default=0.05)
    ap.add_argument("--lambda-rank-start", type=float, default=0.01)
    ap.add_argument("--rank-warmup", type=int, default=500)
    ap.add_argument("--lambda-write", type=float, default=LAMBDA_WRITE)
    ap.add_argument("--ent-target", type=float, default=ENT_TARGET)
    ap.add_argument("--s-init-n", type=int, default=50)
    ap.add_argument("--mon-n", type=int, default=16)
    ap.add_argument("--dev-n", type=int, default=50)
    ap.add_argument("--out-tag", default="p5d3c2")
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    train = load_jsonl(os.path.join(DATA, "train.jsonl"))
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))

    startup_path = os.path.join(RUNS, "p5d3c2_startup_spectrum.json")
    startup = json.load(open(startup_path, encoding="utf-8"))
    strat = startup["startup_strategy"]
    print("startup strategy:", json.dumps(strat, ensure_ascii=False), flush=True)

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", insert_layer=12, K=K,
                 local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5c1.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sq.sea.qk_norm = True
    sq.sea.use_s0_norm = True
    sq.set_rot(False)
    sea = sq.sea

    # ---- mixed readout warm start ----
    sea.readout_mix = True
    with torch.no_grad():
        sea.wq_r_mix.weight.zero_()
        sea.wq_r_mix.weight[:, :sea.d_model] = sea.wq_r.weight
        sea.rmsnorm_pool.weight.fill_(1.0)
    sea.h_calib = 1.0          # calibration OFF

    def dev50_acc():
        correct = 0
        for it in dev[:args.dev_n]:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
            sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
            gen = sq.generate_greedy(ids, max_new_tokens=24, eos_id=tok.eos_token_id,
                                     use_sea=True)
            sq.disable_sea()
            pred = tok.decode(gen[0], skip_special_tokens=True)
            import re
            n = lambda s: re.sub(r"\s+", "", s.strip().lower()).rstrip("。.!?；;，,")
            correct += int(n(pred) == n(it["answer"]))
        return correct / args.dev_n

    reinit_info = None
    if strat.get("reinit_W_o"):
        pre = dev50_acc()
        s1, s2 = reinit_wo(sea)
        post = dev50_acc()
        drop = pre - post
        if drop > 0.02 or post < 0.09 - 0.02:
            # revert
            sq.sea.load_state_dict(ck["sea"], strict=False)
            sea.readout_mix = True
            with torch.no_grad():
                sea.wq_r_mix.weight.zero_()
                sea.wq_r_mix.weight[:, :sea.d_model] = sea.wq_r.weight
            reinit_info = {"applied": False, "reverted": True, "pre_acc": pre, "post_acc": post,
                           "sigma1": s1, "sigma_after": s2}
        else:
            reinit_info = {"applied": True, "reverted": False, "pre_acc": pre, "post_acc": post,
                           "sigma1": s1, "sigma_after": s2}
        print("W_o re-init:", json.dumps(reinit_info), flush=True)

    # ---- s_pool init (P5d3b recipe) and s_R init ----
    h_norms, p_norms, h_all = [], [], []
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
            S0 = sea.write_state(Hf, pm)
            S, _ = sea._recur(S0)
            h_all.append(float(Hf.norm(dim=-1).mean()))
            p_norms.append(float(sea.rmsnorm_pool(S.mean(dim=1)).norm(dim=-1).mean()))
    s_pool_init = float(np.mean(h_norms) / (np.mean(p_norms) + 1e-12))
    gate0 = float(torch.sigmoid(sea.alpha_r).detach())
    dm = sea.d_model
    s_R_init = 0.3 * float(np.mean(h_all)) / (gate0 * np.sqrt(dm))
    with torch.no_grad():
        sea.s_pool.fill_(s_pool_init)
        sea.readout_normR = True
        sea.rmsnorm_R.weight.fill_(1.0)
        sea.s_R.fill_(s_R_init)
    print("s_pool_init=%.4f  s_R_init=%.3f  (gate=%.6f, mean|H|=%.2f)"
          % (s_pool_init, s_R_init, gate0, float(np.mean(h_all))), flush=True)

    params = sq.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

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
        mon.append({"ids": ids, "pm": pm, "Hf": H.float()})

    def state_probe():
        s0, s4 = [], []
        ranks = []
        with torch.no_grad():
            for m in mon:
                S0 = sea.write_state(m["Hf"], m["pm"])
                _, _, states = sea._recur(S0, collect_states=True)
                s0.append(states[0][0].float().cpu().numpy())
                s4.append(states[K][0].float().cpu().numpy())
                ranks.append(rank_of(states[K][0].float().cpu().numpy()))
        return {"flat_cos": {"S0": round(flat_cos(s0), 5),
                             "S4": round(flat_cos(s4), 5),
                             "S8": round(flat_cos(s4), 5)},
                "slot_cos_S0": round(slot_cos(s0), 5),
                "rank_S8_mean": round(float(np.mean(ranks)), 3)}

    queue = []
    total = len(train) * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    log_path = os.path.join(RUNS, "train_%s.jsonl" % args.out_tag)
    logf = open(log_path, "w", encoding="utf-8")
    records, sR_curve, spec_curve = [], [], []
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
            sea.h_dropout_p = drop_p
            sea.h_calib = 1.0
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
            S0 = sea.write_state(Hf, pm)
            lw = l_write_loss(S0, queue)
            lrv = l_rank(sea.wv_r.weight)
            lro = l_rank(sea.wo_r.weight)
            if step < args.rank_warmup:
                lam = args.lambda_rank_start + (args.lambda_rank - args.lambda_rank_start) \
                    * step / max(1, args.rank_warmup)
            else:
                lam = args.lambda_rank
            loss = ce + l_ent + 0.1 * l_div
            if lw is not None:
                loss = loss + args.lambda_write * lw
            loss = loss + lam * (lrv + lro)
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
                    r_raw = float(sea.last_R_raw.detach().norm(dim=-1).mean()) \
                        if getattr(sea, "last_R_raw", None) is not None else None
                    r_inj = float((torch.sigmoid(sea.alpha_r) * sq.last_R.detach())
                                  .norm(dim=-1).mean())
                    h_norm = float(Hf.norm(dim=-1).mean())
                    hprime = float((Hf + torch.sigmoid(sea.alpha_r) * sq.last_R.detach())
                                   .norm(dim=-1).mean())
                    t1o, _ = top1_share(sea.wo_r.weight)
                    t1v, _ = top1_share(sea.wv_r.weight)
                rh = r_inj / (hprime + 1e-12)
                rec = {"step": step, "epoch": epoch,
                       "ce": round(float(ce.detach()), 5),
                       "l_write": None if lw is None else round(float(lw.detach()), 5),
                       "l_rank_v": round(float(lrv.detach()), 5),
                       "l_rank_o": round(float(lro.detach()), 5),
                       "lambda_rank": round(lam, 5),
                       "top1_wo": round(t1o, 5), "top1_wv": round(t1v, 5),
                       "r_h_ratio": round(rh, 5), "r_raw_norm": None if r_raw is None
                       else round(r_raw, 2),
                       "r_inj_norm": round(r_inj, 2),
                       "s_R": round(float(sea.s_R.detach()), 4),
                       "s_pool": round(float(sea.s_pool.detach()), 5),
                       "h_norm": round(h_norm, 3),
                       "spool_norm": round(float((sea.rmsnorm_pool(S_K.detach().mean(dim=1))
                                                  * sea.s_pool).norm(dim=-1).mean()), 3)
                       if S_K is not None else None,
                       "H_E": round(float(Hent.detach()), 5),
                       "L_div": round(float(l_div.detach()), 5),
                       "qk_gamma": round(float(sea.qk_gamma.detach()), 5),
                       "wq_cos": round(param_cos(sea.wq_slot), 5),
                       "h_dropout_p": drop_p,
                       "elapsed_s": round(time.time() - t0, 1)}
                rec.update(met)
                records.append(rec)
                sR_curve.append({"step": step, "s_R": rec["s_R"], "r_h_ratio": rh,
                                 "r_raw_norm": rec["r_raw_norm"],
                                 "r_inj_norm": rec["r_inj_norm"]})
                spec_curve.append({"step": step, "top1_wo": t1o, "top1_wv": t1v,
                                   "l_rank_v": rec["l_rank_v"], "l_rank_o": rec["l_rank_o"]})
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                logf.flush()
                print("step %d ce %.4f lw %.4f rank(%.4f/%.4f) lam %.3f t1o %.3f t1v %.3f "
                      "R/H %.3f sR %.2f cos %.3f/%.3f rank8 %s p %.2f"
                      % (step, rec["ce"], rec["l_write"] or 0.0, rec["l_rank_v"],
                         rec["l_rank_o"], lam, t1o, t1v, rh, rec["s_R"],
                         met["flat_cos"]["S0"], met["flat_cos"]["S4"],
                         met["rank_S8_mean"], drop_p), flush=True)
                last = {"ce": rec["ce"], "s_R": rec["s_R"], "r_h_ratio": rh,
                        "top1_wo": t1o, "top1_wv": t1v}
            if step >= total:
                break
        if step >= total:
            break

    ckpt_path = os.path.join(RUNS, "ckpt_%s.pt" % args.out_tag)
    t1o, sh5o = top1_share(sea.wo_r.weight)
    t1v, sh5v = top1_share(sea.wv_r.weight)
    torch.save({"sea": sea.state_dict(),
                "config": {"write_mode": "token_soft", "update_mode": "p5c1",
                           "use_rmsnorm": True, "qk_norm": True, "use_s0_norm": True,
                           "readout_mix": True, "readout_normR": True, "K": K,
                           "insert_layer": 12, "h_target": args.ent_target,
                           "h_calib_eval": 1.0, "s_pool_init": s_pool_init,
                           "s_R_init": s_R_init, "lambda_write": args.lambda_write,
                           "lambda_rank": args.lambda_rank,
                           "lambda_rank_start": args.lambda_rank_start,
                           "rank_warmup": args.rank_warmup,
                           "reinit_W_o": (reinit_info or {}).get("applied", False),
                           "h_dropout_schedule": [[int(a), float(b)] for a, b in DROP_SCHEDULE
                                                  if a < 10 ** 8],
                           "steps": step, "seed": 0, "lr": args.lr,
                           "init": "ckpt_p5c1.pt"}}, ckpt_path)
    json.dump({"checkpoint": ckpt_path, "steps": step, "elapsed_s": round(time.time() - t0, 1),
               "s_R_init": s_R_init, "s_pool_init": s_pool_init,
               "reinit": reinit_info,
               "final_top1_wo": t1o, "final_top1_wv": t1v,
               "final_top5_wo": sh5o, "final_top5_wv": sh5v,
               "lambda_rank": args.lambda_rank, "rank_warmup": args.rank_warmup,
               "needs_rerun_lambda02": bool(t1o > 0.9 or t1v > 0.9)},
              open(os.path.join(RUNS, "%s_r_h_ratio.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"s_R_init": s_R_init, "points": sR_curve},
              open(os.path.join(RUNS, "%s_sR_curve.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"points": spec_curve, "final_top5_wo": sh5o, "final_top5_wv": sh5v,
               "final_top1_wo": t1o, "final_top1_wv": t1v},
              open(os.path.join(RUNS, "%s_projection_spectrum.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    logf.close()
    print(json.dumps({"steps": step, "final_top1_wo": t1o, "final_top1_wv": t1v,
                      "s_R_init": s_R_init, "last": last}, ensure_ascii=False, indent=2),
          flush=True)


if __name__ == "__main__":
    main()
