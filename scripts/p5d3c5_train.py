"""P5d3c5 training (4800 steps from ckpt_p5d3c4b.pt).

Three changes vs P5d3c4b:
1. Explicit state readout with a beta curriculum:
   R_state = S_pool @ W_state            (128x128, zero init)
   R = R_ctx + beta * R_state,           beta = 0.3 fixed (detached) for steps 0..999,
   then beta becomes learnable.          Everything downstream unchanged (centre, W_o,
   RMSNorm, s_R, tanh(a_r) injection).
2. Auxiliary state head (training only, dropped at inference):
   logits_state = R_state @ W_lm_state^T, L_state = CE on ANSWER positions only,
   L = L_CE + 0.1 * L_state + (all existing terms).
3. Everything else as P5d3c4b: all-level L_write 0.5, learnable tau + L_ar_ent 0.1,
   R-centring (EMA 0.99), mean-pool readout, rank regs, H dropout, L_dep,
   entropy 1.95, L_div 0.1, s_R, s_pool, B=1 / T<=384 / bf16 / 4800 steps / seed 0.
"""
from __future__ import annotations

import argparse
import json
import math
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
ENT_TARGET = 1.95
LAMBDA_WRITE = 0.5
WRITE_THR = 0.3
LAMBDA_DEP = 0.1
DEP_THR = 0.9
AR_ENT_FLOOR = 0.5
LAMBDA_AR_ENT = 0.1
LAMBDA_STATE = 0.1
BETA_FIXED = 0.3
BETA_FREEZE_STEPS = 1000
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


def att_ent(A):
    A = A.double()
    return (-(A.clamp_min(1e-30).log()) * A).sum(-1).mean()


def slot_div(S):
    v = S[0].float()
    v = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
    C = v @ v.T
    n = C.shape[0]
    off = [C[i, j] for i in range(n) for j in range(i + 1)]
    return torch.stack(off).mean()


def param_cos(w):
    M = w.detach().float().reshape(w.shape[0], -1)
    M = M / (M.norm(dim=-1, keepdim=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    off = [C[i, j] for i in range(n) for j in range(i + 1)]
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


def vec_cos(vectors):
    M = torch.stack([torch.as_tensor(v).float().reshape(-1) for v in vectors])
    Mn = M / (M.norm(dim=-1, keepdim=True) + 1e-12)
    C = Mn @ Mn.T
    n = C.shape[0]
    return (C.sum() - n) / (n * (n - 1))


def rank_of(mat, frac=0.01):
    s = np.linalg.svd(mat, compute_uv=False)
    return int((s > frac * s[0]).sum()) if s[0] > 0 else 0


def top1_share(w):
    s = torch.linalg.svdvals(w.detach().float())
    e = s ** 2
    return float(e[0] / e.sum()), [round(float(x), 5) for x in (e[:5] / e.sum())]


def l_rank(w, k=RANK_TOP_K):
    s = torch.linalg.svdvals(w.float())
    s1 = s[0].clamp_min(1e-12)
    r = (s[1:k] / s1).clamp_min(1e-3)
    return -torch.log(r).sum()


def l_write_hinge_multi(states, queue, thr=WRITE_THR):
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


def l_dep_loss(r_mean, queue, thr=DEP_THR):
    if not queue:
        return None, None
    cos = vec_cos(list(queue) + [r_mean])
    return torch.clamp(cos - thr, min=0.0), cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lambda-rank", type=float, default=0.05)
    ap.add_argument("--lambda-write", type=float, default=LAMBDA_WRITE)
    ap.add_argument("--lambda-dep", type=float, default=LAMBDA_DEP)
    ap.add_argument("--lambda-ar-ent", type=float, default=LAMBDA_AR_ENT)
    ap.add_argument("--ar-ent-floor", type=float, default=AR_ENT_FLOOR)
    ap.add_argument("--lambda-state", type=float, default=LAMBDA_STATE)
    ap.add_argument("--beta-fixed", type=float, default=BETA_FIXED)
    ap.add_argument("--beta-freeze-steps", type=int, default=BETA_FREEZE_STEPS)
    ap.add_argument("--ent-target", type=float, default=ENT_TARGET)
    ap.add_argument("--tau0", type=float, default=None)
    ap.add_argument("--s-init-n", type=int, default=50)
    ap.add_argument("--mon-n", type=int, default=16)
    ap.add_argument("--dev-n", type=int, default=50)
    ap.add_argument("--out-tag", default="p5d3c5")
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    train = load_jsonl(os.path.join(DATA, "train.jsonl"))
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))

    tau0 = args.tau0
    if tau0 is None:
        ckp = torch.load(os.path.join(RUNS, "ckpt_p5d3c4b.pt"), map_location="cpu",
                         weights_only=False)
        tau0 = float(torch.exp(ckp["sea"]["ar_logtemp"])) if "ar_logtemp" in ckp["sea"] else 1.0
        del ckp
    print("tau0 = %.4f" % tau0, flush=True)

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", insert_layer=12, K=K,
                 local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3c4b.pt"), map_location="cuda",
                    weights_only=False)
    sq.sea.load_state_dict(ck["sea"], strict=False)
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sq.sea.qk_norm = True
    sq.sea.use_s0_norm = True
    sq.set_rot(False)
    sea = sq.sea
    cfg0 = ck.get("config", {})
    sea.readout_token = False
    sea.readout_mix = True
    sea.readout_stateq = False
    sea.readout_normR = bool(cfg0.get("readout_normR", True))
    sea.h_calib = 1.0
    sea.ar_temp_learnable = True
    sea.r_center = bool(cfg0.get("r_center", True))
    with torch.no_grad():
        sea.ar_logtemp.fill_(math.log(tau0))
        sea.beta_state.fill_(args.beta_fixed)
    ws, wlm = sea.enable_state_readout(len(tok))
    print("state readout on: W_state %s zero_init=True  W_lm_state %s  beta=%.3f (frozen <%d)"
          % (tuple(ws.weight.shape), tuple(wlm.weight.shape), float(sea.beta_state.detach()),
             args.beta_freeze_steps), flush=True)

    def dev50_acc():
        import re

        def n(s):
            return re.sub(r"\s+", "", s.strip().lower()).rstrip("。.!?；;，,")
        was = sea.training
        sea.eval()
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
            correct += int(n(pred) == n(it["answer"]))
        sea.train(was)
        return correct / args.dev_n

    pre_acc = dev50_acc()
    print("dev-50 acc at start: %.4f" % pre_acc, flush=True)

    params = sq.trainable_parameters()
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    print("trainable params: %.2fM (incl. aux head %.2fM)"
          % (n_params / 1e6, wlm.weight.numel() / 1e6), flush=True)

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
        lv = [[] for _ in range(5)]
        ranks8 = []
        rc_vecs, rr_vecs, rs_vecs = [], [], []
        ar_ents, qcontrib = [], []
        was = sea.training
        sea.eval()
        with torch.no_grad():
            for m in mon:
                S0 = sea.write_state(m["Hf"], m["pm"])
                _, _, states = sea._recur(S0, collect_states=True, n_steps=8)
                for k in range(5):
                    lv[k].append(states[k][0].float().cpu().numpy())
                ranks8.append(rank_of(states[8][0].float().cpu().numpy()))
                sea.readout(m["Hf"], states[K])
                rc_vecs.append(sea.last_R_centered[0].mean(dim=0).float().cpu().numpy())
                rr_vecs.append(sea.last_R_mid[0].mean(dim=0).float().cpu().numpy())
                if sea.last_R_state is not None:
                    rs_vecs.append(sea.last_R_state[0].float().cpu().numpy())
                ar_ents.append(float(att_ent(sea.last_A_r[0])))
                # S_pool -> W_q^r share of the mixed query
                Sp = sea._pool_scale(states[K])
                T = m["Hf"].shape[1]
                q_full = sea.wq_r_mix(torch.cat([m["Hf"],
                                                 Sp.unsqueeze(1).expand(-1, T, -1)], dim=-1))
                q_state = sea.wq_r_mix(torch.cat([torch.zeros_like(m["Hf"]),
                                                  Sp.unsqueeze(1).expand(-1, T, -1)], dim=-1))
                qcontrib.append(float(q_state.norm() / (q_full.norm() + 1e-12)))
        sea.train(was)
        out = {"level_cos": {"S%d" % k: round(flat_cos(lv[k]), 5) for k in range(5)},
               "rank_S8_mean": round(float(np.mean(ranks8)), 3),
               "r_cos_centered": round(float(vec_cos(rc_vecs)), 5),
               "r_cos_raw": round(float(vec_cos(rr_vecs)), 5),
               "A_r_entropy": round(float(np.mean(ar_ents)), 5),
               "q_state_contrib": round(float(np.mean(qcontrib)), 5)}
        if rs_vecs:
            out["r_state_cos"] = round(float(vec_cos(rs_vecs)), 5)
            out["r_state_norm"] = round(float(np.mean([np.linalg.norm(v) for v in rs_vecs])), 4)
        return out

    q_states, r_q = [], []
    total = len(train) * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    log_path = os.path.join(RUNS, "train_%s.jsonl" % args.out_tag)
    logf = open(log_path, "w", encoding="utf-8")
    records, spec_curve, sR_curve, beta_curve, head_curve = [], [], [], [], []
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
            R_full = sq.last_R
            R_state = sea.last_R_state
            ce = out.loss
            mask = labels[0] != -100
            logits_s = sea.w_lm_state(R_state)[0]                   # [V] (one vector per sample)
            tgt = labels[0][mask]
            l_state = F.cross_entropy(logits_s.unsqueeze(0).expand(tgt.numel(), -1), tgt)
            with torch.no_grad():
                aux_acc = float((logits_s.argmax(-1).expand(tgt.numel()) == tgt)
                                .float().mean())
            Hent = entropy(sq.last_E_grad)
            l_ent = 0.5 * (Hent - args.ent_target) ** 2
            l_div = slot_div(sq.last_S)
            A_r = sea.last_A_r
            h_ar = att_ent(A_r) if A_r is not None else torch.zeros((), device=sq.device)
            l_ar = torch.clamp(args.ar_ent_floor - h_ar, min=0.0)
            S0 = sea.write_state(Hf, pm)
            _, _, st5 = sea._recur(S0, collect_states=True)
            lw_raw, lw_viol = l_write_hinge_multi(st5, q_states)
            r_c = sea.last_R_centered[0].float()
            r_bar = r_c.mean(dim=0)
            ld_raw, r_cos_now = l_dep_loss(r_bar, r_q)
            lrv = l_rank(sea.wv_r.weight)
            lro = l_rank(sea.wo_r.weight)
            loss = ce + l_ent + 0.1 * l_div + args.lambda_rank * (lrv + lro)
            loss = loss + args.lambda_state * l_state
            if lw_raw is not None:
                loss = loss + args.lambda_write * lw_raw
            if ld_raw is not None:
                loss = loss + args.lambda_dep * ld_raw
            loss = loss + args.lambda_ar_ent * l_ar
            loss.backward()
            if step < args.beta_freeze_steps:
                sea.beta_state.grad = None          # keep beta fixed (curriculum)
            gnorm = sum(float(pr.grad.detach().norm() ** 2) for pr in params
                        if pr.grad is not None) ** 0.5
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step < args.beta_freeze_steps:
                with torch.no_grad():
                    sea.beta_state.fill_(args.beta_fixed)
            q_states.append([s.detach()[0] for s in st5])
            if len(q_states) > QUEUE_N:
                q_states.pop(0)
            r_q.append(r_bar.detach())
            if len(r_q) > QUEUE_N:
                r_q.pop(0)
            sq.last_E_grad = None
            sq.last_S = None
            step += 1
            if step % args.log_every == 0 or step == 1:
                met = state_probe()
                with torch.no_grad():
                    r_raw = float(sea.last_R_raw.detach().norm(dim=-1).mean()) \
                        if getattr(sea, "last_R_raw", None) is not None else None
                    inj = torch.sigmoid(sea.alpha_r) * R_full.detach()
                    r_inj = float(inj.norm(dim=-1).mean())
                    hprime = float((Hf + inj).norm(dim=-1).mean())
                    t1o, _ = top1_share(sea.wo_r.weight)
                    t1v, _ = top1_share(sea.wv_r.weight)
                    tau = float(torch.exp(sea.ar_logtemp).detach())
                    beta = float(sea.beta_state.detach())
                    ws_l2 = float(sea.w_state.weight.detach().norm())
                    rs_l2 = float(R_state.detach().norm(dim=-1).mean())
                    wlm_l2 = float(sea.w_lm_state.weight.detach().norm())
                rec = {"step": step, "epoch": epoch,
                       "ce": round(float(ce.detach()), 5),
                       "l_state": round(float(l_state.detach()), 5),
                       "aux_acc": round(aux_acc, 4),
                       "l_write_raw": None if lw_raw is None else round(float(lw_raw.detach()), 5),
                       "l_write": None if lw_raw is None
                       else round(float(args.lambda_write * lw_raw.detach()), 5),
                       "l_write_viol": None if lw_viol is None else round(float(lw_viol), 5),
                       "l_dep_raw": None if ld_raw is None else round(float(ld_raw.detach()), 5),
                       "l_ar_ent": round(float(l_ar.detach()), 5),
                       "A_r_entropy": met["A_r_entropy"],
                       "tau": round(tau, 5),
                       "beta": round(beta, 5),
                       "beta_frozen": bool(step <= args.beta_freeze_steps),
                       "w_state_l2": round(ws_l2, 4),
                       "r_state_l2": round(rs_l2, 4),
                       "w_lm_l2": round(wlm_l2, 4),
                       "q_state_contrib": met["q_state_contrib"],
                       "l_rank_v": round(float(lrv.detach()), 5),
                       "l_rank_o": round(float(lro.detach()), 5),
                       "top1_wo": round(t1o, 5), "top1_wv": round(t1v, 5),
                       "sk_contrib": round(r_inj / (hprime + 1e-12), 5),
                       "r_cos_batch": None if r_cos_now is None
                       else round(float(r_cos_now.detach()), 5),
                       "r_raw_norm": None if r_raw is None else round(r_raw, 2),
                       "r_inj_norm": round(r_inj, 2),
                       "s_R": round(float(sea.s_R.detach()), 4),
                       "s_pool": round(float(sea.s_pool.detach()), 5),
                       "h_norm": round(float(Hf.norm(dim=-1).mean()), 3),
                       "H_E": round(float(Hent.detach()), 5),
                       "L_div": round(float(l_div.detach()), 5),
                       "qk_gamma": round(float(sea.qk_gamma.detach()), 5),
                       "wq_cos": round(param_cos(sea.wq_slot), 5),
                       "h_dropout_p": drop_p,
                       "gnorm": round(gnorm, 4),
                       "elapsed_s": round(time.time() - t0, 1)}
                rec.update(met)
                records.append(rec)
                spec_curve.append({"step": step, "top1_wo": t1o, "top1_wv": t1v,
                                   "l_rank_v": rec["l_rank_v"], "l_rank_o": rec["l_rank_o"]})
                sR_curve.append({"step": step, "s_R": rec["s_R"], "r_h_ratio": rec["sk_contrib"],
                                 "r_raw_norm": rec["r_raw_norm"],
                                 "r_inj_norm": rec["r_inj_norm"]})
                beta_curve.append({"step": step, "beta": rec["beta"],
                                   "beta_frozen": rec["beta_frozen"],
                                   "w_state_l2": rec["w_state_l2"],
                                   "r_state_l2": rec["r_state_l2"],
                                   "r_state_cos": met.get("r_state_cos"),
                                   "q_state_contrib": rec["q_state_contrib"],
                                   "sk_contrib": rec["sk_contrib"]})
                head_curve.append({"step": step, "l_state": rec["l_state"],
                                   "aux_acc": rec["aux_acc"], "w_lm_l2": rec["w_lm_l2"]})
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                logf.flush()
                print("step %d ce %.4f lstate %.3f(aux %.2f) beta %.3f lw %.3f(%.2f) tau %.3f "
                      "Har %.3f S0 %.3f S4 %.3f Rc %.3f qs %.3f p %.2f"
                      % (step, rec["ce"], rec["l_state"], aux_acc, beta, rec["l_write"] or 0.0,
                         rec["l_write_viol"] or 0.0, tau, met["A_r_entropy"],
                         met["level_cos"]["S0"], met["level_cos"]["S4"],
                         met["r_cos_centered"], met["q_state_contrib"], drop_p), flush=True)
                last = {"ce": rec["ce"], "l_state": rec["l_state"], "beta": beta,
                        "A_r_entropy": met["A_r_entropy"], "level_cos": met["level_cos"],
                        "r_cos_centered": met["r_cos_centered"],
                        "q_state_contrib": met["q_state_contrib"]}
            if step >= total:
                break
        if step >= total:
            break

    ckpt_path = os.path.join(RUNS, "ckpt_%s.pt" % args.out_tag)
    t1o, sh5o = top1_share(sea.wo_r.weight)
    t1v, sh5v = top1_share(sea.wv_r.weight)
    torch.save({"sea": sea.state_dict(), "config": {
        "write_mode": "token_soft", "update_mode": "p5c1", "use_rmsnorm": True,
        "qk_norm": True, "use_s0_norm": True, "readout_token": False, "readout_mix": True,
        "readout_stateq": False, "readout_normR": True, "K": K, "insert_layer": 12,
        "h_target": args.ent_target, "h_calib_eval": 1.0,
        "s_pool_init": float(sea.s_pool.detach()),
        "s_R_init": float(cfg0.get("s_R_init", 0.0) or 0.0),
        "lambda_write": args.lambda_write, "write_thr": WRITE_THR,
        "write_levels": [0, 1, 2, 3, 4], "lambda_dep": args.lambda_dep, "dep_thr": DEP_THR,
        "lambda_rank": args.lambda_rank, "lambda_ar_ent": args.lambda_ar_ent,
        "ar_ent_floor": AR_ENT_FLOOR, "tau0": tau0,
        "use_state_readout": True, "beta_fixed": args.beta_fixed,
        "beta_freeze_steps": args.beta_freeze_steps, "lambda_state": args.lambda_state,
        "r_center": True, "r_ema_mom": sea.r_ema_mom,
        "h_dropout_schedule": [[int(a), float(b)] for a, b in DROP_SCHEDULE if a < 10 ** 8],
        "steps": step, "seed": 0, "lr": args.lr, "init": "ckpt_p5d3c4b.pt"}}, ckpt_path)
    json.dump({"checkpoint": ckpt_path, "steps": step, "elapsed_s": round(time.time() - t0, 1),
               "tau0": tau0, "pre_acc_dev50": pre_acc, "n_params": n_params,
               "final_top1_wo": t1o, "final_top1_wv": t1v,
               "final_top5_wo": sh5o, "final_top5_wv": sh5v,
               "final_beta": float(sea.beta_state.detach()),
               "final_w_state_l2": float(sea.w_state.weight.detach().norm()),
               "lambda_state": args.lambda_state, "lambda_write": args.lambda_write,
               "beta_fixed": args.beta_fixed, "beta_freeze_steps": args.beta_freeze_steps},
              open(os.path.join(RUNS, "%s_train_summary.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"points": spec_curve, "final_top5_wo": sh5o, "final_top5_wv": sh5v,
               "final_top1_wo": t1o, "final_top1_wv": t1v},
              open(os.path.join(RUNS, "%s_projection_spectrum.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"s_R_init": float(cfg0.get("s_R_init", 0.0) or 0.0), "points": sR_curve},
              open(os.path.join(RUNS, "%s_sR_curve.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"beta_fixed": args.beta_fixed, "beta_freeze_steps": args.beta_freeze_steps,
               "points": beta_curve},
              open(os.path.join(RUNS, "%s_beta_curve.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"lambda_state": args.lambda_state, "points": head_curve},
              open(os.path.join(RUNS, "%s_state_head.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    logf.close()
    print(json.dumps({"steps": step, "final_beta": float(sea.beta_state.detach()),
                      "final_top1_wo": t1o, "final_top1_wv": t1v, "last": last},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
