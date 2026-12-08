"""P5d3c3 training: token-level S_K readout + hinge L_write + L_dep, 4800 steps.

Starts from ckpt_p5c1. Readout is replaced by sea_block._readout_token:
    S_token = RMSNorm_stok(CrossAttn(Q=wq_r(H), K=V=S_K))
    Q_r = [H ; alpha_stok * S_token] @ W_q^r,  K_r = wk_r(S_K),  V_r = wv_r(S_K)
    A_r = softmax(Q_r K_r^T / sqrt(d)),  R = A_r V_r,  H' = H + tanh(a_r)*RMSNorm(R W_o^T)*s_R

Changes vs P5d3c2:
1. token-level readout (readout_token=True, readout_mix=False), wk_r init = I,
   alpha_stok init = 2 (spec), so step-0 readout == P5c1 readout exactly.
2. re-init of BOTH W_o and W_v^r (sigma_2..5 = 0.3*sigma_1) with a dev-50 guard.
3. hinge L_write: lambda_write * mean_{i!=j, per slot} max(0, cos-0.3)^2  (queue 16).
4. L_dep: lambda_dep * max(0, mean_{i!=j} cos(Rbar_i, Rbar_j) - 0.9), Rbar = token mean.
5. rank regularizer on W_v^r / W_o kept (lambda 0.01 -> 0.05 over 500 steps).
Rest as P5c1: token_soft write, slot QKV, RMSNorm, QK-Norm, multiplicative identity,
s_pool, H dropout 0/10/20/30%, entropy 1.95, L_div 0.1, B=1 T<=384 bf16, seed 0, clip 1.0.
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
RUNS = os.environ.get("SEACOT_RUNS") or os.path.join(ROOT, "runs")
SRC_RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
K = 4
ENT_TARGET = 1.95
LAMBDA_WRITE = 0.5
LAMBDA_DEP = 0.1
WRITE_THR = 0.3
DEP_THR = 0.9
QUEUE_N = 16
ALPHA_STOK_INIT = 2.0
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
    """Mean pairwise cos over a list of 1-D tensors/arrays (i != j)."""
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
    """-sum_{i=2..k} log(clamp(sigma_i/sigma_1, min=1e-3))"""
    s = torch.linalg.svdvals(w.float())
    s1 = s[0].clamp_min(1e-12)
    r = (s[1:k] / s1).clamp_min(1e-3)
    return -torch.log(r).sum()


def l_write_hinge(S0, queue, thr=WRITE_THR):
    """mean_{i!=j, per slot} max(0, cos(S0_i, S0_j) - thr)^2  (+ violation ratio)."""
    if not queue:
        return None, None
    M = torch.stack(list(queue) + [S0[0].float()])          # [n,N,ds]
    Mn = M / (M.norm(dim=-1, keepdim=True) + 1e-12)
    n = Mn.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=Mn.device)
    total = 0.0
    viol = 0.0
    cnt = 0
    for i in range(Mn.shape[1]):
        C = Mn[:, i, :] @ Mn[:, i, :].T                      # [n,n]
        c = C[~eye]
        total = total + torch.clamp(c - thr, min=0.0).pow(2).mean()
        viol = viol + float((c > thr).float().sum())
        cnt += int(c.numel())
    return total / Mn.shape[1], viol / max(1, cnt)


def l_dep_loss(r_mean, queue, thr=DEP_THR):
    """max(0, mean_{i!=j} cos(R_i, R_j) - thr); r_mean = token-mean R [1,ds]."""
    if not queue:
        return None, None
    cos = vec_cos(list(queue) + [r_mean])
    return torch.clamp(cos - thr, min=0.0), cos


def reinit_sv(w, factor=0.3, k=5):
    """Keep the top direction, lift sigma_2..k to factor*sigma_1."""
    W = w.detach().float()
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    S2 = S.clone()
    S2[1:k] = factor * S[0]
    W2 = (U * S2) @ Vh
    w.data.copy_(W2.to(w.dtype))
    return float(S[0]), [round(float(x), 3) for x in S2[:k]]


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
    ap.add_argument("--lambda-dep", type=float, default=LAMBDA_DEP)
    ap.add_argument("--ent-target", type=float, default=ENT_TARGET)
    ap.add_argument("--s-init-n", type=int, default=50)
    ap.add_argument("--mon-n", type=int, default=16)
    ap.add_argument("--dev-n", type=int, default=50)
    ap.add_argument("--out-tag", default="p5d3c3")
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
    ck = torch.load(os.path.join(SRC_RUNS, "ckpt_p5c1.pt"), map_location="cuda",
                    weights_only=False)
    sq.sea.load_state_dict(ck["sea"], strict=False)
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sq.sea.qk_norm = True
    sq.sea.use_s0_norm = True
    sq.set_rot(False)
    sea = sq.sea

    # ---- token-level readout wiring (behaviour == P5c1 readout at step 0) ----
    sea.readout_token = True
    sea.readout_mix = False
    with torch.no_grad():
        sea.wq_r_mix.weight.zero_()
        sea.wq_r_mix.weight[:, :sea.d_model] = sea.wq_r.weight
        sea.wk_r.weight.copy_(torch.eye(sea.d_slot))
        sea.rmsnorm_stok.weight.fill_(1.0)
        sea.alpha_stok.fill_(ALPHA_STOK_INIT)
    sea.h_calib = 1.0
    print("readout_token=%s readout_mix=%s alpha_stok=%.2f"
          % (sea.readout_token, sea.readout_mix, float(sea.alpha_stok.detach())), flush=True)

    spec0_o, sh0_o = top1_share(sea.wo_r.weight)
    spec0_v, sh0_v = top1_share(sea.wv_r.weight)
    gate0 = float(torch.sigmoid(sea.alpha_r).detach())
    print("startup: W_o top1 %.4f  W_v^r top1 %.4f  gate %.6f"
          % (spec0_o, spec0_v, gate0), flush=True)

    def dev50_acc():
        import re

        def n(s):
            return re.sub(r"\s+", "", s.strip().lower()).rstrip("。.!?；;，,")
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
        return correct / args.dev_n

    # ---- re-init W_o and W_v^r with a dev-50 guard ----
    pre = dev50_acc()
    s1o, s2o = reinit_sv(sea.wo_r.weight)
    s1v, s2v = reinit_sv(sea.wv_r.weight)
    post = dev50_acc()
    drop = pre - post
    reinit_info = {"applied": True, "reverted": False, "pre_acc": pre, "post_acc": post,
                   "W_o": {"sigma1": s1o, "sigma_after": s2o},
                   "W_v_r": {"sigma1": s1v, "sigma_after": s2v}}
    if drop > 0.02:
        sq.sea.load_state_dict(ck["sea"], strict=False)
        sea = sq.sea
        sea.readout_token = True
        sea.readout_mix = False
        with torch.no_grad():
            sea.wq_r_mix.weight.zero_()
            sea.wq_r_mix.weight[:, :sea.d_model] = sea.wq_r.weight
            sea.wk_r.weight.copy_(torch.eye(sea.d_slot))
            sea.rmsnorm_stok.weight.fill_(1.0)
            sea.alpha_stok.fill_(ALPHA_STOK_INIT)
        reinit_info = {"applied": False, "reverted": True, "pre_acc": pre, "post_acc": post,
                       "W_o": {"sigma1": s1o, "sigma_after": s2o},
                       "W_v_r": {"sigma1": s1v, "sigma_after": s2v}}
    print("re-init:", json.dumps(reinit_info, ensure_ascii=False), flush=True)
    t1o_after, sh5o_after = top1_share(sea.wo_r.weight)
    t1v_after, sh5v_after = top1_share(sea.wv_r.weight)

    # ---- s_pool init (P5d3b recipe), s_R init, step-0 readout scale probe ----
    h_norms, p_norms = [], []
    inj0, ar0, at0 = [], [], []
    gate0 = float(torch.sigmoid(sea.alpha_r).detach())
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
            p_norms.append(float(sea.rmsnorm_pool(S.mean(dim=1)).norm(dim=-1).mean()))
            R_mid, S_tok, A_tok, A_r = sea.token_readout_parts(Hf, S)
            R_raw = sea.wo_r(R_mid)
            inj0.append(float((gate0 * sea.rmsnorm_R(R_raw) * 1.0).norm(dim=-1).mean()))
            ar0.append(A_r[0].double())
            at0.append(A_tok[0].double())
    s_pool_init = float(np.mean(h_norms) / (np.mean(p_norms) + 1e-12))
    dm = sea.d_model
    s_R_init = 0.3 * float(np.mean(h_norms)) / (gate0 * np.sqrt(dm))

    def mean_ent(list_of_A):
        vals = []
        for A in list_of_A:
            vals.append(float((-(A.clamp_min(1e-30).log()) * A).sum(-1).mean()))
        return float(np.mean(vals))

    with torch.no_grad():
        sea.s_pool.fill_(s_pool_init)
        sea.readout_normR = True
        sea.rmsnorm_R.weight.fill_(1.0)
        sea.s_R.fill_(s_R_init)
    print("s_pool_init=%.4f  s_R_init=%.3f  (gate=%.6f, mean|H|=%.2f)"
          % (s_pool_init, s_R_init, gate0, float(np.mean(h_norms))), flush=True)

    startup = {"checkpoint": "ckpt_p5c1.pt",
               "W_o_start": {"top1_share": spec0_o, "share_top5": sh0_o},
               "W_v_r_start": {"top1_share": spec0_v, "share_top5": sh0_v},
               "reinit": reinit_info,
               "W_o_after_reinit": {"top1_share": t1o_after, "share_top5": sh5o_after},
               "W_v_r_after_reinit": {"top1_share": t1v_after, "share_top5": sh5v_after},
               "gate_alpha_r": gate0, "alpha_stok_init": ALPHA_STOK_INIT,
               "s_R_init": s_R_init, "s_pool_init": s_pool_init,
               "step0_readout": {
                   "inject_norm_mean": float(np.mean(inj0)),
                   "inject_norm_mean_sR": float(np.mean(inj0)) * s_R_init,
                   "inject_ratio_to_H": (float(np.mean(inj0)) * s_R_init
                                         / (float(np.mean(h_norms)) + 1e-12)),
                   "A_r_entropy_mean": mean_ent(ar0),
                   "A_tok_entropy_mean": mean_ent(at0)},
               "startup_strategy": {"name": "reinit(wo+wv)+rank warmup",
                                    "lambda_rank_start": args.lambda_rank_start,
                                    "lambda_rank": args.lambda_rank,
                                    "warmup_steps": args.rank_warmup}}
    json.dump(startup, open(os.path.join(RUNS, "p5d3c3_startup.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)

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
        s0, s4, s8 = [], [], []
        ranks = []
        r_vecs, stok_vecs = [], []
        ar_list, at_list = [], []
        with torch.no_grad():
            for m in mon:
                S0 = sea.write_state(m["Hf"], m["pm"])
                _, _, states = sea._recur(S0, collect_states=True, n_steps=8)
                s0.append(states[0][0].float().cpu().numpy())
                s4.append(states[4][0].float().cpu().numpy())
                s8.append(states[8][0].float().cpu().numpy())
                ranks.append(rank_of(states[8][0].float().cpu().numpy()))
                R_mid, S_tok, A_tok, A_r = sea.token_readout_parts(m["Hf"], states[4])
                r_vecs.append(R_mid[0].mean(dim=0).float().cpu().numpy())
                stok_vecs.append(S_tok[0].mean(dim=0).float().cpu().numpy())
                ar_list.append(A_r[0].double())
                at_list.append(A_tok[0].double())
        return {"flat_cos": {"S0": round(flat_cos(s0), 5),
                             "S4": round(flat_cos(s4), 5),
                             "S8": round(flat_cos(s8), 5)},
                "slot_cos_S0": round(slot_cos(s0), 5),
                "slot_cos_S8": round(slot_cos(s8), 5),
                "rank_S8_mean": round(float(np.mean(ranks)), 3),
                "r_cos": round(float(vec_cos(r_vecs)), 5),
                "stoken_cos": round(float(vec_cos(stok_vecs)), 5),
                "A_r_entropy": round(mean_ent(ar_list), 5),
                "A_tok_entropy": round(mean_ent(at_list), 5)}

    s_write, r_q = [], []
    total = len(train) * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    log_path = os.path.join(RUNS, "train_%s.jsonl" % args.out_tag)
    logf = open(log_path, "w", encoding="utf-8")
    records, sR_curve, spec_curve, alpha_curve, stok_curve, rcos_curve = [], [], [], [], [], []
    t0 = time.time()
    step = 0
    last = {}
    early = None
    collapse_streak = 0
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
            R_full = sq.last_R
            R_mid = sea.last_R_mid
            ce = out.loss
            Hent = entropy(sq.last_E_grad)
            l_ent = 0.5 * (Hent - args.ent_target) ** 2
            l_div = slot_div(sq.last_S)
            S0 = sea.write_state(Hf, pm)
            lw_raw, lw_viol = l_write_hinge(S0, s_write)
            r_bar = R_mid.mean(dim=1)                     # [B,ds] token mean
            ld_raw, r_cos_now = l_dep_loss(r_bar[0], r_q)
            lrv = l_rank(sea.wv_r.weight)
            lro = l_rank(sea.wo_r.weight)
            if step < args.rank_warmup:
                lam = args.lambda_rank_start + (args.lambda_rank - args.lambda_rank_start) \
                    * step / max(1, args.rank_warmup)
            else:
                lam = args.lambda_rank
            loss = ce + l_ent + 0.1 * l_div
            if lw_raw is not None:
                loss = loss + args.lambda_write * lw_raw
            if ld_raw is not None:
                loss = loss + args.lambda_dep * ld_raw
            loss = loss + lam * (lrv + lro)
            loss.backward()
            gnorm = sum(float(pr.grad.detach().norm() ** 2) for pr in params
                        if pr.grad is not None) ** 0.5
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            s_write.append(S0.detach()[0])
            if len(s_write) > QUEUE_N:
                s_write.pop(0)
            r_q.append(r_bar.detach()[0])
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
                    h_norm = float(Hf.norm(dim=-1).mean())
                    hprime = float((Hf + inj).norm(dim=-1).mean())
                    t1o, _ = top1_share(sea.wo_r.weight)
                    t1v, _ = top1_share(sea.wv_r.weight)
                sk_contrib = r_inj / (hprime + 1e-12)
                rec = {"step": step, "epoch": epoch,
                       "ce": round(float(ce.detach()), 5),
                       "l_write_raw": None if lw_raw is None else round(float(lw_raw.detach()), 5),
                       "l_write": None if lw_raw is None
                       else round(float(args.lambda_write * lw_raw.detach()), 5),
                       "l_write_viol": None if lw_viol is None else round(float(lw_viol), 5),
                       "l_dep_raw": None if ld_raw is None else round(float(ld_raw.detach()), 5),
                       "l_dep": None if ld_raw is None
                       else round(float(args.lambda_dep * ld_raw.detach()), 5),
                       "r_cos_batch": None if r_cos_now is None
                       else round(float(r_cos_now.detach()), 5),
                       "l_rank_v": round(float(lrv.detach()), 5),
                       "l_rank_o": round(float(lro.detach()), 5),
                       "lambda_rank": round(lam, 5),
                       "top1_wo": round(t1o, 5), "top1_wv": round(t1v, 5),
                       "r_h_ratio": round(sk_contrib, 5), "sk_contrib": round(sk_contrib, 5),
                       "r_raw_norm": None if r_raw is None else round(r_raw, 2),
                       "r_inj_norm": round(r_inj, 2),
                       "s_R": round(float(sea.s_R.detach()), 4),
                       "alpha_stok": round(float(sea.alpha_stok.detach()), 5),
                       "alpha_r_gate": round(float(torch.sigmoid(sea.alpha_r)), 6),
                       "s_pool": round(float(sea.s_pool.detach()), 5),
                       "h_norm": round(h_norm, 3),
                       "H_E": round(float(Hent.detach()), 5),
                       "L_div": round(float(l_div.detach()), 5),
                       "qk_gamma": round(float(sea.qk_gamma.detach()), 5),
                       "wq_cos": round(param_cos(sea.wq_slot), 5),
                       "h_dropout_p": drop_p,
                       "gnorm": round(gnorm, 4),
                       "elapsed_s": round(time.time() - t0, 1)}
                rec.update(met)
                records.append(rec)
                sR_curve.append({"step": step, "s_R": rec["s_R"], "r_h_ratio": sk_contrib,
                                 "r_raw_norm": rec["r_raw_norm"],
                                 "r_inj_norm": rec["r_inj_norm"]})
                spec_curve.append({"step": step, "top1_wo": t1o, "top1_wv": t1v,
                                   "l_rank_v": rec["l_rank_v"], "l_rank_o": rec["l_rank_o"]})
                alpha_curve.append({"step": step, "alpha_stok": rec["alpha_stok"],
                                    "alpha_r_gate": rec["alpha_r_gate"],
                                    "s_R": rec["s_R"], "r_h_ratio": sk_contrib})
                stok_curve.append({"step": step, "stoken_cos": met["stoken_cos"],
                                   "A_tok_entropy": met["A_tok_entropy"]})
                rcos_curve.append({"step": step, "r_cos": met["r_cos"],
                                   "A_r_entropy": met["A_r_entropy"],
                                   "l_write_viol": rec["l_write_viol"]})
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                logf.flush()
                print("step %d ce %.4f lw %.4f(%.3f) ld %.4f t1o %.3f t1v %.3f "
                      "R/H %.3f sR %.1f a %.2f cos S0 %.3f R %.3f Stok %.3f "
                      "entA %.3f/%.3f rank8 %.0f p %.2f"
                      % (step, rec["ce"], rec["l_write"] or 0.0, rec["l_write_viol"] or 0.0,
                         rec["l_dep"] or 0.0, t1o, t1v, sk_contrib, rec["s_R"],
                         rec["alpha_stok"], met["flat_cos"]["S0"], met["r_cos"],
                         met["stoken_cos"], met["A_r_entropy"], met["A_tok_entropy"],
                         met["rank_S8_mean"], drop_p), flush=True)
                last = {"ce": rec["ce"], "s_R": rec["s_R"], "sk_contrib": sk_contrib,
                        "top1_wo": t1o, "top1_wv": t1v,
                        "S0_cos": met["flat_cos"]["S0"], "r_cos": met["r_cos"]}
                if met["flat_cos"]["S0"] >= 0.99 and (rec["l_write_viol"] or 0.0) == 0.0:
                    collapse_streak += 1
                else:
                    collapse_streak = 0
                if collapse_streak >= 2:
                    early = {"step": step, "reason": "early_collapse",
                             "S0_cos": met["flat_cos"]["S0"],
                             "l_write_viol": rec["l_write_viol"]}
                    print("EARLY STOP (early_collapse) at step %d" % step, flush=True)
                    break
            if step >= total:
                break
        if early or step >= total:
            break

    ckpt_path = os.path.join(RUNS, "ckpt_%s.pt" % args.out_tag)
    t1o, sh5o = top1_share(sea.wo_r.weight)
    t1v, sh5v = top1_share(sea.wv_r.weight)
    torch.save({"sea": sea.state_dict(),
                "config": {"write_mode": "token_soft", "update_mode": "p5c1",
                           "use_rmsnorm": True, "qk_norm": True, "use_s0_norm": True,
                           "readout_token": True, "readout_mix": False,
                           "readout_normR": True, "K": K,
                           "insert_layer": 12, "h_target": args.ent_target,
                           "h_calib_eval": 1.0, "s_pool_init": s_pool_init,
                           "s_R_init": s_R_init, "alpha_stok_init": ALPHA_STOK_INIT,
                           "lambda_write": args.lambda_write, "write_thr": WRITE_THR,
                           "lambda_dep": args.lambda_dep, "dep_thr": DEP_THR,
                           "lambda_rank": args.lambda_rank,
                           "lambda_rank_start": args.lambda_rank_start,
                           "rank_warmup": args.rank_warmup,
                           "reinit_W_o": (reinit_info or {}).get("applied", False),
                           "reinit_W_v": (reinit_info or {}).get("applied", False),
                           "h_dropout_schedule": [[int(a), float(b)] for a, b in DROP_SCHEDULE
                                                  if a < 10 ** 8],
                           "steps": step, "seed": 0, "lr": args.lr,
                           "init": "ckpt_p5c1.pt"}}, ckpt_path)
    json.dump({"checkpoint": ckpt_path, "steps": step, "early_stop": early,
               "elapsed_s": round(time.time() - t0, 1),
               "s_R_init": s_R_init, "s_pool_init": s_pool_init,
               "reinit": reinit_info,
               "final_top1_wo": t1o, "final_top1_wv": t1v,
               "final_top5_wo": sh5o, "final_top5_wv": sh5v,
               "lambda_write": args.lambda_write, "lambda_dep": args.lambda_dep,
               "lambda_rank": args.lambda_rank, "rank_warmup": args.rank_warmup},
              open(os.path.join(RUNS, "%s_train_summary.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"s_R_init": s_R_init, "points": sR_curve},
              open(os.path.join(RUNS, "%s_sR_curve.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"points": spec_curve, "final_top5_wo": sh5o, "final_top5_wv": sh5v,
               "final_top1_wo": t1o, "final_top1_wv": t1v},
              open(os.path.join(RUNS, "%s_projection_spectrum.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"alpha_stok_init": ALPHA_STOK_INIT, "points": alpha_curve},
              open(os.path.join(RUNS, "%s_alpha_curve.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"points": stok_curve},
              open(os.path.join(RUNS, "%s_stoken_cos.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"points": rcos_curve},
              open(os.path.join(RUNS, "%s_r_cos.json" % args.out_tag), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    logf.close()
    print(json.dumps({"steps": step, "early_stop": early, "final_top1_wo": t1o,
                      "final_top1_wv": t1v, "s_R_init": s_R_init, "last": last},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
