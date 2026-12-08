"""P5d2c1 training: anti-degeneration retune of P5d2b.

Init: ckpt_p5c1.pt (NOT ckpt_p5d2b.pt), strict=False. write=token_soft,
update=p5c1, RMSNorm, slot-specific QKV, multiplicative identity,
qk_norm=True, use_s0_norm=True. Backbone frozen; only the sea block trains.

Only three loss changes vs P5d2b (architecture untouched):
    L = CE(S_K)
      + 0.1  * CE(S_{K-1})                          # was 0.3
      + 0.01 * mean_{k=1..K-2} KL(P(S_K)||P(S_k))   # was 0.1
      + 0.5  * (H(E) - 1.95)^2                      # was (H(E)-1.4)^2
      + 0.1  * L_div

Monitoring adds per-step state update norms ||dS_k||_2 = ||S_k - S_{k-1}||_2,
cross-sample cos (S0/S4/S8, online estimate on the fixed monitor cache), and a
stagnation rule: if mean ||dS_k||_2 (k>=4) < 0.01 for two consecutive 50-step
log points -> record stagnation_warning and decay the LR by 0.5 (max twice,
>=200 steps apart); training continues.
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
W_MAIN = 1.0
W_CE_AUX = 0.3
W_KL = 0.1
W_ENT = 0.5
W_DIV = 0.1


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
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--kl-ks", default="1,2")
    ap.add_argument("--no-kl", action="store_true")
    ap.add_argument("--mon-n", type=int, default=16)
    ap.add_argument("--ent-weight", type=float, default=W_ENT)
    ap.add_argument("--ent-target", type=float, default=1.95)
    ap.add_argument("--kl-weight", type=float, default=0.01)
    ap.add_argument("--ce-aux-weight", type=float, default=0.1)
    ap.add_argument("--div-weight", type=float, default=W_DIV)
    ap.add_argument("--init-from", default="ckpt_p5c1.pt")
    ap.add_argument("--out-tag", default="p5d2c1")
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    kl_idx = [] if args.no_kl else [int(x) for x in args.kl_ks.split(",") if x.strip()]
    kl_idx = [k for k in kl_idx if 1 <= k <= K - 2]

    os.makedirs(RUNS, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    train = load_jsonl(os.path.join(DATA, "train.jsonl"))
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", insert_layer=12, K=K,
                 local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, args.init_from), map_location="cuda")
    missing = sq.sea.load_state_dict(ck["sea"], strict=False)
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sq.sea.qk_norm = True          # P5d2a fix, required by spec
    sq.sea.use_s0_norm = True
    sq.set_rot(False)
    params = sq.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    print("loaded %s; missing=%s unexpected=%s"
          % (args.init_from, list(missing.missing_keys),
             list(missing.unexpected_keys)), flush=True)

    # ---------------- fixed monitoring cache (dev[:mon_n], H cached) ----------------
    mon = []
    for it in dev[:args.mon_n]:
        p, a = encode(tok, it)
        assert len(p) + len(a) <= 384
        ids = torch.tensor([p + a], device=sq.device)
        labels = torch.tensor([[-100] * len(p) + a], device=sq.device)
        pm = torch.zeros_like(ids, dtype=torch.bool)
        pm[:, :len(p)] = True
        sq.disable_sea()
        sq.capture_hidden = True
        with torch.no_grad():
            sq.forward(ids)
        H = sq.captured_H
        sq.captured_H = None
        sq.capture_hidden = False
        mon.append({"ids": ids, "labels": labels, "pm": pm, "Hf": H.float(),
                    "steps": int(it["steps"])})

    def pred_pos_of(labels):
        pos = (labels[0] != -100).nonzero(as_tuple=True)[0]
        return pos.to(sq.device), (pos - 1).to(sq.device)

    def measure_step_ce():
        """No-grad CE(S_1..S_K), step1 logits range, H(E) over the monitoring cache."""
        ces = [0.0] * (K + 1)
        rng1, hent = [], []
        with torch.no_grad():
            for m in mon:
                sq.enable_sea(m["pm"])      # hook must be active for inject_R
                S0 = sq.sea.write_state(m["Hf"], m["pm"])
                _, _, states = sq.sea._recur(S0, collect_states=True)
                for k in range(1, K + 1):
                    sq.inject_R = sq.sea.readout(m["Hf"], states[k])
                    o = sq.forward(m["ids"], labels=m["labels"])
                    ces[k] += float(o.loss)
                sq.inject_R = None
                S0b = sq.sea.write_state(m["Hf"], m["pm"])
                _, Es, logits = sq.sea._recur(S0b, collect_logits=True)
                rng1.append(float(logits[0].max() - logits[0].min()))
                hent.append(float(entropy(Es)))
        n = len(mon)
        return ([round(c / n, 5) for c in ces[1:]], round(float(np.mean(rng1)), 5),
                round(float(np.mean(hent)), 5))

    def measure_cross_cos():
        """Online cross-sample cos at S0/S4/S8 on the fixed monitor cache."""
        rows = {0: [], 4: [], 8: []}
        with torch.no_grad():
            for m in mon:
                S0 = sq.sea.write_state(m["Hf"], m["pm"])
                _, _, st = sq.sea._recur(S0, collect_states=True, n_steps=8)
                for k in rows:
                    v = st[k][0].float().reshape(-1)
                    rows[k].append((v / (v.norm() + 1e-12)).cpu().numpy())
        out = {}
        for k, vs in rows.items():
            M = np.stack(vs)
            C = M @ M.T
            n = C.shape[0]
            out["S%d" % k] = round(float((C.sum() - n) / (n * (n - 1))), 5)
        return out

    ce_init, rng_init, hent_init = measure_step_ce()
    cos_init = measure_cross_cos()
    print("init step CE S1..S%d:" % K, ce_init, "step1 range", rng_init,
          "H(E)", hent_init, "cross cos", cos_init, flush=True)

    total = len(train) * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    log_path = os.path.join(RUNS, "train_%s.jsonl" % args.out_tag)
    logf = open(log_path, "w", encoding="utf-8")
    wq_snaps = []
    records = []
    curve = []
    stag_events = []
    sn_buf = {k: [] for k in range(1, K + 1)}
    stag_count = 0
    lr_decays = 0
    last_decay_step = -(10 ** 9)
    t0 = time.time()
    step = 0
    last = {}
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.Random(1000 + epoch).shuffle(order)
        for si in order:
            if step >= total:
                break
            it = train[si]
            n_steps_task = int(it["steps"])
            aux_idx = min(K - 1, n_steps_task)
            p, a = encode(tok, it)
            ids = torch.tensor([p + a], device=sq.device)
            labels = torch.tensor([[-100] * len(p) + a], device=sq.device)
            pm = torch.zeros_like(ids, dtype=torch.bool)
            pm[:, :len(p)] = True
            ans_pos, ppos = pred_pos_of(labels)

            # ---- main pass: CE(S_K) ----
            sq.capture_hidden = True
            sq.enable_sea(pm)
            out = sq.forward(ids, labels=labels)
            H = sq.captured_H
            sq.captured_H = None
            sq.capture_hidden = False
            Hf = H.float()
            ce_main = out.loss
            if kl_idx:
                logpK = torch.log_softmax(out.logits[0, ppos].float(), dim=-1).detach()
                pK = logpK.exp()
            ce_main_f = float(ce_main.detach())
            (W_MAIN * ce_main).backward()
            del out

            # ---- auxiliary passes: CE(S_{K-1}) and KL(P(S_K)||P(S_k)) ----
            aux_states = sorted(set([aux_idx] + kl_idx))
            ce_aux_f, kl_f = float("nan"), float("nan")
            kl_sum = 0.0
            for idx in aux_states:
                S0 = sq.sea.write_state(Hf, pm)
                _, _, st = sq.sea._recur(S0, collect_states=True, n_steps=idx)
                S_k = st[idx]
                sq.inject_R = sq.sea.readout(Hf, S_k)
                out2 = sq.forward(ids, labels=labels)
                sq.inject_R = None
                term = 0.0
                if idx == aux_idx:
                    term = term + args.ce_aux_weight * out2.loss
                    ce_aux_f = float(out2.loss.detach())
                if idx in kl_idx:
                    logp_k = F.log_softmax(out2.logits[0, ppos].float(), dim=-1)
                    kl = (pK * (logpK - logp_k)).sum(-1).mean()
                    kl_sum += float(kl.detach())
                    term = term + (args.kl_weight / len(kl_idx)) * kl
                term.backward()
                del out2
            if kl_idx:
                kl_f = kl_sum / len(kl_idx)

            # ---- routing entropy band + slot diversity (fresh cheap graph) ----
            S0 = sq.sea.write_state(Hf, pm)
            _, Es, states, rlogits = sq.sea._recur(
                S0, collect_states=True, collect_logits=True)
            snorms = {k: float((states[k] - states[k - 1]).detach().float().norm())
                      for k in range(1, K + 1)}
            for k in range(1, K + 1):
                sn_buf[k].append(snorms[k])
            Hval = entropy(Es)
            l_div = slot_div(states[K])
            l_ent = args.ent_weight * (Hval - args.ent_target) ** 2
            loss_entdiv = l_ent + args.div_weight * l_div
            loss_entdiv.backward()
            rng1 = float(rlogits[0].max().detach() - rlogits[0].min().detach())
            hval_f = float(Hval.detach())
            ldiv_f = float(l_div.detach())
            lent_f = float(l_ent.detach())
            del Es, states, rlogits, loss_entdiv
            sq.last_E_grad = None
            sq.last_S = None

            gnorm = 0.0
            for prm in params:
                if prm.grad is not None:
                    gnorm += float(prm.grad.detach().norm() ** 2)
            gnorm = gnorm ** 0.5
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0 or step == 1:
                ces, rng1m, hent = measure_step_ce()
                wq_mean, _ = param_cos(sq.sea.wq_slot)
                wk_mean, _ = param_cos(sq.sea.wk_slot)
                wv_mean, _ = param_cos(sq.sea.wv_slot)
                per_k = {str(k): {"mean": round(float(np.mean(sn_buf[k])), 6),
                                  "std": round(float(np.std(sn_buf[k])), 6)}
                         for k in range(1, K + 1)}
                allv = [v for k in range(1, K + 1) for v in sn_buf[k]]
                sn_mean = float(np.mean(allv))
                sn_std = float(np.std(allv))
                cos_now = measure_cross_cos()
                lr_now = float(opt.param_groups[0]["lr"])
                k4_mean = float(np.mean(sn_buf[K]))      # k >= 4 (K=4)
                low = bool(k4_mean < 0.01)
                stag_count = stag_count + 1 if low else 0
                decayed = False
                if (stag_count >= 2 and lr_decays < 2
                        and (step - last_decay_step) >= 200):
                    for g in opt.param_groups:
                        g["lr"] = g["lr"] * 0.5
                    lr_decays += 1
                    last_decay_step = step
                    stag_count = 0
                    decayed = True
                    stag_events.append({"step": step, "type": "stagnation_warning",
                                        "k4_mean_step_norm": round(k4_mean, 6),
                                        "lr_before": lr_now, "lr_after": lr_now * 0.5,
                                        "decay_index": lr_decays})
                    print("  [stagnation] step %d  ||dS_4||=%.5f  lr %.2e -> %.2e"
                          % (step, k4_mean, lr_now, lr_now * 0.5), flush=True)
                curve.append({"step": step, "lr": lr_now,
                              "lr_after_decay": lr_now * 0.5 if decayed else lr_now,
                              "step_norm_mean": round(sn_mean, 6),
                              "step_norm_std": round(sn_std, 6),
                              "per_k": per_k, "cross_sample_cos": cos_now,
                              "stagnation_warning": low})
                sn_buf = {k: [] for k in range(1, K + 1)}
                rec = {
                    "type": "step", "step": step, "epoch": epoch,
                    "ce_main": round(ce_main_f, 5),
                    "ce_aux": None if np.isnan(ce_aux_f) else round(ce_aux_f, 5),
                    "aux_idx": aux_idx, "task_steps": n_steps_task,
                    "kl": None if np.isnan(kl_f) else round(kl_f, 5),
                    "H_E": round(hval_f, 5), "L_ent": round(lent_f, 5),
                    "L_div": round(ldiv_f, 5),
                    "step1_logit_range": round(rng1, 5),
                    "ce_S": ces,          # [CE(S_1)..CE(S_K)] over mon cache
                    "step1_range_mon": rng1m, "H_E_mon": hent,
                    "wq_cos_mean": round(wq_mean, 5),
                    "wk_cos_mean": round(wk_mean, 5),
                    "wv_cos_mean": round(wv_mean, 5),
                    "gate": round(sq.sea.gate_value(), 5),
                    "qk_gamma": round(float(sq.sea.qk_gamma.detach()), 5),
                    "wo_r_norm": round(float(sq.sea.wo_r.weight.detach().norm()), 5),
                    "sea_grad_norm": round(gnorm, 5),
                    "step_norm": per_k,
                    "step_norm_mean": round(sn_mean, 6),
                    "step_norm_std": round(sn_std, 6),
                    "cross_sample_cos": cos_now,
                    "lr": lr_now,
                    "lr_decays": lr_decays,
                    "stagnation_warning": low,
                    "elapsed_s": round(time.time() - t0, 1),
                }
                records.append(rec)
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                logf.flush()
                print("step %d ce %.4f ceaux %.4f kl %.4f H %.3f div %.4f S1 %.4f SK %.4f "
                      "r1 %.2f wq %.3f g %.3f dS %.4f cos %.3f/%.3f/%.3f lr %.1e%s"
                      % (step, ce_main_f, ce_aux_f, kl_f, hval_f, ldiv_f, ces[0], ces[-1],
                         rng1, wq_mean, float(sq.sea.gate_value()), sn_mean,
                         cos_now["S0"], cos_now["S4"], cos_now["S8"], lr_now,
                         "" if step % (args.log_every * 4) else "  [t=%ds]"
                         % int(time.time() - t0)), flush=True)
                if step % (args.log_every * 20) == 0:
                    _, wq_mat = param_cos(sq.sea.wq_slot)
                    wq_snaps.append((step, wq_mat))
            last = {"ce_main": ce_main_f, "ce_aux": ce_aux_f, "kl": kl_f,
                    "H_E": hval_f, "L_div": ldiv_f}
            if step >= total:
                break
        if step >= total:
            break

    ckpt_path = os.path.join(RUNS, "ckpt_%s.pt" % args.out_tag)
    cos_final = measure_cross_cos()
    torch.save({"sea": sq.sea.state_dict(),
                "config": {"write_mode": "token_soft", "update_mode": "p5c1",
                           "use_rmsnorm": True, "qk_norm": True, "use_s0_norm": True,
                           "K": K, "insert_layer": 12, "h_target": args.ent_target,
                           "loss": {"ce_aux": args.ce_aux_weight, "kl": args.kl_weight,
                                    "kl_ks": kl_idx, "ent": args.ent_weight,
                                    "div": args.div_weight},
                           "steps": step, "seed": 0, "lr": args.lr,
                           "lr_decays": lr_decays, "init": args.init_from}}, ckpt_path)
    ce_final, rng_final, hent_final = measure_step_ce()
    _, wq_final = param_cos(sq.sea.wq_slot)
    np.save(os.path.join(RUNS, "%s_wq_cos_matrix.npy" % args.out_tag), wq_final)
    _, wk_final = param_cos(sq.sea.wk_slot)
    np.save(os.path.join(RUNS, "%s_wk_cos_matrix.npy" % args.out_tag), wk_final)
    _, wv_final = param_cos(sq.sea.wv_slot)
    np.save(os.path.join(RUNS, "%s_wv_cos_matrix.npy" % args.out_tag), wv_final)
    if wq_snaps:
        np.save(os.path.join(RUNS, "%s_wq_snaps.npy" % args.out_tag),
                np.stack([m for _, m in wq_snaps]))

    s1_rise = ce_final[0] - ce_init[0]
    sK_drop = ce_init[-1] - ce_final[-1]
    summary = {
        "steps": step, "epochs": args.epochs, "lr": args.lr,
        "kl_idx": kl_idx, "elapsed_s": round(time.time() - t0, 1),
        "checkpoint": ckpt_path, "log": log_path, "init": args.init_from,
        "ent_target": args.ent_target,
        "loss_weights": {"ce_aux": args.ce_aux_weight, "kl": args.kl_weight,
                         "ent": args.ent_weight, "div": args.div_weight},
        "init_ce_S": ce_init, "final_ce_S": ce_final,
        "delta_ce_S": [round(b - a, 5) for a, b in zip(ce_init, ce_final)],
        "init_step1_range": rng_init, "final_step1_range": rng_final,
        "init_H_E": hent_init, "final_H_E": hent_final,
        "init_cross_sample_cos": cos_init, "final_cross_sample_cos": cos_final,
        "lr_decays": lr_decays, "stagnation_events": stag_events,
        "rule_checks": {
            "S1_ce_rose_above_init": bool(s1_rise > 0.02),
            "S1_rise_pp": round(s1_rise, 5),
            "S1_down_but_SK_not_down": bool(s1_rise < -0.02 and sK_drop <= 0.0),
            "SK_drop": round(sK_drop, 5),
        },
        "last_step_metrics": last,
        "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1),
        "wq_cos_final_mean": float((wq_final.sum() - 8) / 56),
        "log_points": len(records),
    }
    json.dump(summary, open(os.path.join(RUNS, "%s_train_summary.json" % args.out_tag),
                            "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(records, open(os.path.join(RUNS, "%s_step_ce.json" % args.out_tag), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({
        "rule": {"step_norm": "||S_k - S_{k-1}||_2 (Frobenius over [n_slots,d_slot])",
                 "threshold": 0.01, "k_min": 4, "consecutive_log_points": 2,
                 "lr_factor": 0.5, "max_decays": 2, "cooldown_steps": 200,
                 "monitor_cache": "dev[:%d]" % args.mon_n},
        "init_cross_sample_cos": cos_init,
        "final_cross_sample_cos": cos_final,
        "lr_decays": lr_decays,
        "events": stag_events,
        "points": curve,
    }, open(os.path.join(RUNS, "%s_step_norm.json" % args.out_tag), "w",
            encoding="utf-8"), ensure_ascii=False, indent=2)
    logf.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
