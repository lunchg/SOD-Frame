"""P5d3a counterfactual 3: freeze the token_soft write, train 4800 steps from ckpt_p5c1.

Frozen: all write-interface parameters (wq_t / wk_t / wv_t / q_slot / w_bias and the
legacy w_init / b_init / s_init / wk_w / wv_w) plus the S0 normaliser rmsnorm_s0.weight.
Trainable: backbone (always frozen), recurrence (slot QKV, wg, rmsnorm, e_id, qk_gamma,
rmsnorm_s0 frozen), readout (wq_r / wv_r / wo_r / alpha_r), stop head.

Loss: P5c1 loss  CE + 0.5*(H(E)-1.4)^2 + 0.1*L_div  (config as requested: token_soft,
slot QKV, RMSNorm, QK-Norm, multiplicative identity, B=1/T<=384/bf16/4800 steps/seed 0).

Monitoring every 50 steps: CE, H(E), L_div, cross-sample cos S0/S4/S8 (flattened) and
per-slot mean_pairwise_cos(S0), rank(S8) on the [8,128] SVD (>1% of max), ||dS_k||_2,
W_q/W_k/W_v param cos, write_collapse_warning (rank(S8)<2 or slot cos(S0)>0.95).

Output: ckpt_p5d3a_frozen_write.pt, runs/p5d3a_frozen_write.json (curves + dev eval).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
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
H_TARGET = 1.4

WRITE_PARAMS = ["wq_t.weight", "wk_t.weight", "wv_t.weight", "q_slot", "w_bias.weight",
                "w_init.weight", "b_init", "s_init", "wk_w.weight", "wv_w.weight",
                "rmsnorm_s0.weight"]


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
    A = np.stack(states)                       # [n,8,128]
    A = A / (np.linalg.norm(A, axis=2, keepdims=True) + 1e-12)
    n = A.shape[0]
    vals = []
    for i in range(A.shape[1]):
        C = A[:, i, :] @ A[:, i, :].T
        vals.append(float((C.sum() - n) / (n * (n - 1))))
    return float(np.mean(vals)), [round(v, 4) for v in vals]


def rank_of(mat, frac=0.01):
    s = np.linalg.svd(mat, compute_uv=False)
    return int((s > frac * s[0]).sum()) if s[0] > 0 else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--ent-target", type=float, default=H_TARGET)
    ap.add_argument("--mon-n", type=int, default=16)
    ap.add_argument("--out-tag", default="p5d3a_frozen_write")
    ap.add_argument("--no-freeze", action="store_true")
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

    frozen_names = []
    if not args.no_freeze:
        named = dict(sq.sea.named_parameters())
        for nm in WRITE_PARAMS:
            if nm in named:
                named[nm].requires_grad_(False)
                frozen_names.append(nm)
    params = [p for p in sq.sea.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    print("frozen write params:", frozen_names, flush=True)
    print("trainable tensors: %d (%.1f%% of sea params)"
          % (len(params), 100.0 * sum(p.numel() for p in params)
             / sum(p.numel() for p in sq.sea.parameters())), flush=True)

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
        """No-grad states for the monitor cache: cos curves + rank(S8) + ||dS||."""
        s0, s4, s8 = [], [], []
        ranks, dn = [], {k: [] for k in range(1, K + 1)}
        with torch.no_grad():
            for m in mon:
                S0 = sq.sea.write_state(m["Hf"], m["pm"])
                _, Es, states = sq.sea._recur(S0, collect_states=True)
                s0.append(states[0][0].float().cpu().numpy())
                s4.append(states[4][0].float().cpu().numpy() if K >= 4
                          else states[K][0].float().cpu().numpy())
                s8.append(states[K][0].float().cpu().numpy())
                ranks.append(rank_of(s8[-1]))
                for k in range(1, K + 1):
                    dn[k].append(float((states[k] - states[k - 1]).float().norm()))
        sc0, per0 = slot_cos(s0)
        return {"flat_cos": {"S0": round(flat_cos(s0), 5), "S4": round(flat_cos(s4), 5),
                             "S8": round(flat_cos(s8), 5)},
                "slot_cos_S0": round(sc0, 5), "slot_cos_S0_per_slot": per0,
                "rank_S8_mean": round(float(np.mean(ranks)), 3),
                "step_norm": {str(k): {"mean": round(float(np.mean(dn[k])), 5),
                                       "std": round(float(np.std(dn[k])), 5)}
                              for k in range(1, K + 1)},
                "write_collapse_warning": bool(np.mean(ranks) < 2 or sc0 > 0.95)}

    init_metrics = state_probe()
    print("init metrics:", json.dumps(init_metrics, ensure_ascii=False), flush=True)

    total = len(train) * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    log_path = os.path.join(RUNS, "train_%s.jsonl" % args.out_tag)
    logf = open(log_path, "w", encoding="utf-8")
    records, curve = [], []
    t0 = time.time()
    step = 0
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
            sq.enable_sea(pm)
            out = sq.forward(ids, labels=labels)
            ce = out.loss
            H = entropy(sq.last_E_grad)
            l_ent = 0.5 * (H - args.ent_target) ** 2
            l_div = slot_div(sq.last_S)
            loss = ce + l_ent + 0.1 * l_div
            loss.backward()
            gnorm = sum(float(pr.grad.detach().norm() ** 2) for pr in params
                        if pr.grad is not None) ** 0.5
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sq.last_E_grad = None
            sq.last_S = None
            step += 1
            if step % args.log_every == 0 or step == 1:
                met = state_probe()
                rec = {"step": step, "epoch": epoch,
                       "ce": round(float(ce.detach()), 5),
                       "H_E": round(float(H.detach()), 5),
                       "L_ent": round(float(l_ent.detach()), 5),
                       "L_div": round(float(l_div.detach()), 5),
                       "wq_cos": round(param_cos(sq.sea.wq_slot), 5),
                       "wk_cos": round(param_cos(sq.sea.wk_slot), 5),
                       "wv_cos": round(param_cos(sq.sea.wv_slot), 5),
                       "gate": round(sq.sea.gate_value(), 5),
                       "qk_gamma": round(float(sq.sea.qk_gamma.detach()), 5),
                       "sea_grad_norm": round(gnorm, 5),
                       "elapsed_s": round(time.time() - t0, 1)}
                rec.update(met)
                records.append(rec)
                curve.append({"step": step, "flat_cos": met["flat_cos"],
                              "slot_cos_S0": met["slot_cos_S0"],
                              "rank_S8_mean": met["rank_S8_mean"],
                              "write_collapse_warning": met["write_collapse_warning"]})
                logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                logf.flush()
                print("step %d ce %.4f H %.3f div %.4f cos %.3f/%.3f/%.3f slot0 %.3f "
                      "rank8 %.2f%s"
                      % (step, rec["ce"], rec["H_E"], rec["L_div"],
                         met["flat_cos"]["S0"], met["flat_cos"]["S4"], met["flat_cos"]["S8"],
                         met["slot_cos_S0"], met["rank_S8_mean"],
                         "  [write_collapse]" if met["write_collapse_warning"] else ""),
                      flush=True)
            if step >= total:
                break
        if step >= total:
            break

    ckpt_path = os.path.join(RUNS, "ckpt_%s.pt" % args.out_tag)
    torch.save({"sea": sq.sea.state_dict(),
                "config": {"write_mode": "token_soft", "update_mode": "p5c1",
                           "use_rmsnorm": True, "qk_norm": True, "use_s0_norm": True,
                           "K": K, "insert_layer": 12, "h_target": args.ent_target,
                           "frozen_write": not args.no_freeze,
                           "frozen_params": frozen_names,
                           "loss": {"ce": 1.0, "ent": 0.5, "div": 0.1},
                           "steps": step, "seed": 0, "lr": args.lr,
                           "init": "ckpt_p5c1.pt"}}, ckpt_path)
    final_metrics = state_probe()
    json.dump({"steps": step, "elapsed_s": round(time.time() - t0, 1),
               "checkpoint": ckpt_path, "log": log_path,
               "frozen_write": not args.no_freeze, "frozen_params": frozen_names,
               "ent_target": args.ent_target, "lr": args.lr,
               "init_metrics": init_metrics, "final_metrics": final_metrics,
               "curve": curve,
               "warnings": [c for c in curve if c["write_collapse_warning"]]},
              open(os.path.join(RUNS, "%s.json" % args.out_tag), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    logf.close()

    # ---------------- dev eval (sea, 24 tokens) ----------------
    def norm(s):
        s = s.strip().lower()
        s = re.sub(r"\s+", "", s)
        return s.rstrip("。.!?；;，,")

    sq.disable_sea()
    correct, by_steps = 0, {}
    for it in dev:
        text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                       tokenize=False, add_generation_prompt=True)
        ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
        sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
        gen = sq.generate_greedy(ids, max_new_tokens=24, eos_id=tok.eos_token_id,
                                  use_sea=True)
        sq.disable_sea()
        pred = tok.decode(gen[0], skip_special_tokens=True)
        ok = norm(pred) == norm(it["answer"])
        correct += int(ok)
        by_steps.setdefault(int(it["steps"]), [0, 0])
        by_steps[int(it["steps"])][0] += int(ok)
        by_steps[int(it["steps"])][1] += 1
    dev_res = {"n": len(dev), "accuracy": correct / len(dev),
               "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                            for k, v in sorted(by_steps.items())}}
    d = json.load(open(os.path.join(RUNS, "%s.json" % args.out_tag), encoding="utf-8"))
    d["dev"] = dev_res
    json.dump(d, open(os.path.join(RUNS, "%s.json" % args.out_tag), "w",
                      encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"steps": step, "dev": dev_res, "final": final_metrics},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
