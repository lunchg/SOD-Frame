"""P5d1: readout / information diagnostics on ckpt_p5c1 (dev 300, no training, no test).

(1) stratified K scan (reuse p3b_kscan_dev.json from the p5c1 run)
(2) linear probes on S_1..S_8: A=mean-pool[128] Ridge(alpha=1), B=flatten[1024] Ridge with
    alpha chosen by 5-fold CV; train acc + CV mean/std + per-fold
(3) S_k readout with the reuse rule S_k_read = S_min(k,N) (explicit reuse annotation)
(4) step-wise H(E), top-1 share, row-entropy quantiles, pre-softmax logits Var / range
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
KMAX = 8
ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def ridge_fit(X, Y, alpha):
    X = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    d = X.shape[1]
    W = np.linalg.solve(X.T @ X + alpha * np.eye(d), X.T @ Y)
    return W


def acc_of(X, Y, W):
    X = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    pred = (X @ W).argmax(axis=1)
    return float((pred == Y.argmax(axis=1)).mean())


def cv_probe(X, y, alpha, folds=5, seed=0):
    n = X.shape[0]
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    classes = sorted(set(y.tolist()))
    Y = np.zeros((n, len(classes)))
    for i, v in enumerate(y.tolist()):
        Y[i, classes.index(v)] = 1.0
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-6
    Xs = (X - mu) / sd
    fold_acc, preds = [], np.zeros(n)
    for f in range(folds):
        va = idx[f::folds]
        tr = np.array([i for i in idx if i not in set(va.tolist())])
        W = ridge_fit(Xs[tr], Y[tr], alpha)
        Xv = np.concatenate([Xs[va], np.ones((len(va), 1))], axis=1)
        pred = (Xv @ W).argmax(axis=1)
        fold_acc.append(float((pred == Y[va].argmax(axis=1)).mean()))
        preds[va] = pred
    Wfull = ridge_fit(Xs, Y, alpha)
    train_acc = acc_of(Xs, Y, Wfull)
    return {"alpha": alpha, "train_acc": train_acc,
            "cv_acc_mean": float(np.mean(fold_acc)), "cv_acc_std": float(np.std(fold_acc)),
            "folds": fold_acc}


def main():
    d = load_jsonl(os.path.join(RUNS, "train_p5c1_summary.json")) if False else None
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=KMAX, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5c1.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode=cfg.get("write_mode", "token_soft"),
                  update_mode=cfg.get("update_mode", "p5c1"),
                  use_rmsnorm=cfg.get("use_rmsnorm", True))
    sq.set_rot(False)
    sq.sea.eval()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))

    # ---- capture states and logits ----
    feats = {k: {"A": [], "B": []} for k in range(1, KMAX + 1)}
    per_step = {k: [] for k in range(1, KMAX + 1)}   # H, top1, row ent, var, range
    with torch.no_grad():
        for it in dev:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device="cuda")
            sq.disable_sea(); sq.capture_hidden = True
            sq.forward(ids, attention_mask=torch.ones_like(ids))
            H = sq.captured_H
            sq.capture_hidden = False; sq.captured_H = None
            mask = torch.ones(H.shape[:2], dtype=torch.bool, device=H.device)
            S0 = sq.sea.write_state(H.float(), mask)
            S8, Es, states, logits = sq.sea._recur(S0, collect_states=True, collect_logits=True)
            for k in range(1, KMAX + 1):
                S = states[k][0].float()
                feats[k]["A"].append(S.mean(dim=0).cpu().numpy())
                feats[k]["B"].append(S.reshape(-1).cpu().numpy())
                E = Es[k - 1][0].double()
                ent_rows = (-(E.clamp_min(1e-30).log() * E).sum(-1)).cpu().numpy()
                lg = logits[k - 1][0].float()
                per_step[k].append({
                    "H": float(ent_rows.mean()),
                    "top1": float(E.max(dim=-1).values.mean()),
                    "ent_p10": float(np.percentile(ent_rows, 10)),
                    "ent_p50": float(np.percentile(ent_rows, 50)),
                    "ent_p90": float(np.percentile(ent_rows, 90)),
                    "logit_var": float(lg.var()),
                    "logit_range": float(lg.max() - lg.min()),
                })

    # ---- (2) probes ----
    def last_digit(y):
        nums = [int(x) for x in __import__("re").findall(r"-?\d+", y)]
        return (nums[-1] % 10) if nums else 0
    y = np.array([last_digit(it["answer"]) for it in dev])
    task_y = np.array([{"arith": 0, "state": 1, "list": 2}[it["task"]] for it in dev])
    probe = {}
    for k in range(1, KMAX + 1):
        entry = {}
        for scheme in ("A", "B"):
            X = np.stack(feats[k][scheme])
            if scheme == "A":
                r = cv_probe(X, y, alpha=1.0)
                entry["A"] = r
            else:
                best = None
                for a in ALPHAS:
                    rr = cv_probe(X, y, alpha=a)
                    if best is None or rr["cv_acc_mean"] > best["cv_acc_mean"]:
                        best = rr
                entry["B"] = best
        entry["task_probe_A"] = cv_probe(np.stack(feats[k]["A"]), task_y, alpha=1.0)
        probe[str(k)] = entry

    # ---- (3) S_k readout with reuse S_min(k,N) ----
    readout = {}
    reuse_counts = {}
    for k in (1, 2, 4, 8):
        per_step_acc = {}
        reuse = {}
        for it in dev:
            n = it["steps"]
            k_eff = min(k, n)
            reuse[str(n)] = reuse.get(str(n), 0) + (1 if k > n else 0)
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device="cuda")
            sq.sea.K = k_eff
            sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
            with torch.no_grad():
                gen = sq.generate_greedy(ids, max_new_tokens=24, eos_id=tok.eos_token_id,
                                         use_sea=True)
            sq.disable_sea()
            pred = tok.decode(gen[0], skip_special_tokens=True)
            import re as _re
            ok = _re.sub(r"\s+", "", pred.strip().lower()).rstrip("。.!?；;，,") == \
                 _re.sub(r"\s+", "", it["answer"].strip().lower()).rstrip("。.!?;；,，")
            per_step_acc.setdefault(n, [0, 0])
            per_step_acc[n][0] += int(ok)
            per_step_acc[n][1] += 1
        readout[str(k)] = {
            "by_steps": {str(n): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                         for n, v in sorted(per_step_acc.items())},
            "overall": sum(v[0] for v in per_step_acc.values()) / len(dev),
            "reuse_counts": reuse,
        }
        print("readout S%d ok" % k, readout[str(k)]["overall"], flush=True)
    sq.sea.K = KMAX

    # ---- (1) stratified K scan from the p5c1 kscan ----
    ks = json.load(open(os.path.join(RUNS, "p3b_kscan_dev.json"), encoding="utf-8"))
    kscan = {K: {"K": v["K"], "acc": v["accuracy"],
                 "by_steps": {s: round(x["acc"], 4) for s, x in v["by_steps"].items()},
                 "H_E": v["H_E_mean"], "latency_ms": v["latency_ms_mean"]}
             for K, v in ks.items()}

    json.dump(probe, open(os.path.join(RUNS, "p5d1_linear_probe.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(readout, open(os.path.join(RUNS, "p5d1_sk_readout.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({k: {kk: float(np.mean([x[kk] for x in v])) for kk in
                   ("H", "top1", "ent_p10", "ent_p50", "ent_p90", "logit_var", "logit_range")}
               for k, v in per_step.items()},
              open(os.path.join(RUNS, "p5d1_logits_stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump(kscan, open(os.path.join(RUNS, "p5d1_kscan_stratified.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=2)
    print("probe A cv k1/k4/k8:", [probe[str(k)]["A"]["cv_acc_mean"] for k in (1, 4, 8)])
    print("probe B cv k1/k4/k8:", [probe[str(k)]["B"]["cv_acc_mean"] for k in (1, 4, 8)])
    print("step1 logits range:", np.mean([x["logit_range"] for x in per_step[1]]))


if __name__ == "__main__":
    main()
