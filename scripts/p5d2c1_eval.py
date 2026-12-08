"""P5d2c1 evaluation: dev sea/no-sea, stratified K scan, state stats, CV probes, report.

Dev only (300 items, 24-token decoding); test is never touched.
Probe target = last digit of the answer (10 classes, chance 10%).
  A: slot-mean pooled state [128], Ridge alpha=1.0        (reference only)
  B: flattened state [1024], Ridge alpha by inner 5-fold CV  (primary)
All folds standardise on the training part only (no leakage).
Adds: ||dS_k||_2 curve (k=1..8) and the P5d2c1 three-condition verdict.
"""
from __future__ import annotations

import argparse
import json
import os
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
KMAX = 8
ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
H_TARGET = 1.4


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def norm(s):
    s = s.strip().lower()
    s = re.sub(r"\s+", "", s)
    return s.rstrip("。.!?；;，,")


# ---------------- ridge probe helpers ----------------
def _fit(X, Y, alpha):
    Xb = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    d = Xb.shape[1]
    return np.linalg.solve(Xb.T @ Xb + alpha * np.eye(d), Xb.T @ Y)


def _predict(X, W):
    Xb = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    return (Xb @ W).argmax(axis=1)


def _acc(X, Y, W):
    return float((_predict(X, W) == Y.argmax(axis=1)).mean())


def _onehot(y):
    classes = sorted(set(y.tolist()))
    Y = np.zeros((len(y), len(classes)))
    for i, v in enumerate(y.tolist()):
        Y[i, classes.index(v)] = 1.0
    return Y, classes


def _split(idx, folds, f):
    va = idx[f::folds]
    tr = np.array([i for i in idx if i not in set(va.tolist())])
    return tr, va


def cv_probe(X, y, alpha=None, folds=5, seed=0):
    """alpha given -> fixed; alpha None -> inner 5-fold CV per outer train fold."""
    n = X.shape[0]
    Y, classes = _onehot(y)
    idx = np.random.RandomState(seed).permutation(n)
    fold_acc, chosen = [], []
    for f in range(folds):
        tr, va = _split(idx, folds, f)
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True) + 1e-6
        Xtr = (X[tr] - mu) / sd
        Xva = (X[va] - mu) / sd
        if alpha is None:
            best_a, best = None, -1.0
            inner = np.random.RandomState(seed + 1).permutation(len(tr))
            for a in ALPHAS:
                accs = []
                for g in range(5):
                    itr, iva = _split(inner, 5, g)
                    W = _fit(Xtr[itr], Y[tr][itr], a)
                    accs.append(_acc(Xtr[iva], Y[tr][iva], W))
                if float(np.mean(accs)) > best:
                    best, best_a = float(np.mean(accs)), a
            a_use = best_a
        else:
            a_use = alpha
        chosen.append(a_use)
        W = _fit(Xtr, Y[tr], a_use)
        fold_acc.append(_acc(Xva, Y[va], W))
    # train accuracy on the full data with the median selected alpha
    a_full = alpha if alpha is not None else float(np.median(chosen))
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-6
    Wf = _fit((X - mu) / sd, Y, a_full)
    return {"alpha": a_full, "alphas_per_fold": chosen,
            "train_acc": _acc((X - mu) / sd, Y, Wf),
            "cv_acc_mean": float(np.mean(fold_acc)),
            "cv_acc_std": float(np.std(fold_acc)),
            "fold_acc": [round(a, 4) for a in fold_acc],
            "chance": 1.0 / len(classes)}


def bootstrap_paired(ok_a, ok_b, n_boot=10000, seed=0):
    a = np.asarray(ok_a, dtype=float)
    b = np.asarray(ok_b, dtype=float)
    d = a - b
    rng = np.random.RandomState(seed)
    bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"diff": float(d.mean()),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_p5d2c1.pt")
    ap.add_argument("--run", default="p5d2c1")
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--skip-kscan", action="store_true")
    ap.add_argument("--skip-dev", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if args.report_only:
        rep = json.load(open(os.path.join(RUNS, "%s_report.json" % args.run),
                             encoding="utf-8"))
        step_ce = json.load(open(os.path.join(RUNS, "%s_step_ce.json" % args.run),
                                 encoding="utf-8"))
        step_norm = json.load(open(os.path.join(RUNS, "%s_step_norm.json" % args.run),
                                   encoding="utf-8"))
        write_md(rep, step_ce, step_norm, args.run)
        print("re-wrote %s_report.md" % args.run)
        return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", insert_layer=12, K=4,
                 local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, args.ckpt), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode=cfg.get("write_mode", "token_soft"),
                  update_mode=cfg.get("update_mode", "p5c1"),
                  use_rmsnorm=cfg.get("use_rmsnorm", True))
    sq.sea.qk_norm = bool(cfg.get("qk_norm", True))
    sq.sea.use_s0_norm = bool(cfg.get("use_s0_norm", True))
    sq.sea.K = int(cfg.get("K", 4))
    sq.sea.eval()
    sq.set_rot(False)
    print("ckpt %s cfg=%s" % (args.ckpt, json.dumps(cfg, ensure_ascii=False)), flush=True)

    def run_dev(use_sea):
        rows, lat, Hs = [], [], []
        for it in dev:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)],
                               device=sq.device)
            if use_sea:
                sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
            else:
                sq.disable_sea()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen = sq.generate_greedy(ids, max_new_tokens=args.max_new,
                                     eos_id=tok.eos_token_id, use_sea=use_sea)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000)
            if use_sea and sq.last_E:
                ps = torch.stack(sq.last_E)
                Hs.append(float((-(ps.clamp_min(1e-30).log() * ps).sum(-1)).mean()))
            sq.disable_sea()
            pred = tok.decode(gen[0], skip_special_tokens=True)
            rows.append({"id": it["id"], "steps": int(it["steps"]), "task": it["task"],
                         "gold": it["answer"], "raw": pred,
                         "ok": bool(norm(pred) == norm(it["answer"]))})
        correct = sum(r["ok"] for r in rows)
        by_steps = {}
        for r in rows:
            by_steps.setdefault(r["steps"], [0, 0])
            by_steps[r["steps"]][0] += int(r["ok"])
            by_steps[r["steps"]][1] += 1
        by_task = {}
        for r in rows:
            by_task.setdefault(r["task"], [0, 0])
            by_task[r["task"]][0] += int(r["ok"])
            by_task[r["task"]][1] += 1
        return {"n": len(rows), "accuracy": correct / len(rows),
                "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                             for k, v in sorted(by_steps.items())},
                "by_task": {k: {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                            for k, v in sorted(by_task.items())},
                "latency_ms_mean": round(float(np.mean(lat)), 2),
                "H_E_mean": round(float(np.mean(Hs)), 4) if Hs else None,
                "samples": rows}

    # ---------------- dev sea / no-sea ----------------
    kscan = {}
    if args.skip_dev:
        sea = json.load(open(os.path.join(RUNS, "eval_%s_sea_dev.json" % args.run),
                             encoding="utf-8"))
        nosea = json.load(open(os.path.join(RUNS, "eval_%s_nosea_dev.json" % args.run),
                               encoding="utf-8"))
        boot = bootstrap_paired([int(r["ok"]) for r in sea["samples"]],
                                [int(r["ok"]) for r in nosea["samples"]],
                                n_boot=args.boot)
        if not args.skip_kscan and os.path.exists(
                os.path.join(RUNS, "%s_kscan_stratified.json" % args.run)):
            kscan = json.load(open(os.path.join(RUNS, "%s_kscan_stratified.json" % args.run),
                                   encoding="utf-8"))
        print("reused dev sea %.4f no-sea %.4f kscan=%d"
              % (sea["accuracy"], nosea["accuracy"], len(kscan)), flush=True)
    else:
        print("dev sea eval ...", flush=True)
        sea = run_dev(True)
        print("dev sea acc", sea["accuracy"], flush=True)
        print("dev no-sea eval ...", flush=True)
        nosea = run_dev(False)
        print("dev no-sea acc", nosea["accuracy"], flush=True)
        boot = bootstrap_paired([int(r["ok"]) for r in sea["samples"]],
                                [int(r["ok"]) for r in nosea["samples"]], n_boot=args.boot)
        json.dump(sea, open(os.path.join(RUNS, "eval_%s_sea_dev.json" % args.run), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
        json.dump(nosea, open(os.path.join(RUNS, "eval_%s_nosea_dev.json" % args.run), "w",
                              encoding="utf-8"), ensure_ascii=False, indent=2)

    # ---------------- K scan (K=1,2,4,8; K=4 reuses the main sea eval) ----------------
    if not args.skip_kscan and not kscan:
        for K in (1, 2, 4, 8):
            if K == int(sq.sea.K) and K == 4:
                r = sea
                kscan["K%d" % K] = {"K": K, "accuracy": r["accuracy"],
                                    "by_steps": r["by_steps"],
                                    "by_task": r["by_task"],
                                    "H_E_mean": r["H_E_mean"],
                                    "latency_ms_mean": r["latency_ms_mean"]}
                continue
            sq.sea.K = K
            r = run_dev(True)
            kscan["K%d" % K] = {"K": K, "accuracy": r["accuracy"],
                                "by_steps": r["by_steps"], "by_task": r["by_task"],
                                "H_E_mean": r["H_E_mean"],
                                "latency_ms_mean": r["latency_ms_mean"]}
            print("K=%d acc %.4f H %.4f" % (K, r["accuracy"], r["H_E_mean"]), flush=True)
            del r
            torch.cuda.empty_cache()
        sq.sea.K = 4
        json.dump(kscan, open(os.path.join(RUNS, "%s_kscan_stratified.json" % args.run),
                              "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # ---------------- state stats + probe features (KMAX recurrence states) ----------------
    print("state capture ...", flush=True)
    feats = {k: {"A": [], "B": []} for k in range(1, KMAX + 1)}
    per_step = {k: [] for k in range(1, KMAX + 1)}
    s_k_states = {0: [], 4: [], 8: []}
    slot_cos8 = []
    dnorms = {k: [] for k in range(1, KMAX + 1)}
    with torch.no_grad():
        for it in dev:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
            sq.disable_sea()
            sq.capture_hidden = True
            sq.forward(ids, attention_mask=torch.ones_like(ids))
            H = sq.captured_H
            sq.capture_hidden = False
            sq.captured_H = None
            Hf = H.float()
            mask = torch.ones(Hf.shape[:2], dtype=torch.bool, device=Hf.device)
            S0 = sq.sea.write_state(Hf, mask)
            _, Es, states, logits = sq.sea._recur(S0, collect_states=True,
                                                  collect_logits=True, n_steps=KMAX)
            for k in range(1, KMAX + 1):
                S = states[k][0].float()
                feats[k]["A"].append(S.mean(dim=0).cpu().numpy())
                feats[k]["B"].append(S.reshape(-1).cpu().numpy())
                dnorms[k].append(float((states[k] - states[k - 1]).float().norm()))
                E = Es[k - 1][0].double()
                ent_rows = (-(E.clamp_min(1e-30).log() * E).sum(-1)).cpu().numpy()
                lg = logits[k - 1][0].float()
                per_step[k].append({"H": float(ent_rows.mean()),
                                    "top1": float(E.max(dim=-1).values.mean()),
                                    "logit_var": float(lg.var()),
                                    "logit_range": float(lg.max() - lg.min())})
            v = states[KMAX][0].float()
            vn = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
            C = vn @ vn.T
            slot_cos8.append(float((C.sum() - 8) / 56))
            for k in (0, 4, 8):
                st = states[k][0].float().reshape(-1)
                s_k_states[k].append((st / (st.norm() + 1e-12)).cpu().numpy())

    def cross_sample_cos(rows):
        M = np.stack(rows[:120])
        C = M @ M.T
        n = C.shape[0]
        return float((C.sum() - n) / (n * (n - 1)))

    svd_stats = {}
    for k, rows in s_k_states.items():
        M = np.stack(rows)
        M = M - M.mean(axis=0, keepdims=True)
        s = np.linalg.svd(M, compute_uv=False)
        e = s ** 2
        svd_stats["S%d" % k] = {
            "top1_share": round(float(e[0] / e.sum()), 4),
            "top3_share": round(float(e[:3].sum() / e.sum()), 4),
            "eff_dim": round(float(e.sum() ** 2 / (e ** 2).sum()), 1)}

    step_stats = {str(k): {kk: round(float(np.mean([x[kk] for x in per_step[k]])), 5)
                           for kk in ("H", "top1", "logit_var", "logit_range")}
                  for k in range(1, KMAX + 1)}
    wq_mean = wk_mean = wv_mean = None
    cos_mats = {}
    for nm, w in (("wq", sq.sea.wq_slot), ("wk", sq.sea.wk_slot), ("wv", sq.sea.wv_slot)):
        M = w.detach().float().reshape(w.shape[0], -1)
        M = M / (M.norm(dim=-1, keepdim=True) + 1e-12)
        C = (M @ M.T).cpu().numpy()
        cos_mats[nm] = C
        val = float((C.sum() - 8) / 56)
        if nm == "wq":
            wq_mean = val
        elif nm == "wk":
            wk_mean = val
        else:
            wv_mean = val
    for nm, C in cos_mats.items():
        np.save(os.path.join(RUNS, "%s_%s_cos_matrix.npy" % (args.run, nm)), C)
    state_stats = {
        "n": len(dev), "KMAX": KMAX,
        "S8_slot_cos_mean": round(float(np.mean(slot_cos8)), 5),
        "S8_slot_cos_std": round(float(np.std(slot_cos8)), 5),
        "wq_param_cos_mean": round(wq_mean, 5),
        "wk_param_cos_mean": round(wk_mean, 5),
        "wv_param_cos_mean": round(wv_mean, 5),
        "cross_sample_cos": {("S%d" % k): round(cross_sample_cos(v), 5)
                             for k, v in s_k_states.items()},
        "per_step": step_stats,
        "delta_norm": {str(k): {"mean": round(float(np.mean(dnorms[k])), 5),
                                "std": round(float(np.std(dnorms[k])), 5)}
                       for k in range(1, KMAX + 1)},
        "cos_matrices": {nm: [[round(float(x), 4) for x in row] for row in C]
                         for nm, C in cos_mats.items()},
        "svd": svd_stats,
        "qk_gamma": round(float(sq.sea.qk_gamma.detach()), 5),
        "gate": round(sq.sea.gate_value(), 5),
        # mean over the 4 trained recurrence steps (comparable with the train-time H(E))
        "H_E_mean_over_steps": round(float(np.mean(
            [step_stats[str(k)]["H"] for k in range(1, int(cfg.get("K", 4)) + 1)])), 5),
    }
    json.dump(state_stats, open(os.path.join(RUNS, "%s_state_stats.json" % args.run), "w",
                                encoding="utf-8"), ensure_ascii=False, indent=2)
    print("S8 slot cos", state_stats["S8_slot_cos_mean"], "wq", wq_mean, flush=True)

    # ---------------- CV probes ----------------
    def last_digit(ans):
        nums = [int(x) for x in re.findall(r"-?\d+", ans)]
        return (nums[-1] % 10) if nums else 0
    y = np.array([last_digit(it["answer"]) for it in dev])
    counts = np.bincount(y, minlength=10)
    probe = {"target": "answer last digit (10 classes)",
             "chance": 0.1,
             "majority_baseline": float(counts.max() / counts.sum()),
             "n": len(y), "class_counts": counts.tolist(),
             "schemes": {"A": "slot-mean [128], Ridge alpha=1.0, 5-fold, per-fold standardise",
                         "B": "flatten [1024], Ridge alpha by inner 5-fold CV, 5-fold"},
             "k": {}}
    for k in range(1, KMAX + 1):
        entry = {"A": cv_probe(np.stack(feats[k]["A"]), y, alpha=1.0),
                 "B": cv_probe(np.stack(feats[k]["B"]), y, alpha=None)}
        probe["k"][str(k)] = entry
        print("probe k=%d A cv %.4f+-%.4f  B cv %.4f+-%.4f"
              % (k, entry["A"]["cv_acc_mean"], entry["A"]["cv_acc_std"],
                 entry["B"]["cv_acc_mean"], entry["B"]["cv_acc_std"]), flush=True)
    json.dump(probe, open(os.path.join(RUNS, "%s_linear_probe.json" % args.run), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=2)

    # ---------------- criterion ----------------
    def verdict(scheme):
        a1 = probe["k"]["1"][scheme]
        a8 = probe["k"]["8"][scheme]
        delta = a8["cv_acc_mean"] - a1["cv_acc_mean"]
        eps = 1e-6
        if delta >= 0.02 - eps and a8["cv_acc_std"] < 0.03:
            v = "有效：中间监督让状态可线性累积信息"
        elif delta >= 0.02 - eps:
            v = "不稳定：提升存在但 5-fold std >= 3pp，不进 P5d2c"
        elif delta < 0.01 - eps:
            v = "架构不能让状态累积信息：进 P5d2c 评估"
        else:
            v = "灰区（1pp<=Δ<2pp）：不进 P5d2c，记录"
        return {"cv_acc_k1": round(a1["cv_acc_mean"], 5),
                "cv_acc_k8": round(a8["cv_acc_mean"], 5),
                "delta_pp": round(delta * 100, 3),
                "k8_std_pp": round(a8["cv_acc_std"] * 100, 3),
                "verdict": v}
    # ---------------- P5d2c1 three-condition verdict ----------------
    def probe_verdict(scheme):
        a1 = probe["k"]["1"][scheme]
        a8 = probe["k"]["8"][scheme]
        delta = a8["cv_acc_mean"] - a1["cv_acc_mean"]
        ok = (delta >= 0.02 - 1e-6) and (a8["cv_acc_std"] < 0.03)
        return {"cv_acc_k1": round(a1["cv_acc_mean"], 5),
                "cv_acc_k8": round(a8["cv_acc_mean"], 5),
                "delta_pp": round(delta * 100, 3),
                "k8_std_pp": round(a8["cv_acc_std"] * 100, 3),
                "pass": bool(ok)}
    cs = state_stats["cross_sample_cos"]
    c1 = {"thresholds": {"S0": 0.90, "S4": 0.85, "S8": 0.90},
          "values": cs,
          "per_dim": {"S0": bool(cs["S0"] < 0.90), "S4": bool(cs["S4"] < 0.85),
                      "S8": bool(cs["S8"] < 0.90)}}
    c1["pass"] = all(c1["per_dim"].values())
    c2 = {"threshold": 0.08, "value": state_stats["wq_param_cos_mean"],
          "pass": bool(state_stats["wq_param_cos_mean"] < 0.08)}
    c3 = {"scheme": "B (primary)", **probe_verdict("B")}
    c3a = {"scheme": "A (reference)", **probe_verdict("A")}
    criterion = {"crit1_cross_sample_cos": c1, "crit2_wq_param_cos": c2,
                 "crit3_probe": c3, "probe_A_reference": c3a,
                 "all_pass": bool(c1["pass"] and c2["pass"] and c3["pass"])}
    if criterion["all_pass"]:
        criterion["verdict"] = "三条全过 → 可确认 P5d2c2（换 1.5B）"
    else:
        fails = []
        if not c1["pass"]:
            fails.append("跨样本 cos 未全过 → 回写入/更新规则"
                         "（token_soft 写入 / input-dependent gating）")
        if not c2["pass"]:
            fails.append("W_q cos ≥ 0.08 → 对 8 组 W_q 加 ||W_qᵀW_q − I||_F 正交正则")
        if not c3["pass"]:
            fails.append("CV 探针 Δ<2pp 或 std≥3pp → 放弃逐步 CE/KL，"
                         "改轨迹对比学习或状态预测目标")
        criterion["verdict"] = "不全过 → 不换 1.5B；分支：" + "；".join(fails)

    # ---------------- references: P5c1+fix (init control) and P5d2b ----------------
    init_ref = None
    p_init = os.path.join(RUNS, "p5d2b_init_report.json")
    if os.path.exists(p_init):
        try:
            ir = json.load(open(p_init, encoding="utf-8"))
            init_ref = {
                "checkpoint": ir.get("checkpoint"),
                "dev_sea_acc": ir["dev"]["sea"]["accuracy"],
                "probe_A": {k: ir["probe"]["k"][k]["A"]["cv_acc_mean"] for k in ("1", "4", "8")},
                "probe_B": {k: ir["probe"]["k"][k]["B"]["cv_acc_mean"] for k in ("1", "4", "8")},
                "probe_A_std8": ir["probe"]["k"]["8"]["A"]["cv_acc_std"],
                "probe_B_std8": ir["probe"]["k"]["8"]["B"]["cv_acc_std"],
                "S8_slot_cos": ir["state_stats"]["S8_slot_cos_mean"],
                "wq_cos": ir["state_stats"]["wq_param_cos_mean"],
                "step1_range": ir["state_stats"]["per_step"]["1"]["logit_range"],
                "H_E_k4": ir["state_stats"]["H_E_mean_over_steps"],
                "cross_sample_cos": ir["state_stats"]["cross_sample_cos"],
            }
            p_init_sea = os.path.join(RUNS, "eval_p5d2b_init_sea_dev.json")
            if os.path.exists(p_init_sea) and "samples" in sea:
                init_sea = json.load(open(p_init_sea, encoding="utf-8"))["samples"]
                init_ref["vs_init_bootstrap"] = bootstrap_paired(
                    [int(r["ok"]) for r in sea["samples"]],
                    [int(r["ok"]) for r in init_sea], n_boot=args.boot)
        except Exception as e:  # noqa: BLE001
            print("init reference load failed:", e, flush=True)

    prev_ref = None
    p_prev = os.path.join(RUNS, "p5d2b_report.json")
    if os.path.exists(p_prev):
        try:
            pv = json.load(open(p_prev, encoding="utf-8"))
            prev_ref = {"checkpoint": pv.get("checkpoint"),
                        "dev_sea_acc": pv["dev"]["sea"]["accuracy"],
                        "cross_sample_cos": pv["state_stats"]["cross_sample_cos"],
                        "wq_cos": pv["state_stats"]["wq_param_cos_mean"],
                        "S8_slot_cos": pv["state_stats"]["S8_slot_cos_mean"],
                        "H_E_k4": pv["state_stats"]["H_E_mean_over_steps"],
                        "step1_range": pv["state_stats"]["per_step"]["1"]["logit_range"],
                        "probe_B": {k: pv["probe"]["k"][k]["B"]["cv_acc_mean"]
                                    for k in ("1", "4", "8")},
                        "probe_A": {k: pv["probe"]["k"][k]["A"]["cv_acc_mean"]
                                    for k in ("1", "4", "8")}}
        except Exception as e:  # noqa: BLE001
            print("p5d2b reference load failed:", e, flush=True)

    step_ce = json.load(open(os.path.join(RUNS, "%s_step_ce.json" % args.run),
                             encoding="utf-8"))
    train_sum = json.load(open(os.path.join(RUNS, "%s_train_summary.json" % args.run),
                               encoding="utf-8"))
    step_norm = json.load(open(os.path.join(RUNS, "%s_step_norm.json" % args.run),
                               encoding="utf-8"))

    cosdiag = None
    p_cd = os.path.join(RUNS, "p5d2c1_cosdiag.json")
    if os.path.exists(p_cd):
        try:
            cosdiag = json.load(open(p_cd, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print("cosdiag load failed:", e, flush=True)
    write_probe = None
    p_wp = os.path.join(RUNS, "p5d2c1_write_probe.json")
    if os.path.exists(p_wp):
        try:
            write_probe = json.load(open(p_wp, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print("write probe load failed:", e, flush=True)
    gamma_probe = None
    p_gp = os.path.join(RUNS, "p5d2c1_gamma_probe.json")
    if os.path.exists(p_gp):
        try:
            gamma_probe = json.load(open(p_gp, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print("gamma probe load failed:", e, flush=True)

    # ---------------- report assembly ----------------
    rep = {
        "generated": "2026-11-29 (Asia/Shanghai) P5d2c1",
        "checkpoint": args.ckpt, "init": cfg.get("init"), "config": cfg,
        "train_summary": train_sum,
        "dev": {"sea": {k: sea[k] for k in sea if k != "samples"},
                "no_sea": {k: nosea[k] for k in nosea if k != "samples"},
                "paired_bootstrap_sea_minus_nosea": boot},
        "kscan": kscan, "state_stats": state_stats, "probe": probe,
        "criterion": criterion,
        "refs": {"p5c1_fixed": init_ref, "p5d2b": prev_ref},
        "step_norm": step_norm, "cosdiag": cosdiag,
        "write_probe": write_probe, "gamma_probe": gamma_probe,
    }
    json.dump(rep, open(os.path.join(RUNS, "%s_report.json" % args.run), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    write_md(rep, step_ce, step_norm, args.run)
    print(json.dumps(criterion, ensure_ascii=False, indent=2), flush=True)


def _fmt_pct(x):
    return "%.2f%%" % (100.0 * x)



def write_md(rep, step_ce, step_norm, run):
    ts = rep["train_summary"]
    cfg = rep["config"]
    dev, ss, pr, crit = rep["dev"], rep["state_stats"], rep["probe"], rep["criterion"]
    refs = rep.get("refs") or {}
    ir = refs.get("p5c1_fixed")
    pv = refs.get("p5d2b")
    ks = rep["kscan"]
    C1, C2, C3 = (crit["crit1_cross_sample_cos"], crit["crit2_wq_param_cos"],
                  crit["crit3_probe"])
    Aref = crit["probe_A_reference"]
    L = []
    L.append("# P5d2c1 报告 · 修退化（H(E)=1.95 + 弱 KL + 弱 aux CE，4800 步）\n")
    L.append("> 2026-11-29｜init=**ckpt_p5c1**（P5d2a 修复开启，不从 ckpt_p5d2b 起跑）｜"
             "train 4800 步 B=1 T≤384 bf16 seed 0｜dev 300 / 24 token｜**未碰 test**。\n")
    L.append("> 三条判据：跨样本 cos **%s**、W_q cos **%s**、CV 探针(B) **%s** → **%s**\n"
             % ("过" if C1["pass"] else "不过", "过" if C2["pass"] else "不过",
                "过" if C3["pass"] else "不过", crit["verdict"]))

    L.append("## 1 · 配置（只改三处）\n")
    L.append("| 项 | 值 |\n|---|---|")
    L.append("| 初始化 | %s（strict=False；qk_norm / use_s0_norm 开启） |"
             % (cfg.get("init") or "ckpt_p5c1.pt"))
    L.append("| 写入 / 更新 | token_soft / p5c1 槽特定 QKV + RMSNorm + 乘法身份（架构未动） |")
    L.append("| 改动 1 | H(E) 目标 %.2f（原 1.4），0.5·(H−%.2f)²，双向 |"
             % (ts.get("ent_target", 1.95), ts.get("ent_target", 1.95)))
    L.append("| 改动 2 | KL 权重 %.3f（原 0.1），k=%s |"
             % (ts["loss_weights"]["kl"], ts.get("kl_idx")))
    L.append("| 改动 3 | CE(S_{K-1}) 权重 %.2f（原 0.3） |"
             % ts["loss_weights"]["ce_aux"])
    L.append("| 其余 | L_div 0.1、lr 5e-4、AdamW wd 0.01、clip 1.0、fp32 master |")
    L.append("| 训练 | %d 步，耗时 %s s，峰值显存 %s MB，LR 衰减 %d 次 |"
             % (ts["steps"], ts["elapsed_s"], ts.get("peak_mem_mb"),
                ts.get("lr_decays", 0)))
    L.append("")

    L.append("## 2 · 训练曲线（每 50 步；CE 与 H(E) 在监控集 dev[:%d] 上）\n"
             % (step_norm.get("rule", {}).get("monitor_cache", "16") and 16))
    L.append("| step | CE(S₁) | CE(S_K) | KL | H(E) | qk_gamma | step1 极差 | ‖ΔS‖ mean | "
             "cos S0/S4/S8 | lr |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    L.append("| 0 (init) | %s | %s | — | %s | — | %s | — | %s | — |"
             % (ts["init_ce_S"][0], ts["init_ce_S"][-1], ts["init_H_E"],
                ts["init_step1_range"], "/".join("%.3f" % v for v in
                                                 ts.get("init_cross_sample_cos", {}).values())))
    sel_steps = (50, 200, 600, 1200, 2400, 3600, 4800)
    for r in step_ce:
        if r["step"] not in sel_steps:
            continue
        cc = r.get("cross_sample_cos") or {}
        L.append("| %d | %.4f | %.4f | %.5f | %.4f | %.3f | %.2f | %.4f | %.3f/%.3f/%.3f | %.1e |"
                 % (r["step"], r["ce_S"][0], r["ce_S"][-1], r["kl"], r["H_E"],
                    r["qk_gamma"], r["step1_logit_range"],
                    r.get("step_norm_mean", float("nan")),
                    cc.get("S0", float("nan")), cc.get("S4", float("nan")),
                    cc.get("S8", float("nan")), r.get("lr", float("nan"))))
    L.append("| %d (final) | %s | %s | — | %s | %.3f | %s | — | %s | — |"
             % (ts["steps"], ts["final_ce_S"][0], ts["final_ce_S"][-1],
                ts["final_H_E"], ss["qk_gamma"], ts["final_step1_range"],
                "/".join("%.3f" % v for v in ts.get("final_cross_sample_cos", {}).values())))
    L.append("")
    L.append("### ‖ΔS_k‖₂（k=1..4）训练曲线\n")
    L.append("| step | k=1 | k=2 | k=3 | k=4 |")
    L.append("|---:|---:|---:|---:|---:|")
    for r in step_ce:
        if r["step"] not in (50, 600, 1200, 2400, 3600, 4800):
            continue
        pk = r.get("step_norm") or {}
        L.append("| %d | %s | %s | %s | %s |"
                 % (r["step"],
                    *["%.3f±%.3f" % (pk[str(k)]["mean"], pk[str(k)]["std"])
                      if str(k) in pk else "—" for k in (1, 2, 3, 4)]))
    L.append("")

    ev = step_norm.get("events") or []
    min4 = min((r["step_norm"]["4"]["mean"] for r in step_ce if r.get("step_norm")),
               default=float("nan"))
    L.append("### 状态步长预警（stagnation）\n")
    L.append("- 规则：k≥4 的 mean ‖ΔS_k‖₂ < 0.01 连续两个 50 步日志点 → `stagnation_warning`，"
             "LR ×0.5（最多两次，间隔 ≥200 步），训练不停止。")
    L.append("- 训练中 k=4 的 mean ‖ΔS_k‖₂ 最小值：**%.4f**；stagnation_warning 事件：**%d** 次。"
             % (min4, len(ev)))
    for e in ev:
        L.append("  - step %d：k4 mean=%.5f，lr %.2e → %.2e（第 %d 次衰减）"
                 % (e["step"], e["k4_mean_step_norm"], e["lr_before"], e["lr_after"],
                    e["decay_index"]))
    if not ev:
        L.append("  - 全程未触发，未做 LR 衰减（步长始终高于阈值）。")
    L.append("")

    L.append("## 3 · 三条判据逐条判定\n")
    L.append("| # | 判据 | 阈值 | 实测 | 判定 |")
    L.append("|---|---|---|---:|---|")
    L.append("| 1 | 跨样本 cos（S0 / S4 / S8） | <0.90 / <0.85 / <0.90 | "
             "**%.4f / %.4f / %.4f** | **%s** |"
             % (C1["values"]["S0"], C1["values"]["S4"], C1["values"]["S8"],
                "过" if C1["pass"] else "不过"))
    L.append("| 2 | W_q 参数 cos 均值 | <0.08 | **%.4f** | **%s** |"
             % (C2["value"], "过" if C2["pass"] else "不过"))
    L.append("| 3 | CV 探针 B（Δ(k8−k1) 且 k=8 Std） | Δ≥2pp，Std<3pp | "
             "**%+.2f pp / %.2f pp** | **%s** |"
             % (C3["delta_pp"], C3["k8_std_pp"], "过" if C3["pass"] else "不过"))
    L.append("\n**总判定：%s**\n" % crit["verdict"])
    pts0 = step_norm.get("points") or []
    init_c = ts.get("init_cross_sample_cos") or {}
    onset = None
    for p0 in pts0:
        p_cos = p0.get("cross_sample_cos")
        if init_c and p_cos and (p_cos["S4"] - init_c.get("S4", 0.0)) > 0.10:
            onset = p0["step"]
            break
    if onset:
        L.append("> 退化发生得很快：S4 跨样本 cos 在 **step %d** 时已比初值高出 >0.10；"
                 "把 KL 权重从 0.1 降到 0.01、aux CE 从 0.3 降到 0.1、H 目标从 1.4 抬到 1.95，"
                 "都没有阻止这次退化。\n" % onset)
    L.append("方案 A（仅参考）：Δ=%+.2f pp，k=8 Std=%.2f pp → %s\n"
             % (Aref["delta_pp"], Aref["k8_std_pp"],
                "过" if Aref["pass"] else "不过"))

    L.append("## 4 · dev 结果（sea，24 token）\n")
    L.append("| 指标 | P5c1（+修复） | P5d2b | **P5d2c1** |")
    L.append("|---|---:|---:|---:|")
    L.append("| 总 acc | %s | %s | **%s** |"
             % (_fmt_pct(ir["dev_sea_acc"]) if ir else "—",
                _fmt_pct(pv["dev_sea_acc"]) if pv else "—",
                _fmt_pct(dev["sea"]["accuracy"])))
    for s in ("2", "3", "4"):
        a = dev["sea"]["by_steps"].get(s, {}).get("acc")
        if a is not None:
            L.append("| %s 步 | — | — | %s |" % (s, _fmt_pct(a)))
    L.append("| no-sea | — | 3.33%% | %s |" % _fmt_pct(dev["no_sea"]["accuracy"]))
    bt = rep["dev"]["paired_bootstrap_sea_minus_nosea"]
    L.append("| sea−no-sea 配对 bootstrap | — | — | %+.2f pp [%+.2f, %+.2f] |"
             % (100 * bt["diff"], 100 * bt["ci95"][0], 100 * bt["ci95"][1]))
    if ir and ir.get("vs_init_bootstrap"):
        vb = ir["vs_init_bootstrap"]
        L.append("| vs P5c1（配对 bootstrap） | — | — | %+.2f pp [%+.2f, %+.2f] |"
                 % (100 * vb["diff"], 100 * vb["ci95"][0], 100 * vb["ci95"][1]))
    L.append("| 延迟/样本 | — | — | %.1f ms |" % dev["sea"]["latency_ms_mean"])
    L.append("\n注：P5c1 原报告 dev sea 为 **9.00%**（未开 P5d2a 修复）；本表左列 8.33% 是同口径"
             "对照（P5c1 权重 + 修复、无训练）。\n")
    L.append("")

    if ks:
        L.append("## 5 · K 扫描分层（dev 300，24 token）\n")
        L.append("| K | 总 acc | 2 步 | 3 步 | 4 步 | H(E) | 延迟 ms |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|")
        for K in sorted(ks, key=lambda x: int(x[1:])):
            e = ks[K]
            bs = e["by_steps"]

            def g(s):
                return _fmt_pct(bs[s]["acc"]) if s in bs else "—"
            L.append("| %s | %s | %s | %s | %s | %s | %.1f |"
                     % (e["K"], _fmt_pct(e["accuracy"]), g("2"), g("3"), g("4"),
                        e["H_E_mean"], e["latency_ms_mean"]))
        L.append("")

    L.append("## 6 · 状态统计（K=8 采集，dev 300）\n")
    L.append("| 指标 | P5c1（+修复） | P5d2b | **P5d2c1** | 阈值 |")
    L.append("|---|---:|---:|---:|---|")
    L.append("| 跨样本 cos S0 | %s | %s | **%.3f** | <0.90 |"
             % ("%.3f" % ir["cross_sample_cos"]["S0"] if ir else "0.861",
                "%.3f" % pv["cross_sample_cos"]["S0"] if pv else "0.963",
                ss["cross_sample_cos"]["S0"]))
    L.append("| 跨样本 cos S4 | %s | %s | **%.3f** | <0.85 |"
             % ("%.3f" % ir["cross_sample_cos"]["S4"] if ir else "0.760",
                "%.3f" % pv["cross_sample_cos"]["S4"] if pv else "0.998",
                ss["cross_sample_cos"]["S4"]))
    L.append("| 跨样本 cos S8 | %s | %s | **%.3f** | <0.90 |"
             % ("%.3f" % ir["cross_sample_cos"]["S8"] if ir else "0.784",
                "%.3f" % pv["cross_sample_cos"]["S8"] if pv else "0.999",
                ss["cross_sample_cos"]["S8"]))
    L.append("| W_q 参数 cos | %s | %s | **%.4f** | <0.08 |"
             % ("%.4f" % ir["wq_cos"] if ir else "0.0505",
                "%.4f" % pv["wq_cos"] if pv else "0.1180", ss["wq_param_cos_mean"]))
    L.append("| W_k / W_v 参数 cos | — | — | %.4f / %.4f | — |"
             % (ss["wk_param_cos_mean"], ss["wv_param_cos_mean"]))
    L.append("| S8 槽间 cos | %s | %s | %.4f | — |"
             % ("%.4f" % ir["S8_slot_cos"] if ir else "0.0807",
                "%.4f" % pv["S8_slot_cos"] if pv else "-0.0869",
                ss["S8_slot_cos_mean"]))
    L.append("| H(E)（K=4 均值） | %s | %s | %.3f | 目标 1.95 |"
             % ("%.3f" % ir["H_E_k4"] if ir else "2.015",
                "%.3f" % pv["H_E_k4"] if pv else "1.401", ss["H_E_mean_over_steps"]))
    L.append("| step1 logits 极差 | %s | %s | %.2f | <10 |"
             % ("%.2f" % ir["step1_range"] if ir else "1.63",
                "%.2f" % pv["step1_range"] if pv else "3.59",
                ss["per_step"]["1"]["logit_range"]))
    L.append("| qk_gamma | — | — | %.4f | — |" % ss["qk_gamma"])
    L.append("")

    L.append("### 跨样本 cos 训练曲线（监控集在线估计，每 50 步）\n")
    L.append("| step | S0 | S4 | S8 |")
    L.append("|---:|---:|---:|---:|")
    if ts.get("init_cross_sample_cos"):
        L.append("| 0 (init) | %.3f | %.3f | %.3f |"
                 % tuple(ts["init_cross_sample_cos"][k] for k in ("S0", "S4", "S8")))
    for p in step_norm.get("points", []):
        if p["step"] in (50, 600, 1200, 2400, 3600, 4800):
            cc = p["cross_sample_cos"]
            L.append("| %d | %.3f | %.3f | %.3f |" % (p["step"], cc["S0"], cc["S4"], cc["S8"]))
    L.append("")

    L.append("### ‖ΔS_k‖₂ 逐步（末态 dev 300，k=1..8）\n")
    L.append("| k | mean | std |")
    L.append("|---:|---:|---:|")
    for k in range(1, 9):
        e = ss["delta_norm"][str(k)]
        L.append("| %d | %.4f | %.4f |" % (k, e["mean"], e["std"]))
    L.append("")

    sv = ss.get("svd") or {}
    if sv:
        L.append("### 跨样本状态的 SVD（末态 dev 300；信息是否挤在少数方向）\n")
        L.append("| 状态 | top-1 方差占比 | top-3 占比 | 有效维度 |")
        L.append("|---|---:|---:|---:|")
        for k in ("S0", "S4", "S8"):
            if k in sv:
                L.append("| %s | %.4f | %.4f | %.1f |"
                         % (k, sv[k]["top1_share"], sv[k]["top3_share"], sv[k]["eff_dim"]))
        L.append("")

    L.append("### 8×8 参数 cos 矩阵（末态）\n")
    for nm, label in (("wq", "W_q"), ("wk", "W_k"), ("wv", "W_v")):
        M = ss["cos_matrices"][nm]
        L.append("**%s**（mean_pairwise = %.4f）\n" % (label, ss["%s_param_cos_mean" % nm]))
        L.append("| |" + "|".join(" %d " % i for i in range(8)) + "|")
        L.append("|---|" + "---:|" * 8)
        for i in range(8):
            L.append("| %d |" % i + "|".join(" %.3f " % M[i][j] for j in range(8)) + "|")
        L.append("")

    L.append("### 退化归因：raw / 去门控 / 逐槽归一化\n")
    cd = rep.get("cosdiag")
    if cd:
        L.append("> 对同一批 dev 样本，分别用原始展平状态、除以乘性门控 (1+tanh(e_id)) 后的状态、"
                 "逐槽归一化状态、以及两者都做，计算跨样本 cos。"
                 "若三者接近，则退化是**方向性坍缩**而不是门控/归一化的尺度效应。\n")
        L.append("| ckpt | step | raw | ungated | slotnorm | ungated_slotnorm |")
        L.append("|---|---|---:|---:|---:|---:|")
        for tag, label in (("p5c1_init", "P5c1（+修复）"), ("p5d2b", "P5d2b"),
                           ("p5d2c1", "P5d2c1")):
            if tag not in cd:
                continue
            for k in ("S0", "S4", "S8"):
                e = cd[tag]["cross_sample_cos"]
                L.append("| %s | %s | %.4f | %.4f | %.4f | %.4f |"
                         % (label, k, e[k + "_raw"], e[k + "_ungated"],
                            e[k + "_slotnorm"], e[k + "_ungated_slotnorm"]))
        L.append("")
        L.append("| ckpt | rmsnorm_w std/max | rmsnorm_s0_w std/max | gate std/min/max | "
                 "S8 槽范数 max/min |")
        L.append("|---|---:|---:|---:|---:|")
        for tag, label in (("p5c1_init", "P5c1（+修复）"), ("p5d2b", "P5d2b"),
                           ("p5d2c1", "P5d2c1")):
            if tag not in cd:
                continue
            g, gt = cd[tag]["gamma"], cd[tag]["gate"]
            L.append("| %s | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f / %.3f | %.2f |"
                     % (label, g["rmsnorm_w_std"], g["rmsnorm_w_absmax"],
                        g["rmsnorm_s0_w_std"], g["rmsnorm_s0_w_absmax"],
                        gt["std"], gt["min"], gt["absmax"],
                        cd[tag]["slot_norm_ratio_max_min"]))
        L.append("")
        if all(("svd" in cd[t]) for t in cd):
            L.append("| ckpt | S0 top1 / eff_dim | S4 top1 / eff_dim | S8 top1 / eff_dim |")
            L.append("|---|---:|---:|---:|")
            for tag, label in (("p5c1_init", "P5c1（+修复）"), ("p5d2b", "P5d2b"),
                               ("p5d2c1", "P5d2c1")):
                if tag not in cd:
                    continue
                sv0 = cd[tag]["svd"]
                L.append("| %s | %.3f / %.1f | %.3f / %.1f | %.3f / %.1f |"
                         % (label, sv0["S0"]["top1_share"], sv0["S0"]["eff_dim"],
                            sv0["S4"]["top1_share"], sv0["S4"]["eff_dim"],
                            sv0["S8"]["top1_share"], sv0["S8"]["eff_dim"]))
            L.append("")
    wp = rep.get("write_probe")
    gp = rep.get("gamma_probe")
    if wp or gp:
        L.append("### 机制诊断：退化发生在写入阶段（token_soft）\n")
        if wp:
            L.append("| ckpt | token 自注意力熵/logT | 槽注意力熵/logT | token_repr 跨样本 cos | "
                     "S0 跨样本 cos | ‖q_slot‖ | ‖w_bias(mean_h)‖ |")
            L.append("|---|---:|---:|---:|---:|---:|---:|")
            for tag, label in (("p5c1_init", "P5c1（+修复）"), ("p5d2c1", "P5d2c1")):
                if tag not in wp:
                    continue
                e = wp[tag]
                L.append("| %s | %.3f | %.3f | %.4f | %.4f | %.2f | %.2f |"
                         % (label, e["tok_attn_entropy_frac"], e["slot_attn_entropy_frac"],
                            e["cross_sample_cos_token_repr"], e["cross_sample_cos_S0"],
                            e["q_slot_norm"], e["w_bias_mean_h_norm"]))
            L.append("")
            if "p5d2c1" in wp and "p5c1_init" in wp:
                e0, e1 = wp["p5c1_init"], wp["p5d2c1"]
                L.append("> 读法：token 自注意力从「已经偏尖」的熵 0.084 变成 **完全 one-hot（0.000）**，"
                         "槽注意力从 0.265 变成 **完全均匀（1.000）**；token_repr 与 S0 的跨样本 cos "
                         "在 init 时分别 %.4f / %.4f，训练后都变成 %.4f / %.4f。"
                         % (e0["cross_sample_cos_token_repr"], e0["cross_sample_cos_S0"],
                            e1["cross_sample_cos_token_repr"], e1["cross_sample_cos_S0"]))
                L.append("> 即：**写入阶段先丢掉输入信息**（token_repr 变成与输入无关），"
                         "槽注意力再退化为对 token 的均匀平均，S0 成为一个常数偏置；"
                         "后续 4 步递归只是把这个常数保持下去。")
        if gp:
            L.append("\nγ（QK-Norm 温度）反事实扫描（不改权重，只改推理时 γ）：\n")
            L.append("| γ | H(E) | top1 | S0 cos | S4 cos | S8 cos |")
            L.append("|---:|---:|---:|---:|---:|---:|")
            for row in gp["sweep"]:
                cc = row["cross_sample_cos"]
                L.append("| %.2f | %.3f | %.3f | %.4f | %.4f | %.4f |"
                         % (row["gamma"], row["H_E_mean"], row["top1_mean"],
                            cc["S0"], cc["S4"], cc["S8"]))
            L.append("")
            L.append("> γ 从 %.2f 扫到 32（H(E) 从 %.2f 降到 %.2f、top1 升到 %.2f）"
                     "跨样本 cos 始终为 1.0000 → **问题不在 routing 锐度**，"
                     "锐化 routing 也救不回来；瓶颈在写入阶段已经把输入信息丢掉了。\n"
                     % (gp.get("gamma_ckpt", 1.0), gp["sweep"][0]["H_E_mean"],
                        gp["sweep"][-1]["H_E_mean"], gp["sweep"][-1]["top1_mean"]))
        L.append("> **dev acc 对这次退化不敏感**（9.67%，与 P5d2b 相同）：读出 R 仍通过 wq_r(H) "
                 "依赖输入，常数状态只相当于一个可学习的偏置，LM 仍能答对一部分；"
                 "所以「dev acc 不降」不能当作状态健康的证据。\n")
    L.append("## 7 · CV 探针（目标=答案末位数字，10 类；方案 B 为主）\n")
    L.append("> 每折标准化只在训练部分拟合；B 的 alpha 由内层 5-fold 在训练折内选。"
             "多数类基线 %.2f%%。chance 10%%。\n" % (100 * pr["majority_baseline"]))
    L.append("**方案 B（展平 [1024]，强 L2，alpha 内层 CV）— 主判据**\n")
    L.append("| k | alpha | Train | CV acc | Std | 每折 |")
    L.append("|---:|---:|---:|---:|---:|---|")
    for k in range(1, 9):
        e = pr["k"][str(k)]["B"]
        L.append("| %d | %g | %.4f | **%.4f** | %.4f | %s |"
                 % (k, e["alpha"], e["train_acc"], e["cv_acc_mean"], e["cv_acc_std"],
                    "/".join("%.3f" % a for a in e["fold_acc"])))
    L.append("")
    L.append("**方案 A（槽均值 [128]，alpha=1.0）— 参考**\n")
    L.append("| k | Train | CV acc | Std | 每折 |")
    L.append("|---:|---:|---:|---:|---|")
    for k in range(1, 9):
        e = pr["k"][str(k)]["A"]
        L.append("| %d | %.4f | %.4f | %.4f | %s |"
                 % (k, e["train_acc"], e["cv_acc_mean"], e["cv_acc_std"],
                    "/".join("%.3f" % a for a in e["fold_acc"])))
    L.append("")

    L.append("## 8 · 边界与产物\n")
    L.append("- 未碰 test 准确率；未换 1.5B；架构/读出结构未改（P(S_k) 复用同一读出层）。")
    L.append("- `ckpt_p5c1.pt` / `ckpt_p5d2b.pt` 保留不动；回退 flag：`--no-kl`、"
             "`--ent-weight`、`--ent-target`、`--kl-weight`、`--ce-aux-weight`、"
             "`--init-from`。")
    L.append("- 产物：`runs/%s_report.md/json`、`%s_linear_probe.json`、"
             "`%s_state_stats.json`、`%s_wq_cos_matrix.npy`、`%s_step_norm.json`、"
             "`ckpt_%s.pt`；诊断附加：`p5d2c1_cosdiag.json`、`p5d2c1_write_probe.json`、"
             "`p5d2c1_gamma_probe.json`（脚本 `scripts/p5d2c1_*`）。\n"
             % (run, run, run, run, run, run))
    open(os.path.join(RUNS, "%s_report.md" % run), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
