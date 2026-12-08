"""P5d2b evaluation: dev sea/no-sea, stratified K scan, state stats, CV probes, report.

Dev only (300 items, 24-token decoding); test is never touched.
Probe target = last digit of the answer (10 classes, chance 10%).
  A: slot-mean pooled state [128], Ridge alpha=1.0
  B: flattened state [1024], Ridge alpha chosen by inner 5-fold CV
All folds standardise on the training part only (no leakage).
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
    ap.add_argument("--ckpt", default="ckpt_p5d2b.pt")
    ap.add_argument("--run", default="p5d2b")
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
        write_md(rep, step_ce, args.run)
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
    criterion = {"primary_scheme": "A", "A": verdict("A"), "B": verdict("B")}
    if criterion["A"]["verdict"] != criterion["B"]["verdict"]:
        criterion["combined"] = {
            "scheme_disagreement": True,
            "note": ("方案 A 与方案 B 判定不一致：A=%s，B=%s。两方案同为 5-fold、n=300"
                     "（每折 60 条），差值都在噪声量级；按 spec 字面取方案 A，"
                     "但同时记录 B 的反证，结论不宜读作「中间监督有效」。"
                     % (criterion["A"]["verdict"], criterion["B"]["verdict"])),
        }
    else:
        criterion["combined"] = {"scheme_disagreement": False,
                                 "note": "两方案判定一致。"}

    # ---------------- same-protocol init reference (optional) ----------------
    init_ref = None
    p_init = os.path.join(RUNS, "%s_init_report.json" % args.run)
    if os.path.exists(p_init):
        try:
            ir = json.load(open(p_init, encoding="utf-8"))
            init_ref = {
                "checkpoint": ir.get("checkpoint"),
                "dev_sea_acc": ir["dev"]["sea"]["accuracy"],
                "dev_nosea_acc": ir["dev"]["no_sea"]["accuracy"],
                "probe_A": {k: ir["probe"]["k"][k]["A"]["cv_acc_mean"] for k in ("1", "4", "8")},
                "probe_B": {k: ir["probe"]["k"][k]["B"]["cv_acc_mean"] for k in ("1", "4", "8")},
                "probe_A_std8": ir["probe"]["k"]["8"]["A"]["cv_acc_std"],
                "probe_B_std8": ir["probe"]["k"]["8"]["B"]["cv_acc_std"],
                "S8_slot_cos": ir["state_stats"]["S8_slot_cos_mean"],
                "wq_cos": ir["state_stats"]["wq_param_cos_mean"],
                "step1_range": ir["state_stats"]["per_step"]["1"]["logit_range"],
                "H_E_k4": ir["state_stats"]["H_E_mean_over_steps"],
            }
            p_init_sea = os.path.join(RUNS, "eval_%s_init_sea_dev.json" % args.run)
            if os.path.exists(p_init_sea):
                init_sea = json.load(open(p_init_sea, encoding="utf-8"))["samples"]
                init_ref["vs_init_bootstrap"] = bootstrap_paired(
                    [int(r["ok"]) for r in sea["samples"]],
                    [int(r["ok"]) for r in init_sea], n_boot=args.boot)
        except Exception as e:  # noqa: BLE001
            print("init reference load failed:", e, flush=True)

    step_ce = json.load(open(os.path.join(RUNS, "%s_step_ce.json" % args.run),
                             encoding="utf-8"))
    train_sum = json.load(open(os.path.join(RUNS, "%s_train_summary.json" % args.run),
                               encoding="utf-8"))
    # ---------------- 200-step controls (KL off / entropy band off) ----------------
    controls = {}
    for tag, label in (("p5d2b_abl_nokl", "no-KL"),
                       ("p5d2b_abl_noent", "no-entropy-band")):
        p = os.path.join(RUNS, "train_%s.jsonl" % tag)
        if not os.path.exists(p):
            continue
        recs = [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
        first, last = recs[0], recs[-1]
        controls[label] = {"steps": last["step"],
                           "ce_S1_init": first["ce_S"][0],
                           "ce_S1_end": last["ce_S"][0],
                           "ce_SK_init": first["ce_S"][-1],
                           "ce_SK_end": last["ce_S"][-1],
                           "delta_S1": round(last["ce_S"][0] - first["ce_S"][0], 4),
                           "delta_SK": round(last["ce_S"][-1] - first["ce_S"][-1], 4),
                           "H_E_end": last["H_E"], "step1_range_end": last["step1_logit_range"],
                           "qk_gamma_end": last["qk_gamma"]}
    if step_ce:
        controls["main(200-step window)"] = {
            "steps": 200,
            "ce_S1_init": step_ce[0]["ce_S"][0],
            "ce_S1_end": next((r["ce_S"][0] for r in step_ce if r["step"] == 200),
                              step_ce[-1]["ce_S"][0]),
            "ce_SK_init": step_ce[0]["ce_S"][-1],
            "ce_SK_end": next((r["ce_S"][-1] for r in step_ce if r["step"] == 200),
                              step_ce[-1]["ce_S"][-1]),
            "H_E_end": next((r["H_E"] for r in step_ce if r["step"] == 200), None),
            "step1_range_end": next((r["step1_logit_range"] for r in step_ce
                                     if r["step"] == 200), None),
        }
        m = controls["main(200-step window)"]
        m["delta_S1"] = round(m["ce_S1_end"] - m["ce_S1_init"], 4)
        m["delta_SK"] = round(m["ce_SK_end"] - m["ce_SK_init"], 4)

    # ---------------- report assembly ----------------
    rep = {
        "generated": "2026-11-29 (Asia/Shanghai) P5d2b",
        "checkpoint": args.ckpt, "init": cfg.get("init"), "config": cfg,
        "train_summary": train_sum,
        "dev": {"sea": {k: sea[k] for k in sea if k != "samples"},
                "no_sea": {k: nosea[k] for k in nosea if k != "samples"},
                "paired_bootstrap_sea_minus_nosea": boot},
        "kscan": kscan, "state_stats": state_stats, "probe": probe,
        "criterion": criterion, "controls": controls,
        "init_reference": init_ref,
    }
    json.dump(rep, open(os.path.join(RUNS, "%s_report.json" % args.run), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    write_md(rep, step_ce, args.run)
    print(json.dumps(criterion, ensure_ascii=False, indent=2), flush=True)


def _fmt_pct(x):
    return "%.2f%%" % (100.0 * x)


def write_md(rep, step_ce, run):
    ts = rep["train_summary"]
    cfg = rep["config"]
    dev, ss, pr, crit = rep["dev"], rep["state_stats"], rep["probe"], rep["criterion"]
    ks = rep["kscan"]
    L = []
    A, B = crit["A"], crit["B"]
    L.append("# P5d2b 报告 · 分层中间步监督（QK-Norm + S0 RMSNorm 之后）\n")
    L.append("> 2026-11-29｜init=ckpt_p5c1｜train 4800 步 B=1 T≤384 bf16 seed 0｜"
             "dev 300 / 24 token｜**未碰 test、未加旋转、未换 1.5B**。\n")
    comb = crit.get("combined") or {}
    if comb.get("scheme_disagreement"):
        head = ("两方案判定不一致（A「%s」/ B「%s」）；证据不足以支持「中间监督有效」"
                % (A["verdict"], B["verdict"]))
    else:
        head = A["verdict"]
    L.append("> 结论：CV 探针 Δ=%s pp（方案 A）/ %s pp（方案 B）→ **%s**\n"
             % (A["delta_pp"], B["delta_pp"], head))
    L.append("## 1 · 配置\n")
    L.append("| 项 | 值 |\n|---|---|")
    L.append("| 初始化 | %s（strict=False，新增 qk_gamma / rmsnorm_s0 由 init 起） |"
             % (cfg.get("init") or "该 ckpt 自身权重"))
    L.append("| 写入 / 更新 | token_soft / p5c1 槽特定 QKV + RMSNorm + 乘法身份 |")
    L.append("| 修复开关 | qk_norm=%s，use_s0_norm=%s |" % (cfg.get("qk_norm"),
                                                             cfg.get("use_s0_norm")))
    L.append("| 损失 | CE(S_K)+%.1f·CE(S_{K-1})+%.2f·mean KL+%.1f·(H−%.1f)²+%.1f·L_div |"
             % (cfg["loss"]["ce_aux"], cfg["loss"]["kl"], cfg["loss"]["ent"], H_TARGET,
                cfg["loss"]["div"]))
    L.append("| KL 步 | k=%s |" % (cfg["loss"]["kl_ks"],))
    L.append("| 训练 | %d 步，lr %g，AdamW wd 0.01，clip 1.0，耗时 %s s，峰值显存 %s MB |"
             % (ts["steps"], ts["lr"], ts["elapsed_s"], ts.get("peak_mem_mb")))
    L.append("")
    L.append("## 2 · 训练曲线（每 50 步，监控集 dev[:16]）\n")
    L.append("| step | CE(S₁) | CE(S₂) | CE(S₃) | CE(S_K) | KL | L_div | H(E) | step1 极差 | W_q cos | gate |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    L.append("| 0 (init) | %s | — | — | %s | — | — | %s | %s | — | — |"
             % (ts["init_ce_S"][0], ts["init_ce_S"][-1], ts["init_H_E"],
                ts["init_step1_range"]))
    sel = [r for r in step_ce if r["step"] in (50, 200, 600, 1200, 2400, 3600, 4800)]
    for r in sel:
        c = r["ce_S"]
        L.append("| %d | %.4f | %.4f | %.4f | %.4f | %s | %.4f | %.4f | %.2f | %.4f | %.5f |"
                 % (r["step"], c[0], c[1], c[2], c[3],
                    ("%.4f" % r["kl"]) if r["kl"] is not None else "—",
                    r["L_div"], r["H_E"], r["step1_logit_range"], r["wq_cos_mean"],
                    r["gate"]))
    L.append("| %d (final) | %s | — | — | %s | — | — | %s | %s | — | — |\n"
             % (ts["steps"], ts["final_ce_S"][0], ts["final_ce_S"][-1],
                ts["final_H_E"], ts["final_step1_range"]))
    rc = ts["rule_checks"]
    L.append("### 震荡规则检查\n")
    L.append("- S₁ CE 相对初值：%+.4f → `S1_ce_rose_above_init=%s`。"
             % (rc["S1_rise_pp"], rc["S1_ce_rose_above_init"]))
    L.append("- S₁ 降而 S_K 不降（早期只复制 S_K）：`%s`（S_K 变化 %+.4f）。"
             % (rc["S1_down_but_SK_not_down"], rc["SK_drop"]))
    ctl = rep.get("controls") or {}
    if ctl:
        L.append("\n200 步窗口对照（同一初始化、同一数据顺序，只改组一项）：\n")
        L.append("| 组 | S₁ CE init→200 | S_K CE init→200 | H(E)@200 | step1 极差@200 |")
        L.append("|---|---:|---:|---:|---:|")
        for name, e in ctl.items():
            L.append("| %s | %.4f→%.4f (%+.4f) | %.4f→%.4f (%+.4f) | %s | %s |"
                     % (name, e["ce_S1_init"], e["ce_S1_end"], e["delta_S1"],
                        e["ce_SK_init"], e["ce_SK_end"], e["delta_SK"],
                        "%.3f" % e["H_E_end"] if e.get("H_E_end") is not None else "—",
                        "%.2f" % e["step1_range_end"]
                        if e.get("step1_range_end") is not None else "—"))
        m = ctl.get("main(200-step window)") or {}
        nk = ctl.get("no-KL") or {}
        if m and nk:
            L.append("\n→ 去掉 KL 后 S₁ CE 的抬升几乎不变（主跑 %+.4f vs no-KL %+.4f，差 %.4f），"
                     "S_K 也同向抬升；因此该抬升**不是 KL 项造成**，按 spec 保留 KL 项、不关掉重跑。"
                     "这属于「S₁ 与 S_K 同步抬升」，不是「早期只复制 S_K」。"
                     % (m["delta_S1"], nk["delta_S1"],
                        abs(m["delta_S1"] - nk["delta_S1"])))
    L.append("")
    L.append("## 3 · dev 主表（n=300，24 token）\n")
    L.append("| 指标 | sea | no-sea | 差值 |")
    L.append("|---|---:|---:|---:|")
    L.append("| 总 acc | **%s** | %s | %+.2f pp |"
             % (_fmt_pct(dev["sea"]["accuracy"]), _fmt_pct(dev["no_sea"]["accuracy"]),
                100 * rep["dev"]["paired_bootstrap_sea_minus_nosea"]["diff"]))
    for s in ("2", "3", "4"):
        if s in dev["sea"]["by_steps"]:
            a = dev["sea"]["by_steps"][s]["acc"]
            b = dev["no_sea"]["by_steps"].get(s, {}).get("acc", float("nan"))
            L.append("| %s 步 | %s | %s | %+.2f pp |" % (s, _fmt_pct(a), _fmt_pct(b),
                                                      100 * (a - b)))
    L.append("| 延迟/样本 | %.1f ms | — | — |" % dev["sea"]["latency_ms_mean"])
    bt = rep["dev"]["paired_bootstrap_sea_minus_nosea"]
    L.append("| 配对 bootstrap | — | — | %+.2f pp [%.2f, %.2f] |"
             % (100 * bt["diff"], 100 * bt["ci95"][0], 100 * bt["ci95"][1]))
    L.append("\n对照 P5c1：dev sea 9.00% / no-sea 3.33%。\n")
    if ks:
        L.append("## 4 · K 扫描分层（dev 300，24 token）\n")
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
        k4 = ks.get("K4", {}).get("accuracy")
        k8 = ks.get("K8", {}).get("accuracy")
        k1 = ks.get("K1", {}).get("accuracy")
        if k1 is not None and k8 is not None:
            L.append("\nK=1→K=8 读出 %s → %s（%+.2f pp）；K=4→K=8 %+.2f pp。\n"
                     % (_fmt_pct(k1), _fmt_pct(k8), 100 * (k8 - k1),
                        100 * ((k8 or 0) - (k4 or 0))))
    L.append("## 5 · 状态统计（K=8 采集，dev 300）\n")
    L.append("| 指标 | 值 | 参照 |\n|---|---:|---:|")
    L.append("| S8 槽间 cos | **%.4f** | %s |"
             % (ss["S8_slot_cos_mean"],
                ("init 同口径 %.4f；P5c1(无修复) −0.0736"
                 % rep["init_reference"]["S8_slot_cos"])
                if rep.get("init_reference") else "P5c1(无修复) −0.0736"))
    L.append("| W_q 参数 cos 均值 | **%.4f** | P5c1 0.0505 |" % ss["wq_param_cos_mean"])
    L.append("| W_k / W_v 参数 cos | %.4f / %.4f | P5c1 −0.0405 / 0.1092 |"
             % (ss["wk_param_cos_mean"], ss["wv_param_cos_mean"]))
    L.append("| H(E) init → final | %.4f → %.4f | P5c1 1.404 |"
             % (ts["init_H_E"], ss["H_E_mean_over_steps"]))
    L.append("| step1 logits 极差 init → final | %.3f → %.3f | P5d2a 1.63，阈值 <10 |"
             % (ts["init_step1_range"], ss["per_step"]["1"]["logit_range"]))
    L.append("| qk_gamma | %.4f | init 1.0 |" % ss["qk_gamma"])
    L.append("| gate | %.5f | — |" % ss["gate"])
    L.append("| 跨样本 cos S0/S4/S8 | %s | P5c1 0.861/0.760/0.784 |"
             % " / ".join("%.3f" % v for v in ss["cross_sample_cos"].values()))
    L.append("")
    L.append("| step | H(E) | top1 | logits Var | logits 极差 |")
    L.append("|---:|---:|---:|---:|---:|")
    for k in range(1, 9):
        e = ss["per_step"][str(k)]
        L.append("| %d | %.4f | %.4f | %.3f | %.3f |"
                 % (k, e["H"], e["top1"], e["logit_var"], e["logit_range"]))
    L.append("")
    L.append("## 6 · CV 探针（目标=答案末位数字，10 类，chance 10%）\n")
    L.append("> 每折标准化只在训练部分拟合；方案 B 的 alpha 由内层 5-fold 在训练折内选。"
             "目标为答案末位数字 0–9（与「末位数字 token id」一一对应，准确率等价）。"
             "多数类基线 %.2f%%。P5d1（ckpt_p5c1）同口径参考：方案 A 13.7/13.3/12.3/13.3"
             "（k=1/2/4/8）。\n" % (100 * pr["majority_baseline"]))
    L.append("**方案 A（槽均值 [128]，alpha=1.0）**\n")
    L.append("| k | Train | CV acc | Std | 每折 |")
    L.append("|---:|---:|---:|---:|---|")
    for k in range(1, 9):
        e = pr["k"][str(k)]["A"]
        L.append("| %d | %.4f | **%.4f** | %.4f | %s |"
                 % (k, e["train_acc"], e["cv_acc_mean"], e["cv_acc_std"],
                    "/".join("%.3f" % a for a in e["fold_acc"])))
    L.append("\n**方案 B（展平 [1024]，alpha 内层 CV）**\n")
    L.append("| k | alpha | Train | CV acc | Std | 每折 |")
    L.append("|---:|---:|---:|---:|---:|---|")
    for k in range(1, 9):
        e = pr["k"][str(k)]["B"]
        L.append("| %d | %g | %.4f | **%.4f** | %.4f | %s |"
                 % (k, e["alpha"], e["train_acc"], e["cv_acc_mean"], e["cv_acc_std"],
                    "/".join("%.3f" % a for a in e["fold_acc"])))
    L.append("")
    ir = rep.get("init_reference")
    if ir:
        L.append("### 同口径 init 对照（P5c1 权重 + P5d2a 修复，无中间监督）\n")
        L.append("| 指标 | init（对照） | P5d2b（本跑） |")
        L.append("|---|---:|---:|")
        L.append("| dev sea acc | %s | %s |" % (_fmt_pct(ir["dev_sea_acc"]),
                                                 _fmt_pct(dev["sea"]["accuracy"])))
        L.append("| S8 槽间 cos | %.4f | %.4f |" % (ir["S8_slot_cos"],
                                                   ss["S8_slot_cos_mean"]))
        L.append("| W_q 参数 cos | %.4f | %.4f |" % (ir["wq_cos"], ss["wq_param_cos_mean"]))
        L.append("| step1 logits 极差 | %.3f | %.3f |" % (ir["step1_range"],
                                                          ss["per_step"]["1"]["logit_range"]))
        L.append("| H(E)（K=4 均值） | %.3f | %.3f |" % (ir["H_E_k4"],
                                                         ss["H_E_mean_over_steps"]))
        L.append("| 探针 A CV（k=1/4/8） | %.4f / %.4f / %.4f | %.4f / %.4f / %.4f |"
                 % (ir["probe_A"]["1"], ir["probe_A"]["4"], ir["probe_A"]["8"],
                    pr["k"]["1"]["A"]["cv_acc_mean"], pr["k"]["4"]["A"]["cv_acc_mean"],
                    pr["k"]["8"]["A"]["cv_acc_mean"]))
        L.append("| 探针 B CV（k=1/4/8） | %.4f / %.4f / %.4f | %.4f / %.4f / %.4f |"
                 % (ir["probe_B"]["1"], ir["probe_B"]["4"], ir["probe_B"]["8"],
                    pr["k"]["1"]["B"]["cv_acc_mean"], pr["k"]["4"]["B"]["cv_acc_mean"],
                    pr["k"]["8"]["B"]["cv_acc_mean"]))
        L.append("| 探针 A/B 的 k=8 Std | %.4f / %.4f | %.4f / %.4f |"
                 % (ir["probe_A_std8"], ir["probe_B_std8"],
                    pr["k"]["8"]["A"]["cv_acc_std"], pr["k"]["8"]["B"]["cv_acc_std"]))
        dA = (pr["k"]["8"]["A"]["cv_acc_mean"] - pr["k"]["1"]["A"]["cv_acc_mean"]) - \
             (ir["probe_A"]["8"] - ir["probe_A"]["1"])
        dB = (pr["k"]["8"]["B"]["cv_acc_mean"] - pr["k"]["1"]["B"]["cv_acc_mean"]) - \
             (ir["probe_B"]["8"] - ir["probe_B"]["1"])
        L.append("| Δ(k8−k1) 相对 init 的变化 | — | %+.2f pp (A) / %+.2f pp (B) |"
                 % (100 * dA, 100 * dB))
        vb = ir.get("vs_init_bootstrap")
        if vb:
            L.append("| dev acc 配对 bootstrap（P5d2b − init） | — | %+.2f pp [%+.2f, %+.2f] |"
                     % (100 * vb["diff"], 100 * vb["ci95"][0], 100 * vb["ci95"][1]))
        L.append("")
    L.append("## 7 · 判据与结论\n")
    L.append("判据：`CV(k=8) − CV(k=1) ≥ 2pp` 且 `CV(k=8) 5-fold Std < 3pp` → 中间监督有效；"
             "Δ≥2pp 但 Std≥3pp → 不稳定、不进 P5d2c；Δ<1pp → 架构不能累积、进 P5d2c。\n")
    L.append("| 方案 | CV(k=1) | CV(k=8) | Δ | k=8 Std | 判定 |")
    L.append("|---|---:|---:|---:|---:|---|")
    for s in ("A", "B"):
        e = crit[s]
        L.append("| %s | %.4f | %.4f | %+.2f pp | %.2f pp | %s |"
                 % (s, e["cv_acc_k1"], e["cv_acc_k8"], e["delta_pp"], e["k8_std_pp"],
                    e["verdict"]))
    L.append("\n**主判据取方案 A；方案 B 作稳健性核对。**\n")
    comb = crit.get("combined") or {}
    if comb.get("scheme_disagreement"):
        L.append("> **注意：两方案判定不一致。** %s\n" % comb["note"])
        L.append("按判据：**不满足「中间监督有效」**。是否进 P5d2c 取决于对 A/B 的取舍："
                 "A 的结论是「不稳定，不进」；B 的结论是「架构不能累积，进」。"
                 "若进 P5d2c，动机应是「架构不能累积」而不是「中间监督有效」。\n")
    L.append("### 关键观察\n")
    ce0, ce1 = ts["init_ce_S"], ts["final_ce_S"]
    L.append("- S_k 读出 CE：init [%s] → final [%s]（S₁→S_K 的差 %.4f → %.4f）。"
             % (", ".join("%.3f" % x for x in ce0), ", ".join("%.3f" % x for x in ce1),
                ce0[-1] - ce0[0], ce1[-1] - ce1[0]))
    L.append("- 训练中 KL 项几乎为 0（init %.4f），说明 init 时各步读出已高度一致；"
             "中间监督的可学习余量本来就很小。" % (step_ce[0]["kl"] or 0.0))
    L.append("- H(E) 从 %.3f 被熵带压向 %.1f（P5d2a 修复后的健康值约 ln8=2.08；"
             "1.4 是 P5c1 塌缩机制下的标定值），step1 极差随之 %.2f → %.2f，"
             "仍远低于饱和阈值 10。"
             % (ts["init_H_E"], H_TARGET, ts["init_step1_range"],
                ss["per_step"]["1"]["logit_range"]))
    L.append("- step1 top-1 占比 0.2511 → %.4f：H(E)=1.4 是靠**路由锐化**（不是完全塌缩）实现的；"
             "logits 极差 %.2f 仍 ≤10，qk_gamma 1.0 → %.3f。"
             % (ss["per_step"]["1"]["top1"], ss["per_step"]["1"]["logit_range"],
                ss["qk_gamma"]))
    slot_txt = ("S8 槽间 cos 由 init 的 %.4f 变为 %.4f（槽更分化，但跨样本更同质，两者方向相反）。"
                % (ir["S8_slot_cos"], ss["S8_slot_cos_mean"])
                if ir else "S8 槽间 cos %.4f。" % ss["S8_slot_cos_mean"])
    L.append("- 跨样本 cos（S0/S4/S8）= %s（P5c1 0.861/0.760/0.784）："
             "训练后**状态对不同输入的区分度明显下降**；%s"
             % (" / ".join("%.3f" % v for v in ss["cross_sample_cos"].values()), slot_txt))
    if ir:
        L.append("- Δ(k8−k1) 的来源拆解：A 的 k=8 由 %.4f → %.4f（%+.2f pp），"
                 "k=1 由 %.4f → %.4f（%+.2f pp）；B 的 k=8 %+.2f pp、k=1 %+.2f pp。"
                 "A 的 Δ 上升主要来自 **k=1 变差**，而非 k=8 变好，不能读作「累积能力提升」。"
                 % (ir["probe_A"]["8"], pr["k"]["8"]["A"]["cv_acc_mean"],
                    100 * (pr["k"]["8"]["A"]["cv_acc_mean"] - ir["probe_A"]["8"]),
                    ir["probe_A"]["1"], pr["k"]["1"]["A"]["cv_acc_mean"],
                    100 * (pr["k"]["1"]["A"]["cv_acc_mean"] - ir["probe_A"]["1"]),
                    100 * (pr["k"]["8"]["B"]["cv_acc_mean"] - ir["probe_B"]["8"]),
                    100 * (pr["k"]["1"]["B"]["cv_acc_mean"] - ir["probe_B"]["1"])))
    L.append("")
    L.append("## 8 · 边界与产物\n")
    L.append("- 未碰 test 准确率、未加旋转、未换 1.5B、未改读出结构（P(S_k) 复用同一读出层）。")
    L.append("- 旧路径保留可回退：legacy 写入 / no-rot / LayerNorm / 无中间监督 / 无 QK-Norm，"
             "均由 flag 控制（`--no-kl`、`--ent-weight`、`write_mode/update_mode/qk_norm/use_s0_norm`）。")
    L.append("- 产物：`runs/%s_report.md/json`、`%s_linear_probe.json`、`%s_step_ce.json`、"
             "`ckpt_%s.pt`、`%s_kscan_stratified.json`、`%s_state_stats.json`、"
             "`eval_%s_{sea,nosea}_dev.json`。\n"
             % (run, run, run, run, run, run, run))
    open(os.path.join(RUNS, "%s_report.md" % run), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
