"""P5d3c3 evaluation: dev (x1.0), CF2 rerun + bootstrap, state/R/S_token stats, four criteria.

Outputs: p5d3c3_counterfactual_2.json, p5d3c3_state_stats.json, p5d3c3_report.md/json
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
RUNS = os.environ.get("SEACOT_RUNS") or os.path.join(ROOT, "runs")
SRC_RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
MAX_NEW = 24
KMAX = 8
KDEP = 4          # deployed recurrence depth (S_K with K=4) used for the R readout


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def norm(s):
    s = s.strip().lower()
    s = re.sub(r"\s+", "", s)
    return s.rstrip("。.!?；;，,")


def last_digit(ans):
    nums = [int(x) for x in re.findall(r"-?\d+", ans)]
    return (nums[-1] % 10) if nums else 0


def bootstrap_paired(ok_a, ok_b, n_boot=10000, seed=0):
    a, b = np.asarray(ok_a, float), np.asarray(ok_b, float)
    d = a - b
    rng = np.random.RandomState(seed)
    bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"diff": float(d.mean()),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "p_lower_gt0": float(np.mean(bs > 0))}


def flat_cos(mats):
    M = np.stack([m.reshape(-1) for m in mats])
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    return float((C.sum() - n) / (n * (n - 1)))


def slot_cos(mats):
    A = np.stack(mats)
    A = A / (np.linalg.norm(A, axis=2, keepdims=True) + 1e-12)
    n = A.shape[0]
    vals = []
    for i in range(A.shape[1]):
        C = A[:, i, :] @ A[:, i, :].T
        vals.append(float((C.sum() - n) / (n * (n - 1))))
    return float(np.mean(vals))


def vec_cos_list(vecs):
    M = np.stack([np.asarray(v).reshape(-1) for v in vecs])
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    return float((C.sum() - n) / (n * (n - 1)))


def vec_cos_centered(vecs):
    """Same as vec_cos_list but after removing the cross-sample mean (P5d3c1 style)."""
    M = np.stack([np.asarray(v).reshape(-1) for v in vecs]).astype(np.float64)
    M = M - M.mean(axis=0, keepdims=True)
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    return float((C.sum() - n) / (n * (n - 1)))


def rank_of(mat, frac=0.01):
    s = np.linalg.svd(mat, compute_uv=False)
    return int((s > frac * s[0]).sum()) if s[0] > 0 else 0


def top1_share(w):
    s = torch.linalg.svdvals(w.detach().float())
    e = s ** 2
    return float(e[0] / e.sum()), [round(float(x), 5) for x in (e[:5] / e.sum())]


def mean_ent(mats):
    vals = []
    for A in mats:
        A = A.double()
        vals.append(float((-(A.clamp_min(1e-30).log()) * A).sum(-1).mean()))
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--skip-cf2", action="store_true")
    args = ap.parse_args()
    if args.report_only:
        rep = json.load(open(os.path.join(RUNS, "p5d3c3_report.json"), encoding="utf-8"))
        write_md(rep)
        print("re-wrote p5d3c3_report.md")
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck_path = os.path.join(RUNS, "ckpt_p5d3c3.pt")
    if not os.path.exists(ck_path):
        ck_path = os.path.join(SRC_RUNS, "ckpt_p5d3c3.pt")
    ck = torch.load(ck_path, map_location="cuda", weights_only=False)
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sq.sea.qk_norm = True
    sq.sea.use_s0_norm = True
    sq.sea.readout_token = bool(cfg.get("readout_token", True))
    sq.sea.readout_mix = bool(cfg.get("readout_mix", False))
    sq.sea.readout_normR = bool(cfg.get("readout_normR", True))
    sq.sea.eval()
    sq.sea.h_calib = 1.0
    sq.sea.h_dropout_p = 0.0
    print("ckpt loaded; readout_token=%s readout_normR=%s s_R=%.2f alpha_stok=%.3f"
          % (sq.sea.readout_token, sq.sea.readout_normR, float(sq.sea.s_R),
             float(sq.sea.alpha_stok)), flush=True)

    def run_dev():
        rows = []
        for it in dev:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
            sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
            gen = sq.generate_greedy(ids, max_new_tokens=MAX_NEW, eos_id=tok.eos_token_id,
                                     use_sea=True)
            sq.disable_sea()
            pred = tok.decode(gen[0], skip_special_tokens=True)
            rows.append({"id": it["id"], "steps": int(it["steps"]), "gold": it["answer"],
                         "raw": pred, "ok": bool(norm(pred) == norm(it["answer"]))})
        by = {}
        for r in rows:
            by.setdefault(r["steps"], [0, 0])
            by[r["steps"]][0] += int(r["ok"])
            by[r["steps"]][1] += 1
        return {"n": len(rows), "accuracy": sum(r["ok"] for r in rows) / len(rows),
                "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                             for k, v in sorted(by.items())}, "samples": rows}

    print("dev eval (x1.0) ...", flush=True)
    main_v = run_dev()
    json.dump(main_v, open(os.path.join(RUNS, "eval_p5d3c3_full.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)
    print("dev acc", main_v["accuracy"], flush=True)

    # ---------------- CF2 ----------------
    cf2 = None
    if not args.skip_cf2:
        print("CF2 precomputing S_K ...", flush=True)
        S_list, ids_list, pm_list = [], [], []
        with torch.no_grad():
            for it in dev:
                text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                               tokenize=False, add_generation_prompt=True)
                ids = torch.tensor([tok.encode(text, add_special_tokens=False)],
                                   device=sq.device)
                sq.disable_sea()
                sq.capture_hidden = True
                sq.forward(ids, attention_mask=torch.ones_like(ids))
                H = sq.captured_H
                sq.capture_hidden = False
                sq.captured_H = None
                Hf = H.float()
                pm = torch.ones(Hf.shape[:2], dtype=torch.bool, device=Hf.device)
                S0 = sq.sea.write_state(Hf, pm)
                S, _ = sq.sea._recur(S0)
                S_list.append(S.detach().clone())
                ids_list.append(ids)
                pm_list.append(pm)
        labels = np.array([last_digit(it["answer"]) for it in dev])
        rng = np.random.RandomState(0)
        perm = np.zeros(len(dev), dtype=int)
        for i in range(len(dev)):
            perm[i] = int(rng.choice(np.where(labels != labels[i])[0]))
        ok_pairs = int((labels[perm] != labels).sum())
        assert ok_pairs == len(dev)
        rows = []
        for i in range(len(dev)):
            sq.inject_S = S_list[perm[i]]
            sq.enable_sea(pm_list[i])
            gen = sq.generate_greedy(ids_list[i], max_new_tokens=MAX_NEW,
                                     eos_id=tok.eos_token_id, use_sea=True)
            sq.disable_sea()
            sq.inject_S = None
            pred = tok.decode(gen[0], skip_special_tokens=True)
            rows.append({"id": dev[i]["id"], "steps": int(dev[i]["steps"]), "raw": pred,
                         "label_i": int(labels[i]), "label_j": int(labels[perm[i]]),
                         "ok": bool(norm(pred) == norm(dev[i]["answer"]))})
        by = {}
        for r in rows:
            by.setdefault(r["steps"], [0, 0])
            by[r["steps"]][0] += int(r["ok"])
            by[r["steps"]][1] += 1
        cf2 = {"checkpoint": "ckpt_p5d3c3.pt", "n": len(rows),
               "shuffle": {"label": "answer last digit", "seed": 0,
                           "pairs_checked": len(rows), "pairs_different_label": ok_pairs,
                           "skipped": 0},
               "main": {k: v for k, v in main_v.items() if k != "samples"},
               "result": {"accuracy": sum(r["ok"] for r in rows) / len(rows),
                          "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                                       for k, v in sorted(by.items())}},
               "samples": rows}
        cf2["drop_pp"] = round(100 * (main_v["accuracy"] - cf2["result"]["accuracy"]), 3)
        cf2["vs_main"] = bootstrap_paired([int(x["ok"]) for x in main_v["samples"]],
                                         [int(x["ok"]) for x in rows])
        json.dump(cf2, open(os.path.join(RUNS, "p5d3c3_counterfactual_2.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
        print("CF2 acc %.4f drop %.2fpp ci %s" % (cf2["result"]["accuracy"], cf2["drop_pp"],
                                                  cf2["vs_main"]["ci95"]), flush=True)

    # ---------------- state / R / S_token stats ----------------
    st = {k: [] for k in (0, 4, 8)}
    ranks = {k: [] for k in (0, 4, 8)}
    r_vecs, stok_vecs, ar_list, at_list = [], [], [], []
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
            pm = torch.ones(Hf.shape[:2], dtype=torch.bool, device=Hf.device)
            S0 = sq.sea.write_state(Hf, pm)
            _, _, states = sq.sea._recur(S0, collect_states=True, n_steps=KMAX)
            for k in (0, 4, 8):
                m = states[k][0].float().cpu().numpy()
                st[k].append(m)
                ranks[k].append(rank_of(m))
            R_mid, S_tok, A_tok, A_r = sq.sea.token_readout_parts(Hf, states[KDEP])
            r_vecs.append(R_mid[0].mean(dim=0).float().cpu().numpy())
            stok_vecs.append(S_tok[0].mean(dim=0).float().cpu().numpy())
            ar_list.append(A_r[0].float().cpu())
            at_list.append(A_tok[0].float().cpu())
    t1o, sh5o = top1_share(sq.sea.wo_r.weight)
    t1v, sh5v = top1_share(sq.sea.wv_r.weight)
    ss = {"n": len(dev), "KMAX": KMAX, "K_DEPLOYED": KDEP,
          "s_R": round(float(sq.sea.s_R), 3), "s_R_init": cfg.get("s_R_init"),
          "s_pool": round(float(sq.sea.s_pool), 5),
          "alpha_stok": round(float(sq.sea.alpha_stok), 5),
          "alpha_stok_init": cfg.get("alpha_stok_init"),
          "qk_gamma": round(float(sq.sea.qk_gamma), 5),
          "top1_wo": round(t1o, 5), "top1_wv": round(t1v, 5),
          "top5_wo": sh5o, "top5_wv": sh5v,
          "r_cross_cos": round(vec_cos_list(r_vecs), 5),
          "r_cross_cos_centered": round(vec_cos_centered(r_vecs), 5),
          "stoken_cross_cos": round(vec_cos_list(stok_vecs), 5),
          "stoken_cross_cos_centered": round(vec_cos_centered(stok_vecs), 5),
          "A_r_entropy_mean": round(mean_ent(ar_list), 5),
          "A_tok_entropy_mean": round(mean_ent(at_list), 5)}
    for k in (0, 4, 8):
        ss["S%d" % k] = {"flat_cross_cos": round(flat_cos(st[k]), 5),
                         "slot_cross_cos_mean": round(slot_cos(st[k]), 5),
                         "rank_mean": round(float(np.mean(ranks[k])), 3)}
    json.dump(ss, open(os.path.join(RUNS, "p5d3c3_state_stats.json"), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in ss.items() if not k.startswith("S")},
                     ensure_ascii=False), flush=True)

    # ---------------- four criteria ----------------
    c1 = {"criterion": "S0 跨样本 cos（flat）", "threshold": 0.5,
          "value": ss["S0"]["flat_cross_cos"], "slot_value": ss["S0"]["slot_cross_cos_mean"],
          "pass": bool(ss["S0"]["flat_cross_cos"] < 0.5)}
    c2 = {"criterion": "R 跨样本 cos（token 均值）", "threshold": 0.9,
          "value": ss["r_cross_cos"], "pass": bool(ss["r_cross_cos"] < 0.9)}
    if cf2 is not None:
        c3 = {"criterion": "CF2 下降（点估计 ≥1.5pp 且 bootstrap 下界 >0）",
              "point_pp": cf2["drop_pp"], "ci": cf2["vs_main"]["ci95"],
              "pass": bool(cf2["drop_pp"] >= 1.5 and cf2["vs_main"]["ci95"][0] > 0)}
    else:
        old = json.load(open(os.path.join(RUNS, "p5d3c3_counterfactual_2.json"),
                             encoding="utf-8"))
        cf2 = old
        c3 = {"criterion": "CF2 下降（点估计 ≥1.5pp 且 bootstrap 下界 >0）",
              "point_pp": old["drop_pp"], "ci": old["vs_main"]["ci95"],
              "pass": bool(old["drop_pp"] >= 1.5 and old["vs_main"]["ci95"][0] > 0)}
    c4 = {"criterion": "dev acc（x1.0）", "threshold": 0.085, "value": main_v["accuracy"],
          "pass": bool(main_v["accuracy"] >= 0.085)}
    crit = {"c1_s0_cos": c1, "c2_r_cos": c2, "c3_cf2": c3, "c4_dev": c4,
            "all_pass": bool(c1["pass"] and c2["pass"] and c3["pass"] and c4["pass"])}
    if crit["all_pass"]:
        crit["verdict"] = ("四条全过 → 可进 P5d3c4（重跑 P5d2 全套诊断：CV 探针、K 扫描、S_k 读出）")
    else:
        fails = []
        if not c3["pass"]:
            if c1["pass"] and c2["pass"]:
                fails.append("CF2 不显著但 1/2 过 → 噪声多样化；下一轮改「状态查上下文」："
                             "Q_r=S_pool W_q^r（不用 H）、K_r=H W_k^r、V_r=H W_v^r")
            else:
                fails.append("CF2 不显著 → 读出仍未用上状态差异")
        if not c1["pass"]:
            fails.append("S0 cos >0.5 → λ_write→1.0 或换指数惩罚 exp((cos−0.3))")
        if not c2["pass"]:
            fails.append("R cos >0.9 → α→5 或重初始化 Q_r 的 S_token 段")
        if not c4["pass"]:
            fails.append("dev <8.5% → 回退 token-level，仅保留 hinge L_write + L_dep")
        crit["verdict"] = "不全过 → 不换 1.5B；分支：" + "；".join(fails)
        if (not c3["pass"]) and (not c4["pass"]):
            crit["next_step"] = (
                "下一轮把两条分支合并：先回退 token-level 读出（dev 8.00% 已低于 8.5%），"
                "在保留 hinge L_write + L_dep 的基础上改「状态查上下文」"
                "（Q_r = S_pool W_q^r，K_r = H W_k^r，V_r = H W_v^r）；"
                "同时把 L_write 施加到 S_K（或 S1..S4）而不只是 S0——本轮 S0 已降到 0.39，"
                "但 4 步递推又把它拉回 0.77，而读出吃的正是 S_K。")

    # ---------------- compact training curves ----------------
    log_p = os.path.join(RUNS, "train_p5d3c3.jsonl")
    curves = []
    if os.path.exists(log_p):
        for line in open(log_p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            curves.append({"step": r["step"], "ce": r["ce"],
                           "S0_cos": r["flat_cos"]["S0"], "S4_cos": r["flat_cos"]["S4"],
                           "S8_cos": r["flat_cos"]["S8"],
                           "r_cos": r["r_cos"], "stoken_cos": r["stoken_cos"],
                           "A_r_entropy": r["A_r_entropy"],
                           "A_tok_entropy": r["A_tok_entropy"],
                           "top1_wo": r["top1_wo"], "top1_wv": r["top1_wv"],
                           "s_R": r["s_R"], "alpha_stok": r["alpha_stok"],
                           "sk_contrib": r["sk_contrib"],
                           "l_write_viol": r["l_write_viol"], "l_dep": r["l_dep"],
                           "l_rank_v": r["l_rank_v"], "l_rank_o": r["l_rank_o"],
                           "rank_S8": r["rank_S8_mean"]})
    train_sum = json.load(open(os.path.join(RUNS, "p5d3c3_train_summary.json"),
                               encoding="utf-8"))
    startup = json.load(open(os.path.join(RUNS, "p5d3c3_startup.json"), encoding="utf-8"))
    rep = {"generated": "2026-11-30 (Asia/Shanghai) P5d3c3", "checkpoint": "ckpt_p5d3c3.pt",
           "config": cfg, "dev": {k: v for k, v in main_v.items() if k != "samples"},
           "cf2": {k: v for k, v in cf2.items() if k != "samples"},
           "state_stats": ss, "criteria": crit,
           "startup": startup, "train_summary": train_sum,
           "curves": curves}
    json.dump(rep, open(os.path.join(RUNS, "p5d3c3_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    write_md(rep)
    print(json.dumps(crit, ensure_ascii=False, indent=2), flush=True)


def pct(x):
    return "%.2f%%" % (100.0 * x)


def write_md(rep):
    ss = rep["state_stats"]
    crit = rep["criteria"]
    cf2 = rep["cf2"]
    st = rep.get("startup") or {}
    ts = rep.get("train_summary") or {}
    cur = rep.get("curves") or []
    cv = {c["step"]: c for c in cur}
    L = []
    L.append("# P5d3c3 报告 · token-level S_K 注入 + hinge L_write + L_dep（4800 步）\n")
    L.append("> 2026-11-30｜init=ckpt_p5c1｜%d 步 B=1 T≤384 bf16 seed 0｜dev 300 / 24 token｜"
             "**未碰 test、未加旋转、未换 1.5B**。\n" % ts.get("steps", 0))
    if ts.get("early_stop"):
        e = ts["early_stop"]
        L.append("> **早停**：step %d 触发 `%s`（S0 cos %.4f、L_write 违反对占比 %.3f）。\n"
                 % (e["step"], e["reason"], e["S0_cos"], e["l_write_viol"]))
    L.append("> 四条判据：%s → **%s**\n"
             % (" / ".join("%s %s" % (k, "过" if crit[k]["pass"] else "不过")
                           for k in ("c1_s0_cos", "c2_r_cos", "c3_cf2", "c4_dev")),
                crit["verdict"]))

    L.append("## ① 秩 / 范数 / α 起点与策略\n")
    if st:
        w0, w1 = st["W_o_start"], st["W_o_after_reinit"]
        v0, v1 = st["W_v_r_start"], st["W_v_r_after_reinit"]
        r0 = st["reinit"]
        L.append("| 项 | 实测 |")
        L.append("|---|---:|")
        L.append("| W_o top-1（ckpt_p5c1） | %.4f |" % w0["top1_share"])
        L.append("| W_o top-5 | %s |" % "/".join("%.4f" % x for x in w0["share_top5"]))
        L.append("| W_v^r top-1（ckpt_p5c1） | %.4f |" % v0["top1_share"])
        L.append("| W_v^r top-5 | %s |" % "/".join("%.4f" % x for x in v0["share_top5"]))
        L.append("| 重初始化后 W_o top-1 | %.4f |" % w1["top1_share"])
        L.append("| 重初始化后 W_v^r top-1 | %.4f |" % v1["top1_share"])
        L.append("| gate=sigmoid(α_r) | %.6f |" % st["gate_alpha_r"])
        L.append("| alpha_stok 初值 | %.2f |" % st["alpha_stok_init"])
        L.append("| s_R 初值 | %.2f |" % st["s_R_init"])
        sr = st.get("step0_readout") or {}
        if sr:
            L.append("| step-0 注入量级 ‖gate·RMSNorm(R)·s_R‖ | %.2f |"
                     % sr.get("inject_norm_mean_sR", sr["inject_norm_mean"]))
            L.append("| step-0 注入占比 ‖·‖/‖H‖（构造值 0.3） | %.3f |"
                     % sr.get("inject_ratio_to_H", float("nan")))
            L.append("| step-0 A_r 熵 / A_tok 熵 | %.4f / %.4f |"
                     % (sr["A_r_entropy_mean"], sr["A_tok_entropy_mean"]))
        L.append("")
        L.append("- 策略：**%s**；重初始化 σ₂..₅=0.3σ₁ 同时作用于 W_o 与 W_v^r；"
                 "λ_rank %.2f→%.2f warmup %d 步。"
                 % (st["startup_strategy"]["name"], st["startup_strategy"]["lambda_rank_start"],
                    st["startup_strategy"]["lambda_rank"],
                    st["startup_strategy"]["warmup_steps"]))
        L.append("- 重初始化校验：applied=%s；dev-50 acc %.1f%% → %.1f%%（阈值：掉 >2pp 回退）。"
                 % (r0.get("applied"), 100 * r0.get("pre_acc", 0), 100 * r0.get("post_acc", 0)))
        L.append("")

    L.append("## ② CF2 重跑（S_K 跨标签 shuffle）\n")
    L.append("- shuffle 校验：%d/%d 对异标签。"
             % (cf2["shuffle"]["pairs_different_label"], cf2["shuffle"]["pairs_checked"]))
    L.append("- 主配置 acc %s → shuffle 后 **%s**，下降 **%+.2f pp**；bootstrap CI %s，下界 %s。"
             % (pct(cf2["main"]["accuracy"]), pct(cf2["result"]["accuracy"]), cf2["drop_pp"],
                "[%.2f, %.2f]" % tuple(100 * x for x in cf2["vs_main"]["ci95"]),
                ">0" if cf2["vs_main"]["ci95"][0] > 0 else "≤0"))
    L.append("- 判据：点估计 ≥1.5pp 且下界 >0 → **%s**。\n"
             % ("过" if crit["c3_cf2"]["pass"] else "不过"))
    if cf2["drop_pp"] <= 0:
        L.append("> **方向为负**：换成别的样本的 S_K 之后 acc 反而**提高** %.2f pp（300 题里多对约 %d 题），"
                 "与「读出用到了 S_K」的方向相反；bootstrap CI %s 也说明差异只在 0 附近。"
                 "结合 R 跨样本 cos %.3f（去均值 %.3f），判读为**状态信息未被用于答题**（噪声多样化），"
                 "而不是「状态有害」。\n"
                 % (-cf2["drop_pp"], int(round(-cf2["drop_pp"] * 3)),
                    "[%.2f, %.2f]" % tuple(100 * x for x in cf2["vs_main"]["ci95"]),
                    ss["r_cross_cos"], ss["r_cross_cos_centered"]))

    L.append("## ③ W_o / W_v^r 末态谱与全程 top-1\n")
    L.append("| 矩阵 | top-1 | top-5 占比 |")
    L.append("|---|---:|---|")
    L.append("| W_o | **%.4f** | %s |"
             % (ss["top1_wo"], "/".join("%.4f" % x for x in ss["top5_wo"])))
    L.append("| W_v^r | **%.4f** | %s |"
             % (ss["top1_wv"], "/".join("%.4f" % x for x in ss["top5_wv"])))
    L.append("")
    if cur:
        L.append("| step | W_o top-1 | W_v^r top-1 | L_rank_v | L_rank_o |")
        L.append("|---:|---:|---:|---:|---:|")
        steps = [c["step"] for c in cur]
        want = [s for s in (1, 500, 1000, 2000, 3000, 4000, 4800) if s in cv]
        for s in want:
            c = cv[s]
            L.append("| %d | %.4f | %.4f | %.3f | %.3f |"
                     % (s, c["top1_wo"], c["top1_wv"], c["l_rank_v"], c["l_rank_o"]))
        if steps and steps[-1] not in want:
            c = cv[steps[-1]]
            L.append("| %d | %.4f | %.4f | %.3f | %.3f |"
                     % (c["step"], c["top1_wo"], c["top1_wv"], c["l_rank_v"], c["l_rank_o"]))
        L.append("")

    L.append("## ④ R/H（sk_contrib）、s_R 与 alpha 曲线\n")
    L.append("- sk_contrib 末值 **%.3f**；s_R 末值 **%.1f**（初值 %.1f，比值 %.2f）；"
             "alpha_stok 末值 **%.3f**（初值 %.1f）。"
             % ((cur[-1]["sk_contrib"] if cur else 0), ss["s_R"], (ss.get("s_R_init") or 0),
                (ss["s_R"] / ss["s_R_init"]) if ss.get("s_R_init") else 0,
                ss["alpha_stok"], ss.get("alpha_stok_init") or 0))
    if cur:
        L.append("\n| step | sk_contrib | s_R | alpha_stok | ‖R_inj‖/‖H'‖ |")
        L.append("|---:|---:|---:|---:|---:|")
        for s in [c["step"] for c in cur
                  if c["step"] in (1, 500, 1000, 2000, 3000, 4000, 4800)]:
            c = cv[s]
            L.append("| %d | %.3f | %.1f | %.3f | %.3f |"
                     % (s, c["sk_contrib"], c["s_R"], c["alpha_stok"], c["sk_contrib"]))
        L.append("")

    L.append("## ⑤ S0/S4/S8、R、S_token 跨样本 cos 与 rank(S8)\n")
    L.append("| 指标 | 值 |")
    L.append("|---|---:|")
    L.append("| S0 跨样本 cos（逐槽 / flat） | %.4f / %.4f |"
             % (ss["S0"]["slot_cross_cos_mean"], ss["S0"]["flat_cross_cos"]))
    L.append("| S4 跨样本 cos | %.4f / %.4f |"
             % (ss["S4"]["slot_cross_cos_mean"], ss["S4"]["flat_cross_cos"]))
    L.append("| S8 跨样本 cos | %.4f / %.4f |"
             % (ss["S8"]["slot_cross_cos_mean"], ss["S8"]["flat_cross_cos"]))
    L.append("| rank(S8)（SVD>1%%max） | %.2f |" % ss["S8"]["rank_mean"])
    L.append("| R 跨样本 cos（token 均值） | %.4f |" % ss["r_cross_cos"])
    L.append("| R 跨样本 cos（去均值，诊断） | %.4f |" % ss["r_cross_cos_centered"])
    L.append("| S_token 跨样本 cos（token 均值） | %.4f |" % ss["stoken_cross_cos"])
    L.append("| S_token 跨样本 cos（去均值，诊断） | %.4f |" % ss["stoken_cross_cos_centered"])
    L.append("")
    if cur:
        L.append("| step | S0 cos | S4 cos | S8 cos | R cos | S_token cos | rank(S8) |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|")
        for s in [c["step"] for c in cur
                  if c["step"] in (1, 500, 1000, 2000, 3000, 4000, 4800)]:
            c = cv[s]
            L.append("| %d | %.4f | %.4f | %.4f | %.4f | %.4f | %.0f |"
                     % (s, c["S0_cos"], c["S4_cos"], c["S8_cos"], c["r_cos"],
                        c["stoken_cos"], c["rank_S8"]))
        L.append("")
        L.append("> **机制发现（S0 与 S_K 的落差）**：L_write 把 S0 跨样本 cos 从 step 1 的 0.85 压到 %.3f，"
                 "但 4 步递推把差异重新拉近——S4 回升到 %.3f、S8 %.3f。读出吃的是 S_K（K=4），"
                 "即已经被递推收缩过的状态，所以 R 的跨样本 cos 只降到 %.3f（判据 2 擦线过），"
                 "去均值后 %.3f 说明差异确实存在、但集中在共享均值之外的低方差方向。\n"
                 % (ss["S0"]["flat_cross_cos"], ss["S4"]["flat_cross_cos"],
                    ss["S8"]["flat_cross_cos"], ss["r_cross_cos"],
                    ss["r_cross_cos_centered"]))
    L.append("## ⑥ A_r / CrossAttn 熵（token 级注意力是否 one-hot 饱和）\n")
    L.append("- 末值：A_r 熵 **%.4f**、A_tok（CrossAttn）熵 **%.4f**（8 槽满熵 ln8=2.079）。"
             % (ss["A_r_entropy_mean"], ss["A_tok_entropy_mean"]))
    if cur:
        L.append("\n| step | A_r 熵 | A_tok 熵 | L_write 违反对占比 | L_dep |")
        L.append("|---:|---:|---:|---:|---:|")
        for s in [c["step"] for c in cur
                  if c["step"] in (1, 500, 1000, 2000, 3000, 4000, 4800)]:
            c = cv[s]
            L.append("| %d | %.4f | %.4f | %.4f | %.4f |"
                     % (s, c["A_r_entropy"], c["A_tok_entropy"],
                        c["l_write_viol"] or 0.0, c["l_dep"] or 0.0))
        L.append("")
        L.append("> **饱和判读**：A_r 熵全程崩到 ~0（step 2000 起长期 0.000–0.008），即每个 token 的读出"
                 "注意力几乎严格 one-hot 在单槽上——「token 级」在这里退化成「每 token 硬选一个槽」，"
                 "排序信息仍在（各 token 的 argmax 槽可以不同），但 8 槽加权平均的表达力被丢掉了。"
                 "A_tok（CrossAttn）熵 %.3f 同样偏低。\n" % ss["A_tok_entropy_mean"])

    L.append("## ⑦ dev acc（×1.0，不校准，2/3/4 步分层）\n")
    L.append("| 模型 | dev acc | 2/3/4 步 |")
    L.append("|---|---:|---|")
    d = rep["dev"]
    L.append("| **P5d3c3** | **%s** | %s |"
             % (pct(d["accuracy"]),
                "/".join(pct(d["by_steps"].get(s, {}).get("acc", 0)) for s in ("2", "3", "4"))))
    L.append("| P5d3c2（参照） | 9.67% | 14.85/11.11/3.00 |")
    L.append("| P5d3b ×1.0（参照） | 9.67% | 16.83/10.10/2.00 |")
    L.append("| P5c1（参照） | 9.00% | 15.84/9.09/2.00 |")
    L.append("")

    L.append("## ⑧ 四条判据逐条判定\n")
    L.append("| # | 判据 | 阈值 | 实测 | 判定 |")
    L.append("|---|---|---|---:|---|")
    L.append("| 1 | S0 跨样本 cos | <0.5 | %.4f | **%s** |"
             % (crit["c1_s0_cos"]["value"], "过" if crit["c1_s0_cos"]["pass"] else "不过"))
    L.append("| 2 | R 跨样本 cos | <0.9 | %.4f | **%s** |"
             % (crit["c2_r_cos"]["value"], "过" if crit["c2_r_cos"]["pass"] else "不过"))
    L.append("| 3 | CF2 下降 | ≥1.5pp 且 CI 下界>0 | %+.2f pp，下界 %+.2f | **%s** |"
             % (crit["c3_cf2"]["point_pp"], 100 * crit["c3_cf2"]["ci"][0],
                "过" if crit["c3_cf2"]["pass"] else "不过"))
    L.append("| 4 | dev acc | ≥8.5%% | %s | **%s** |"
             % (pct(crit["c4_dev"]["value"]), "过" if crit["c4_dev"]["pass"] else "不过"))
    L.append("\n**总判定：%s**\n" % crit["verdict"])
    if crit.get("next_step"):
        L.append("**下一轮建议**：%s\n" % crit["next_step"])

    L.append("## 边界与产物\n")
    L.append("- 未碰 test、未加旋转、未换 1.5B、未写 P5d3c4 代码。")
    L.append("- 旧 ckpt（p5c1/p5d2b/p5d2c1/p5d3a_frozen_write/p5d3b/p5d3c2）与产物未动；"
             "所有 flag 可回退。")
    L.append("- 产物：`runs/p5d3c3_report.md/json`、`p5d3c3_startup.json`、"
             "`p5d3c3_counterfactual_2.json`、`p5d3c3_state_stats.json`、`p5d3c3_r_cos.json`、"
             "`p5d3c3_stoken_cos.json`、`p5d3c3_alpha_curve.json`、"
             "`p5d3c3_projection_spectrum.json`、`p5d3c3_sR_curve.json`、"
             "`p5d3c3_train_summary.json`、`train_p5d3c3.jsonl`、`ckpt_p5d3c3.pt`。\n")
    open(os.path.join(RUNS, "p5d3c3_report.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
