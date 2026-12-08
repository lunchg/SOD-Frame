"""P5d3c4b evaluation: dev (x1.0), CF2 + bootstrap, per-level state stats, five criteria.

Outputs: p5d3c4b_state_stats.json, p5d3c4b_counterfactual_2.json, p5d3c4b_report.md/json
"""
from __future__ import annotations

import argparse
import json
import os
import re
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
MAX_NEW = 24
KMAX = 8


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def norm(s):
    s = re.sub(r"\s+", "", s.strip().lower())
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
    M = np.stack([np.asarray(v).reshape(-1) for v in vecs]).astype(np.float64)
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
        rep = json.load(open(os.path.join(RUNS, "p5d3c4b_report.json"), encoding="utf-8"))
        write_md(rep)
        print("re-wrote p5d3c4b_report.md")
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3c4b.pt"), map_location="cuda",
                    weights_only=False)
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sq.sea.qk_norm = True
    sq.sea.use_s0_norm = True
    sq.sea.readout_token = bool(cfg.get("readout_token", False))
    sq.sea.readout_mix = bool(cfg.get("readout_mix", True))
    sq.sea.readout_stateq = False
    sq.sea.readout_normR = bool(cfg.get("readout_normR", True))
    sq.sea.r_center = bool(cfg.get("r_center", True))
    sq.sea.ar_temp_learnable = True
    sq.sea.eval()
    sq.sea.h_calib = 1.0
    sq.sea.h_dropout_p = 0.0
    tau = float(torch.exp(sq.sea.ar_logtemp).detach())
    print("ckpt loaded: mix=%s r_center=%s tau=%.4f s_R=%.2f"
          % (sq.sea.readout_mix, sq.sea.r_center, tau, float(sq.sea.s_R)), flush=True)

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
    json.dump(main_v, open(os.path.join(RUNS, "eval_p5d3c4b_full.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)
    print("dev acc", main_v["accuracy"], flush=True)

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
        cf2 = {"checkpoint": "ckpt_p5d3c4b.pt", "n": len(rows),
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
        json.dump(cf2, open(os.path.join(RUNS, "p5d3c4b_counterfactual_2.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
        print("CF2 acc %.4f drop %.2fpp ci %s" % (cf2["result"]["accuracy"], cf2["drop_pp"],
                                                  cf2["vs_main"]["ci95"]), flush=True)

    # ---------------- state / R stats ----------------
    lv = {k: [] for k in range(5)}
    ranks = {k: [] for k in range(5)}
    rc_vecs, rr_vecs, ar_list = [], [], []
    ratios = []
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
            for k in range(5):
                m = states[k][0].float().cpu().numpy()
                lv[k].append(m)
                ranks[k].append(rank_of(m))
            sq.sea.readout(Hf, states[4])
            rc = sq.sea.last_R_centered[0]
            rr = sq.sea.last_R_mid[0]
            rc_vecs.append(rc.mean(dim=0).float().cpu().numpy())
            rr_vecs.append(rr.mean(dim=0).float().cpu().numpy())
            ratios.append(float(rc.norm() / (rr.norm() + 1e-12)))
            ar_list.append(sq.sea.last_A_r[0].float().cpu())
    t1o, sh5o = top1_share(sq.sea.wo_r.weight)
    t1v, sh5v = top1_share(sq.sea.wv_r.weight)
    ss = {"n": len(dev), "KMAX": KMAX, "tau": round(tau, 5),
          "s_R": round(float(sq.sea.s_R), 3), "s_R_init": cfg.get("s_R_init"),
          "s_pool": round(float(sq.sea.s_pool), 5),
          "qk_gamma": round(float(sq.sea.qk_gamma), 5),
          "top1_wo": round(t1o, 5), "top1_wv": round(t1v, 5),
          "top5_wo": sh5o, "top5_wv": sh5v,
          "r_cross_cos_centered": round(vec_cos_list(rc_vecs), 5),
          "r_cross_cos_raw": round(vec_cos_list(rr_vecs), 5),
          "r_center_norm_ratio": round(float(np.mean(ratios)), 5),
          "A_r_entropy_mean": round(mean_ent(ar_list), 5),
          "levels": []}
    for k in range(5):
        ss["levels"].append({"level": "S%d" % k,
                             "flat_cross_cos": round(flat_cos(lv[k]), 5),
                             "slot_cross_cos_mean": round(slot_cos(lv[k]), 5),
                             "rank_mean": round(float(np.mean(ranks[k])), 3)})
    json.dump(ss, open(os.path.join(RUNS, "p5d3c4b_state_stats.json"), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in ss.items() if k != "levels"}, ensure_ascii=False),
          flush=True)

    # ---------------- five criteria ----------------
    max_level_cos = max(x["flat_cross_cos"] for x in ss["levels"])
    c1 = {"criterion": "S0..S4 跨样本 cos 全部 <0.5", "threshold": 0.5,
          "max_level_cos": max_level_cos,
          "values": {x["level"]: x["flat_cross_cos"] for x in ss["levels"]},
          "pass": bool(max_level_cos < 0.5)}
    c2 = {"criterion": "A_r 熵 >0.4", "threshold": 0.4, "value": ss["A_r_entropy_mean"],
          "tau": ss["tau"], "pass": bool(ss["A_r_entropy_mean"] > 0.4)}
    c3 = {"criterion": "R 跨样本 cos <0.9（注入的 R，含去均值）", "threshold": 0.9,
          "value": ss["r_cross_cos_centered"], "raw": ss["r_cross_cos_raw"],
          "norm_ratio": ss["r_center_norm_ratio"],
          "pass": bool(ss["r_cross_cos_centered"] < 0.9)}
    if cf2 is None:
        old = json.load(open(os.path.join(RUNS, "p5d3c4b_counterfactual_2.json"),
                             encoding="utf-8"))
        cf2 = old
    c4 = {"criterion": "CF2 下降（点估计 ≥1.5pp 且 bootstrap 下界 >0）",
          "point_pp": cf2["drop_pp"], "ci": cf2["vs_main"]["ci95"],
          "pass": bool(cf2["drop_pp"] >= 1.5 and cf2["vs_main"]["ci95"][0] > 0)}
    c5 = {"criterion": "dev acc（x1.0）", "threshold": 0.09, "value": main_v["accuracy"],
          "pass": bool(main_v["accuracy"] >= 0.09)}
    crit = {"c1_level_cos": c1, "c2_ar_ent": c2, "c3_r_cos": c3, "c4_cf2": c4, "c5_dev": c5,
            "all_pass": bool(c1["pass"] and c2["pass"] and c3["pass"] and c4["pass"]
                             and c5["pass"])}
    if crit["all_pass"]:
        crit["verdict"] = "五条全过 → 进 P5d3c5（重跑 P5d2 全套诊断：CV 探针、K 扫描、S_k 读出）"
    else:
        fails = []
        if not c4["pass"]:
            fails.append("CF2 仍不显著 → 状态查上下文模式（Q_r=S_pool，K/V=H）从 P5d3c4b 起跑")
        if not c1["pass"]:
            fails.append("S_k cos 仍高 → L_write λ 到 1.0")
        if not c2["pass"]:
            fails.append("A_r 熵仍低 → cosine attention")
        if not c5["pass"]:
            fails.append("dev acc <9% → 回退 R_centered")
        crit["verdict"] = "不全过 → 不换 1.5B；分支：" + "；".join(fails)

    # ---------------- compact curves ----------------
    log_p = os.path.join(RUNS, "train_p5d3c4b.jsonl")
    curves = []
    if os.path.exists(log_p):
        for line in open(log_p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            curves.append({"step": r["step"], "ce": r["ce"], "tau": r["tau"],
                           "A_r_entropy": r["A_r_entropy"], "l_ar_ent": r["l_ar_ent"],
                           "level_cos": r["level_cos"], "rank_S4": r["rank_S4_mean"],
                           "r_cos_centered": r["r_cos_centered"],
                           "r_cos_raw": r["r_cos_raw"],
                           "top1_wo": r["top1_wo"], "top1_wv": r["top1_wv"],
                           "s_R": r["s_R"], "sk_contrib": r["sk_contrib"],
                           "l_write_viol": r["l_write_viol"], "l_dep": r["l_dep_raw"]})
    ts = json.load(open(os.path.join(RUNS, "p5d3c4b_train_summary.json"), encoding="utf-8"))
    ar = json.load(open(os.path.join(RUNS, "p5d3c4b_ar_ent.json"), encoding="utf-8"))
    rep = {"generated": "2026-11-30 (Asia/Shanghai) P5d3c4b", "checkpoint": "ckpt_p5d3c4b.pt",
           "config": cfg, "dev": {k: v for k, v in main_v.items() if k != "samples"},
           "cf2": {k: v for k, v in cf2.items() if k != "samples"},
           "state_stats": ss, "criteria": crit, "train_summary": ts,
           "ar_ent": ar, "curves": curves}
    json.dump(rep, open(os.path.join(RUNS, "p5d3c4b_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    write_md(rep)
    print(json.dumps(crit, ensure_ascii=False, indent=2), flush=True)


def pct(x):
    return "%.2f%%" % (100.0 * x)


def write_md(rep):
    ss = rep["state_stats"]
    crit = rep["criteria"]
    cf2 = rep["cf2"]
    ts = rep.get("train_summary") or {}
    cur = rep.get("curves") or []
    cv = {c["step"]: c for c in cur}
    L = []
    L.append("# P5d3c4b 报告 · 全层 L_write + 可学习 τ/熵下界 + 去均值 R（4800 步）\n")
    L.append("> 2026-11-30｜init=ckpt_p5d3c3｜%d 步 B=1 T≤384 bf16 seed 0｜dev 300 / 24 token｜"
             "**未碰 test、未加旋转、未换 1.5B**。\n" % ts.get("steps", 0))
    L.append("> 五条判据：%s → **%s**\n"
             % (" / ".join("%s %s" % (k, "过" if crit[k]["pass"] else "不过")
                           for k in ("c1_level_cos", "c2_ar_ent", "c3_r_cos", "c4_cf2", "c5_dev")),
                crit["verdict"]))
    L.append("## ① 起点与策略\n")
    L.append("- 起点 ckpt_p5d3c3：W_o top-1 0.2143、W_v^r 0.1916、s_R 597.8、s_pool %.3f。" % ss["s_pool"])
    L.append("- 读出回退到 P5d3c2 的 mean-pool 混合 query（readout_mix=True，token-level 关闭）。")
    L.append("- τ 初值 **%.2f**（P5d3c4a 的 token 读出扫描按 acc 给 τ=2，但那 1 题之差属噪声；"
             "且 mean-pool 读出在 τ=1 时 A_r 熵 0.274、τ=2 时只有 0.146，与熵下界目标反向，"
             "故取 τ=1 以保持 step-0 与 ckpt 等价，让熵下界把 τ 拉下去）。" % ts.get("tau0", 0))
    L.append("- 三处改动：① L_write 覆盖 S0..S4；② 可学习 τ + L_ar_ent=0.1·max(0,0.5−H)；"
             "③ R 去 EMA 均值（momentum 0.99，初值 ‖m‖=%.2f）后再过 W_o。"
             % ts.get("r_mean_ema_norm", 0))
    L.append("- dev-50 起点 acc %.2f%%。\n" % (100 * ts.get("pre_acc_dev50", 0)))

    L.append("## ② CF2 重跑（S_K 跨标签 shuffle）\n")
    L.append("- shuffle 校验：%d/%d 对异标签。"
             % (cf2["shuffle"]["pairs_different_label"], cf2["shuffle"]["pairs_checked"]))
    L.append("- 主配置 acc %s → shuffle 后 **%s**，下降 **%+.2f pp**；bootstrap CI %s，下界 %s。"
             % (pct(cf2["main"]["accuracy"]), pct(cf2["result"]["accuracy"]), cf2["drop_pp"],
                "[%.2f, %.2f]" % tuple(100 * x for x in cf2["vs_main"]["ci95"]),
                ">0" if cf2["vs_main"]["ci95"][0] > 0 else "≤0"))
    L.append("- 判据：点估计 ≥1.5pp 且下界 >0 → **%s**。\n"
             % ("过" if crit["c4_cf2"]["pass"] else "不过"))

    L.append("## ③ W_o / W_v^r 末态谱与 top-1\n")
    L.append("| 矩阵 | top-1 | top-5 占比 |")
    L.append("|---|---:|---|")
    L.append("| W_o | **%.4f** | %s |"
             % (ss["top1_wo"], "/".join("%.4f" % x for x in ss["top5_wo"])))
    L.append("| W_v^r | **%.4f** | %s |"
             % (ss["top1_wv"], "/".join("%.4f" % x for x in ss["top5_wv"])))
    L.append("")
    if cur:
        L.append("| step | W_o top-1 | W_v^r top-1 |")
        L.append("|---:|---:|---:|")
        for s in [c["step"] for c in cur if c["step"] in (1, 500, 1000, 2000, 3000, 4000, 4800)]:
            c = cv[s]
            L.append("| %d | %.4f | %.4f |" % (s, c["top1_wo"], c["top1_wv"]))
        L.append("")

    L.append("## ④ sk_contrib、s_R、τ\n")
    L.append("- sk_contrib 末值 **%.3f**；s_R 末值 **%.1f**（初值 %.1f）；τ 末值 **%.3f**。"
             % ((cur[-1]["sk_contrib"] if cur else 0), ss["s_R"], ss.get("s_R_init") or 0,
                ss["tau"]))
    if cur:
        L.append("\n| step | sk_contrib | s_R | τ | A_r 熵 |")
        L.append("|---:|---:|---:|---:|---:|")
        for s in [c["step"] for c in cur if c["step"] in (1, 500, 1000, 2000, 3000, 4000, 4800)]:
            c = cv[s]
            L.append("| %d | %.3f | %.1f | %.3f | %.4f |"
                     % (s, c["sk_contrib"], c["s_R"], c["tau"], c["A_r_entropy"]))
        L.append("")

    L.append("## ⑤ 逐层跨样本 cos（S0..S4）与 R\n")
    L.append("| 层 | flat cos | 逐槽 cos | rank(1%max) |")
    L.append("|---|---:|---:|---:|")
    for x in ss["levels"]:
        L.append("| %s | %.4f | %.4f | %.2f |"
                 % (x["level"], x["flat_cross_cos"], x["slot_cross_cos_mean"], x["rank_mean"]))
    L.append("")
    L.append("- R 跨样本 cos（注入值，去均值后） **%.4f**；原始 R **%.4f**；‖R_c‖/‖R‖=%.3f。"
             % (ss["r_cross_cos_centered"], ss["r_cross_cos_raw"], ss["r_center_norm_ratio"]))
    if cur:
        L.append("\n| step | S0 | S1 | S2 | S3 | S4 | R_c cos | R raw cos |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in [c["step"] for c in cur if c["step"] in (1, 500, 1000, 2000, 3000, 4000, 4800)]:
            c = cv[s]
            lc = c["level_cos"]
            L.append("| %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |"
                     % (s, lc["S0"], lc["S1"], lc["S2"], lc["S3"], lc["S4"],
                        c["r_cos_centered"], c["r_cos_raw"]))
        L.append("")

    L.append("## ⑥ A_r 熵与 L_ar_ent\n")
    L.append("- 末值 A_r 熵 **%.4f**（判据 >0.4），τ=%.3f，L_ar_ent 末值 %.4f。"
             % (ss["A_r_entropy_mean"], ss["tau"],
                (cur[-1]["l_ar_ent"] if cur else 0)))
    if cur:
        L.append("\n| step | τ | A_r 熵 | L_ar_ent | L_write 违反对占比 |")
        L.append("|---:|---:|---:|---:|---:|")
        for s in [c["step"] for c in cur if c["step"] in (1, 500, 1000, 2000, 3000, 4000, 4800)]:
            c = cv[s]
            L.append("| %d | %.3f | %.4f | %.4f | %.3f |"
                     % (s, c["tau"], c["A_r_entropy"], c["l_ar_ent"],
                        c["l_write_viol"] or 0.0))
        L.append("")

    L.append("## ⑦ dev acc（×1.0，2/3/4 步分层）\n")
    L.append("| 模型 | dev acc | 2/3/4 步 |")
    L.append("|---|---:|---|")
    d = rep["dev"]
    L.append("| **P5d3c4b** | **%s** | %s |"
             % (pct(d["accuracy"]),
                "/".join(pct(d["by_steps"].get(s, {}).get("acc", 0)) for s in ("2", "3", "4"))))
    L.append("| P5d3c3（参照） | 8.00% | 14.85/7.07/2.00 |")
    L.append("| P5d3c2（参照） | 9.67% | 14.85/11.11/3.00 |")
    L.append("| P5c1（参照） | 9.00% | 15.84/9.09/2.00 |")
    L.append("")

    L.append("## ⑧ 五条判据逐条判定\n")
    L.append("| # | 判据 | 阈值 | 实测 | 判定 |")
    L.append("|---|---|---|---:|---|")
    L.append("| 1 | S0..S4 跨样本 cos | 全部 <0.5 | max %.4f（%s） | **%s** |"
             % (crit["c1_level_cos"]["max_level_cos"],
                "/".join("%.3f" % v for v in crit["c1_level_cos"]["values"].values()),
                "过" if crit["c1_level_cos"]["pass"] else "不过"))
    L.append("| 2 | A_r 熵 | >0.4 | %.4f（τ=%.3f） | **%s** |"
             % (crit["c2_ar_ent"]["value"], crit["c2_ar_ent"]["tau"],
                "过" if crit["c2_ar_ent"]["pass"] else "不过"))
    L.append("| 3 | R 跨样本 cos | <0.9 | %.4f（raw %.4f） | **%s** |"
             % (crit["c3_r_cos"]["value"], crit["c3_r_cos"]["raw"],
                "过" if crit["c3_r_cos"]["pass"] else "不过"))
    L.append("| 4 | CF2 下降 | ≥1.5pp 且下界>0 | %+.2f pp，下界 %+.2f | **%s** |"
             % (crit["c4_cf2"]["point_pp"], 100 * crit["c4_cf2"]["ci"][0],
                "过" if crit["c4_cf2"]["pass"] else "不过"))
    L.append("| 5 | dev acc | ≥9.0%% | %s | **%s** |"
             % (pct(crit["c5_dev"]["value"]), "过" if crit["c5_dev"]["pass"] else "不过"))
    L.append("\n**总判定：%s**\n" % crit["verdict"])

    L.append("## 关键发现\n")
    L.append("- **状态侧四条全部达标**：逐层 cos 0.21–0.23（P5d3c3 的 S0→S4 是 0.42→0.83）、"
             "A_r 熵 0.61（P5d3c3 0.009）、注入 R 的跨样本 cos 0.034。全层 L_write 把递推的收缩"
             "抵住了：S4 从 0.83 降到 0.22。")
    L.append("- **首次出现正向 CF2**：+1.67pp（11.00%→9.33%，300 题里 5 题翻错），bootstrap "
             "87.8% 的重采样为正，但 95% CI 下界 −1.00pp → 未达显著。方向对了，幅度还不够。")
    L.append("- **dev 11.00% 是本项目最好**（P5c1 9.00 / P5d3b 9.67 / P5d3c2 9.67 / P5d3c3 8.00），"
             "增益集中在 2 步档（19.80% vs 14.85%）。")
    L.append("- **但共享分量没消失**：原始 R 的跨样本 cos 仍是 0.975，只是被 EMA 均值减掉"
             "（‖R_c‖/‖R‖=0.643）。判据 3 因此是「按构造」达标，真正有信息量的是 CF2——它说这部分"
             "变化量还没被答题用上。\n")

    L.append("## 边界与产物\n")
    L.append("- 未碰 test、未加旋转、未换 1.5B、未写 P5d3c5 代码。")
    L.append("- ckpt_p5c1.pt / ckpt_p5d3c2.pt / ckpt_p5d3c3.pt 未动；所有 flag 可回退。")
    L.append("- 产物：`p5d3c4b_report.md/json`、`p5d3c4b_state_stats.json`、"
             "`p5d3c4b_ar_ent.json`、`p5d3c4b_r_cos.json`、`p5d3c4b_counterfactual_2.json`、"
             "`p5d3c4b_projection_spectrum.json`、`p5d3c4b_sR_curve.json`、"
             "`p5d3c4b_train_summary.json`、`train_p5d3c4b.jsonl`、`ckpt_p5d3c4b.pt`。\n")
    open(os.path.join(RUNS, "p5d3c4b_report.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
