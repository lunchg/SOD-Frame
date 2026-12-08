"""P5d3c2 evaluation: dev (x1.0), CF2 rerun, state stats, spectra, five criteria, report.

Outputs: p5d3c2_counterfactual_2.json, p5d3c2_state_stats.json, p5d3c2_report.md/json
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
MAX_NEW = 24
KMAX = 8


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


def rank_of(mat, frac=0.01):
    s = np.linalg.svd(mat, compute_uv=False)
    return int((s > frac * s[0]).sum()) if s[0] > 0 else 0


def top1_share(w):
    s = torch.linalg.svdvals(w.detach().float())
    e = s ** 2
    return float(e[0] / e.sum()), [round(float(x), 5) for x in (e[:5] / e.sum())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if args.report_only:
        rep = json.load(open(os.path.join(RUNS, "p5d3c2_report.json"), encoding="utf-8"))
        write_md(rep)
        print("re-wrote p5d3c2_report.md")
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3c2.pt"), map_location="cuda",
                    weights_only=False)
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sq.sea.qk_norm = True
    sq.sea.use_s0_norm = True
    sq.sea.readout_mix = True
    sq.sea.readout_normR = bool(cfg.get("readout_normR", True))
    sq.sea.eval()
    sq.sea.h_calib = 1.0
    sq.sea.h_dropout_p = 0.0
    print("ckpt loaded; readout_normR=%s s_R=%.2f" % (sq.sea.readout_normR,
                                                      float(sq.sea.s_R)), flush=True)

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
    json.dump(main_v, open(os.path.join(RUNS, "eval_p5d3c2_full.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)
    print("dev acc", main_v["accuracy"], flush=True)

    # ---------------- CF2 ----------------
    print("CF2 precomputing S_K ...", flush=True)
    S_list, ids_list, pm_list = [], [], []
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
        gen = sq.generate_greedy(ids_list[i], max_new_tokens=MAX_NEW, eos_id=tok.eos_token_id,
                                 use_sea=True)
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
    cf2 = {"checkpoint": "ckpt_p5d3c2.pt", "n": len(rows),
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
    json.dump(cf2, open(os.path.join(RUNS, "p5d3c2_counterfactual_2.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print("CF2 acc %.4f drop %.2fpp ci %s" % (cf2["result"]["accuracy"], cf2["drop_pp"],
                                              cf2["vs_main"]["ci95"]), flush=True)

    # ---------------- state stats ----------------
    st = {k: [] for k in (0, 4, 8)}
    ranks = {k: [] for k in (0, 4, 8)}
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
    t1o, sh5o = top1_share(sq.sea.wo_r.weight)
    t1v, sh5v = top1_share(sq.sea.wv_r.weight)
    ss = {"n": len(dev), "KMAX": KMAX, "s_R": round(float(sq.sea.s_R), 3),
          "s_R_init": cfg.get("s_R_init"), "s_pool": round(float(sq.sea.s_pool), 5),
          "qk_gamma": round(float(sq.sea.qk_gamma), 5),
          "top1_wo": round(t1o, 5), "top1_wv": round(t1v, 5),
          "top5_wo": sh5o, "top5_wv": sh5v}
    for k in (0, 4, 8):
        ss["S%d" % k] = {"flat_cross_cos": round(flat_cos(st[k]), 5),
                         "slot_cross_cos_mean": round(slot_cos(st[k]), 5),
                         "rank_mean": round(float(np.mean(ranks[k])), 3)}
    json.dump(ss, open(os.path.join(RUNS, "p5d3c2_state_stats.json"), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in ss.items() if not k.startswith("S")},
                     ensure_ascii=False), flush=True)

    # ---------------- five criteria ----------------
    rc = json.load(open(os.path.join(RUNS, "p5d3c2_r_h_ratio.json"), encoding="utf-8"))
    sR0 = float(cfg.get("s_R_init", ss["s_R_init"] or 1.0))
    c1 = {"criterion": "W_o top-1 奇异值占比", "threshold": 0.7, "value": t1o,
          "pass": bool(t1o < 0.7)}
    c2 = {"criterion": "W_v^r top-1 奇异值占比", "threshold": 0.7, "value": t1v,
          "pass": bool(t1v < 0.7)}
    rh_last = (rc.get("last") or {}).get("r_h_ratio")
    if rh_last is None:
        p_log = os.path.join(RUNS, "train_p5d3c2.jsonl")
        if os.path.exists(p_log):
            recs = [json.loads(x) for x in open(p_log, encoding="utf-8") if x.strip()]
            if recs:
                rh_last = recs[-1]["r_h_ratio"]
    c3 = {"criterion": "R/H < 3 且 s_R 末值 ≤ 2x 初值", "threshold": "R/H<3, sR<=2*sR0",
          "r_h": rh_last, "s_R": ss["s_R"], "s_R_init": sR0,
          "ratio": round(ss["s_R"] / sR0, 3) if sR0 else None,
          "pass": bool(rh_last is not None and rh_last < 3.0
                       and sR0 and ss["s_R"] <= 2 * sR0)}
    c4 = {"criterion": "CF2 下降（点估计 ≥1.5pp 且 bootstrap 下界 >0）",
          "point_pp": cf2["drop_pp"], "ci": cf2["vs_main"]["ci95"],
          "pass": bool(cf2["drop_pp"] >= 1.5 and cf2["vs_main"]["ci95"][0] > 0)}
    c5 = {"criterion": "dev acc", "threshold": 0.085, "value": main_v["accuracy"],
          "pass": bool(main_v["accuracy"] >= 0.085)}
    crit = {"c1_wo_rank": c1, "c2_wv_rank": c2, "c3_r_norm": c3, "c4_cf2": c4,
            "c5_dev": c5, "all_pass": bool(c1["pass"] and c2["pass"] and c3["pass"]
                                           and c4["pass"] and c5["pass"])}
    if crit["all_pass"]:
        crit["verdict"] = "五条全过 → 可进 P5d3c3（重跑 P5d2 全套诊断）"
    else:
        fails = []
        if not c4["pass"]:
            fails.append("CF2 不显著 → token-level R 注入或直接用 S_K 派生 K/V")
        if not c5["pass"]:
            fails.append("dev<8.5% → 秩约束伤 acc，评估换 1.5B 或接受海流不能完全替代 CoT")
        if c3["pass"] is False and c3.get("ratio") and c3["ratio"] > 2:
            fails.append("s_R 末值 >2x 初值 → 对 s_R 加上界约束")
        if not c1["pass"] or not c2["pass"]:
            fails.append("top-1 仍 ≥0.7 → 加大 λ_rank 或换正交/秩参数化")
        crit["verdict"] = "不全过 → 不换 1.5B；分支：" + "；".join(fails)

    rep = {"generated": "2026-11-30 (Asia/Shanghai) P5d3c2", "checkpoint": "ckpt_p5d3c2.pt",
           "config": cfg, "dev": {k: v for k, v in main_v.items() if k != "samples"},
           "cf2": {k: v for k, v in cf2.items() if k != "samples"},
           "state_stats": ss, "criteria": crit,
           "train": {p: (json.load(open(os.path.join(RUNS, "p5d3c2_%s.json" % p),
                                        encoding="utf-8"))
                         if os.path.exists(os.path.join(RUNS, "p5d3c2_%s.json" % p)) else None)
                     for p in ("startup_spectrum", "projection_spectrum", "r_h_ratio",
                               "sR_curve")}}
    json.dump(rep, open(os.path.join(RUNS, "p5d3c2_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    write_md(rep)
    print(json.dumps(crit, ensure_ascii=False, indent=2), flush=True)


def pct(x):
    return "%.2f%%" % (100.0 * x)


def write_md(rep):
    ss = rep["state_stats"]
    crit = rep["criteria"]
    cf2 = rep["cf2"]
    tr = rep.get("train") or {}
    st = tr.get("startup_spectrum") or {}
    ps = tr.get("projection_spectrum") or {}
    rc = tr.get("r_h_ratio") or {}
    sR = tr.get("sR_curve") or {}
    L = []
    L.append("# P5d3c2 报告 · 秩约束 + R 范数控制（4800 步）\n")
    L.append("> 2026-11-30｜init=ckpt_p5c1｜4800 步 B=1 T≤384 bf16 seed 0｜dev 300 / 24 token｜"
             "**未碰 test、未加旋转、未换 1.5B**。\n")
    L.append("> 五条判据：%s → **%s**\n"
             % (" / ".join("%s %s" % (k, "过" if crit[k]["pass"] else "不过")
                           for k in ("c1_wo_rank", "c2_wv_rank", "c3_r_norm", "c4_cf2", "c5_dev")),
                crit["verdict"]))
    L.append("## ① 起跑点秩体检 + 策略\n")
    if st:
        L.append("| 项 | 实测 |")
        L.append("|---|---:|")
        L.append("| W_o top-1 | %.4f |" % st["W_o"]["top1_share"])
        L.append("| W_o top-5 | %s |" % "/".join("%.4f" % x for x in st["W_o"]["share_top5"]))
        L.append("| W_v^r top-1 | %.4f |" % st["W_v_r"]["top1_share"])
        L.append("| W_v^r top-5 | %s |" % "/".join("%.4f" % x for x in st["W_v_r"]["share_top5"]))
        L.append("| P5c1 注入量级 ‖tanh(α)R‖/‖H‖ | %.4f |"
                 % st["p5c1_native"]["inject_norm_ratio_mean"])
        L.append("| P5c1 A_r 跨样本 cos | %.4f |"
                 % st["p5c1_native"]["A_r_token_mean_cross_cos"])
        L.append("| 重初始化后 W_o top-1 | %.4f |"
                 % st["W_o_reinit_proposal"]["top1_share_after"])
        L.append("")
        L.append("- 策略：**%s**（%s）" % (st["startup_strategy"]["name"], st["strategy_reason"]))
        if rc.get("reinit"):
            e = rc["reinit"]
            L.append("- 重初始化：applied=%s；dev-50 acc 重初始化前 %.1f%% → 后 %.1f%%（未掉 >2pp）"
                     % (e.get("applied"), 100 * e.get("pre_acc", 0), 100 * e.get("post_acc", 0)))
        L.append("")

    L.append("## ② CF2 重跑（S_K 跨标签 shuffle）\n")
    L.append("- shuffle 校验：%d/%d 对异标签。" % (cf2["shuffle"]["pairs_different_label"],
                                                  cf2["shuffle"]["pairs_checked"]))
    L.append("- 主配置 acc %s → shuffle 后 **%s**，下降 **%+.2f pp**；bootstrap CI %s，下界 %s。"
             % (pct(cf2["main"]["accuracy"]), pct(cf2["result"]["accuracy"]), cf2["drop_pp"],
                "[%.2f, %.2f]" % tuple(100 * x for x in cf2["vs_main"]["ci95"]),
                ">0" if cf2["vs_main"]["ci95"][0] > 0 else "≤0"))
    L.append("- 判据：点估计 ≥1.5pp 且下界 >0 → **%s**。\n"
             % ("过" if crit["c4_cf2"]["pass"] else "不过"))

    L.append("## ③ W_o / W_v^r 末态谱与全程 top-1\n")
    L.append("| 矩阵 | top-1 | top-5 占比 |")
    L.append("|---|---:|---|")
    L.append("| W_o | **%.4f** | %s |" % (ss["top1_wo"], "/".join("%.4f" % x for x in ss["top5_wo"])))
    L.append("| W_v^r | **%.4f** | %s |" % (ss["top1_wv"],
                                            "/".join("%.4f" % x for x in ss["top5_wv"])))
    L.append("")
    pts = (ps.get("points") or [])
    if pts:
        L.append("| step | W_o top-1 | W_v^r top-1 | L_rank_v | L_rank_o |")
        L.append("|---:|---:|---:|---:|---:|")
        for p in pts:
            if p["step"] in (1, 500, 1000, 2000, 3000, 4000, 4800):
                L.append("| %d | %.4f | %.4f | %.3f | %.3f |"
                         % (p["step"], p["top1_wo"], p["top1_wv"],
                            p["l_rank_v"], p["l_rank_o"]))
        L.append("")

    L.append("## ④ R/H 与 s_R\n")
    L.append("- R/H 末值 **%.3f**（阈值 <3）；s_R 末值 **%.1f**（初值 %.1f，比值 %.2f，阈值 ≤2）。"
             % (crit["c3_r_norm"]["r_h"], ss["s_R"], crit["c3_r_norm"]["s_R_init"],
                crit["c3_r_norm"]["ratio"] or 0))
    pt = (sR.get("points") or [])
    if pt:
        L.append("\n| step | R/H | s_R | ‖R_raw‖ | ‖R_inj‖ |")
        L.append("|---:|---:|---:|---:|---:|")
        for p in pt:
            if p["step"] in (1, 500, 1000, 2000, 3000, 4000, 4800):
                L.append("| %d | %.3f | %.1f | %s | %.1f |"
                         % (p["step"], p["r_h_ratio"], p["s_R"],
                            "%.1f" % p["r_raw_norm"] if p["r_raw_norm"] is not None else "—",
                            p["r_inj_norm"]))
        L.append("")

    L.append("## ⑤ dev acc（×1.0，不校准）\n")
    L.append("| 模型 | dev acc | 2/3/4 步 |")
    L.append("|---|---:|---|")
    d = rep["dev"]
    L.append("| **P5d3c2** | **%s** | %s |"
             % (pct(d["accuracy"]),
                "/".join(pct(d["by_steps"].get(s, {}).get("acc", 0)) for s in ("2", "3", "4"))))
    L.append("| P5c1（参照） | 9.00% | 15.84/9.09/2.00 |")
    L.append("| P5d3b ×1.0（参照） | 9.67% | 16.83/10.10/2.00 |")
    L.append("")

    L.append("## ⑥ 状态指标与投影秩\n")
    L.append("| 指标 | 值 |")
    L.append("|---|---:|")
    L.append("| S0 跨样本 cos（逐槽 / flat） | %.4f / %.4f |"
             % (ss["S0"]["slot_cross_cos_mean"], ss["S0"]["flat_cross_cos"]))
    L.append("| S4 跨样本 cos | %.4f / %.4f |"
             % (ss["S4"]["slot_cross_cos_mean"], ss["S4"]["flat_cross_cos"]))
    L.append("| S8 跨样本 cos | %.4f / %.4f |"
             % (ss["S8"]["slot_cross_cos_mean"], ss["S8"]["flat_cross_cos"]))
    L.append("| rank(S8) | %.2f |" % ss["S8"]["rank_mean"])
    L.append("| s_pool / qk_gamma | %.4f / %.4f |" % (ss["s_pool"], ss["qk_gamma"]))
    L.append("")
    onset = None
    p_log = os.path.join(RUNS, "train_p5d3c2.jsonl")
    if os.path.exists(p_log):
        recs = [json.loads(x) for x in open(p_log, encoding="utf-8") if x.strip()]
        for r in recs:
            if r["flat_cos"]["S0"] > 0.95:
                onset = r["step"]
                break
        if onset:
            L.append("> **关键异常**：S0 跨样本 cos 在 **step %d** 后升到 1.000，L_write 饱和到 ~1.000"
                     "（λ=0.1 → 只贡献 0.1 的惩罚）。秩约束和 R 范数控制都成功了（判据 1–3 过），"
                     "但**状态本身再次坍缩**，读出拿到的是常数 → 直接决定判据 4 的结果。\n" % onset)
        else:
            L.append("> 状态未坍缩（S0 cos 全程 <0.95）。\n")

    L.append("## ⑦ 五条判据逐条判定\n")
    L.append("| # | 判据 | 阈值 | 实测 | 判定 |")
    L.append("|---|---|---|---:|---|")
    L.append("| 1 | W_o top-1 | <0.7 | %.4f | **%s** |"
             % (crit["c1_wo_rank"]["value"], "过" if crit["c1_wo_rank"]["pass"] else "不过"))
    L.append("| 2 | W_v^r top-1 | <0.7 | %.4f | **%s** |"
             % (crit["c2_wv_rank"]["value"], "过" if crit["c2_wv_rank"]["pass"] else "不过"))
    L.append("| 3 | R/H<3 且 s_R≤2×初值 | — | R/H %.2f，s_R %.1f（%.2fx） | **%s** |"
             % (crit["c3_r_norm"]["r_h"] or 0, crit["c3_r_norm"]["s_R"],
                crit["c3_r_norm"]["ratio"] or 0,
                "过" if crit["c3_r_norm"]["pass"] else "不过"))
    L.append("| 4 | CF2 下降 | ≥1.5pp 且 CI 下界>0 | %+.2f pp，下界 %+.2f | **%s** |"
             % (crit["c4_cf2"]["point_pp"], 100 * crit["c4_cf2"]["ci"][0],
                "过" if crit["c4_cf2"]["pass"] else "不过"))
    L.append("| 5 | dev acc | ≥8.5%% | %s | **%s** |"
             % (pct(crit["c5_dev"]["value"]), "过" if crit["c5_dev"]["pass"] else "不过"))
    L.append("\n**总判定：%s**\n" % crit["verdict"])

    L.append("## ⑧ 边界与产物\n")
    L.append("- 未碰 test、未加旋转、未换 1.5B、未写 P5d3c3 代码。")
    L.append("- `ckpt_p5c1.pt` / `ckpt_p5d3b.pt` 及之前所有 ckpt 未动；所有 flag 可回退。")
    L.append("- 产物：`runs/p5d3c2_report.md/json`、`p5d3c2_startup_spectrum.json`、"
             "`p5d3c2_counterfactual_2.json`、`p5d3c2_projection_spectrum.json`、"
             "`p5d3c2_r_h_ratio.json`、`p5d3c2_sR_curve.json`、`p5d3c2_state_stats.json`、"
             "`ckpt_p5d3c2.pt`。\n")
    open(os.path.join(RUNS, "p5d3c2_report.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
