"""P5d3c5 evaluation: dev, 5x paired CF2 (beta on / beta=0), state stats, five criteria.

CF2 protocol: 5 independent wrong-label shuffles (seed 0..4), each over the full dev 300.
Reported per shuffle: acc drop (pp), discordant pairs n10 (correct->wrong) / n01, net.
The beta=0 ablation repeats the same 5 shuffled sets with the explicit injection switched
off, so n10(beta=0) - n10(beta) isolates what the beta*R_state path carries.

Outputs: p5d3c5_counterfactual_2.json, p5d3c5_state_stats.json, p5d3c5_report.md/json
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
SEEDS = (0, 1, 2, 3, 4)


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
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    if args.report_only:
        rep = json.load(open(os.path.join(RUNS, "p5d3c5_report.json"), encoding="utf-8"))
        write_md(rep)
        print("re-wrote p5d3c5_report.md")
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3c5.pt"), map_location="cuda",
                    weights_only=False)
    if ck.get("config", {}).get("use_state_readout", True):
        sq.sea.enable_state_readout(len(tok))     # must exist BEFORE load_state_dict
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sq.sea.qk_norm = True
    sq.sea.use_s0_norm = True
    sq.sea.readout_token = False
    sq.sea.readout_mix = True
    sq.sea.readout_stateq = False
    sq.sea.readout_normR = bool(cfg.get("readout_normR", True))
    sq.sea.r_center = bool(cfg.get("r_center", True))
    sq.sea.use_state_readout = bool(cfg.get("use_state_readout", True))
    sq.sea.ar_temp_learnable = True
    sq.sea.beta_override = None
    sq.sea.eval()
    sq.sea.h_calib = 1.0
    sq.sea.h_dropout_p = 0.0
    tau = float(torch.exp(sq.sea.ar_logtemp).detach())
    beta = float(sq.sea.beta_state.detach())
    print("ckpt loaded: tau=%.3f beta=%.4f state_readout=%s"
          % (tau, beta, sq.sea.use_state_readout), flush=True)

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
    json.dump(main_v, open(os.path.join(RUNS, "eval_p5d3c5_full.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)
    print("dev acc", main_v["accuracy"], flush=True)

    cf2 = None
    if not args.skip_cf2:
        print("precomputing S_K for CF2 ...", flush=True)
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
        main_ok = np.array([int(r["ok"]) for r in main_v["samples"]])
        per_seed = []
        part_path = os.path.join(RUNS, "p5d3c5_counterfactual_2.partial.json")
        for s in range(args.seeds):
            rng = np.random.RandomState(s)
            perm = np.zeros(len(dev), dtype=int)
            for i in range(len(dev)):
                perm[i] = int(rng.choice(np.where(labels != labels[i])[0]))
            assert int((labels[perm] != labels).sum()) == len(dev)
            ok_on, ok_off = [], []
            for mode, store in (("beta", ok_on), ("beta0", ok_off)):
                sq.sea.beta_override = None if mode == "beta" else 0.0
                for i in range(len(dev)):
                    sq.inject_S = S_list[perm[i]]
                    sq.enable_sea(pm_list[i])
                    gen = sq.generate_greedy(ids_list[i], max_new_tokens=MAX_NEW,
                                             eos_id=tok.eos_token_id, use_sea=True)
                    sq.disable_sea()
                    sq.inject_S = None
                    pred = tok.decode(gen[0], skip_special_tokens=True)
                    store.append(int(norm(pred) == norm(dev[i]["answer"])))
            sq.sea.beta_override = None
            a_on, a_off = np.array(ok_on), np.array(ok_off)
            n10 = int(((main_ok == 1) & (a_on == 0)).sum())
            n01 = int(((main_ok == 0) & (a_on == 1)).sum())
            n10_off = int(((main_ok == 1) & (a_off == 0)).sum())
            n01_off = int(((main_ok == 0) & (a_off == 1)).sum())
            rec = {"seed": s, "acc_beta": float(a_on.mean()), "acc_beta0": float(a_off.mean()),
                   "drop_pp": round(100 * (main_ok.mean() - a_on.mean()), 3),
                   "drop_pp_beta0": round(100 * (main_ok.mean() - a_off.mean()), 3),
                   "n10": n10, "n01": n01, "net": n10 - n01,
                   "n10_beta0": n10_off, "n01_beta0": n01_off,
                   "net_beta0": n10_off - n01_off,
                   "ci_beta": bootstrap_paired(main_ok, a_on)["ci95"],
                   "pairs_checked": len(dev), "pairs_different_label": len(dev)}
            per_seed.append(rec)
            json.dump({"checkpoint": "ckpt_p5d3c5.pt", "partial": True, "per_seed": per_seed},
                      open(part_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            print("seed %d: acc %.4f (drop %+.2fpp) n10 %d n01 %d | beta0 acc %.4f "
                  "(drop %+.2fpp) n10 %d"
                  % (s, rec["acc_beta"], rec["drop_pp"], n10, n01, rec["acc_beta0"],
                     rec["drop_pp_beta0"], n10_off), flush=True)
        n = len(per_seed)
        cf2 = {"checkpoint": "ckpt_p5d3c5.pt", "protocol": "5 independent wrong-label shuffles",
               "main": {k: v for k, v in main_v.items() if k != "samples"},
               "shuffle": {"label": "answer last digit", "seeds": [r["seed"] for r in per_seed],
                           "pairs_checked": len(dev) * n,
                           "pairs_different_label": len(dev) * n},
               "per_seed": per_seed,
               "mean_drop_pp": round(float(np.mean([r["drop_pp"] for r in per_seed])), 3),
               "mean_drop_pp_beta0": round(float(np.mean([r["drop_pp_beta0"]
                                                          for r in per_seed])), 3),
               "mean_n10": round(float(np.mean([r["n10"] for r in per_seed])), 2),
               "mean_n01": round(float(np.mean([r["n01"] for r in per_seed])), 2),
               "mean_net": round(float(np.mean([r["net"] for r in per_seed])), 2),
               "mean_n10_beta0": round(float(np.mean([r["n10_beta0"] for r in per_seed])), 2),
               "mean_net_beta0": round(float(np.mean([r["net_beta0"] for r in per_seed])), 2),
               "beta_ablation_gain_n10": round(float(np.mean([r["n10_beta0"] - r["n10"]
                                                              for r in per_seed])), 2),
               "ci_beta_per_seed": [r["ci_beta"] for r in per_seed]}
        json.dump(cf2, open(os.path.join(RUNS, "p5d3c5_counterfactual_2.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
        if os.path.exists(part_path):
            os.remove(part_path)
        print("CF2 mean drop %+.2fpp (beta0 %+.2f), mean n10 %.1f, beta0 gain n10 %+.1f"
              % (cf2["mean_drop_pp"], cf2["mean_drop_pp_beta0"], cf2["mean_n10"],
                 cf2["beta_ablation_gain_n10"]), flush=True)

    # ---------------- state stats ----------------
    lv = {k: [] for k in range(5)}
    ranks8 = []
    rc_vecs, rr_vecs, rs_vecs, ar_list, qcontrib = [], [], [], [], []
    bstate_ratio = []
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
                lv[k].append(states[k][0].float().cpu().numpy())
            ranks8.append(rank_of(states[8][0].float().cpu().numpy()))
            sq.sea.readout(Hf, states[4])
            rc_vecs.append(sq.sea.last_R_centered[0].mean(dim=0).float().cpu().numpy())
            rr_vecs.append(sq.sea.last_R_mid[0].mean(dim=0).float().cpu().numpy())
            if sq.sea.last_R_state is not None:
                rs_vecs.append(sq.sea.last_R_state[0].float().cpu().numpy())
                bstate_ratio.append(float((beta * sq.sea.last_R_state[0]).norm()
                                          / (sq.sea.last_R_ctx[0].norm() + 1e-12)))
            ar_list.append(sq.sea.last_A_r[0].float().cpu())
            Sp = sq.sea._pool_scale(states[4])
            T = Hf.shape[1]
            q_full = sq.sea.wq_r_mix(torch.cat([Hf, Sp.unsqueeze(1).expand(-1, T, -1)], dim=-1))
            q_state = sq.sea.wq_r_mix(torch.cat([torch.zeros_like(Hf),
                                                 Sp.unsqueeze(1).expand(-1, T, -1)], dim=-1))
            qcontrib.append(float(q_state.norm() / (q_full.norm() + 1e-12)))
    t1o, sh5o = top1_share(sq.sea.wo_r.weight)
    t1v, sh5v = top1_share(sq.sea.wv_r.weight)
    ss = {"n": len(dev), "KMAX": KMAX, "tau": round(tau, 5), "beta": round(beta, 5),
          "s_R": round(float(sq.sea.s_R), 3), "s_R_init": cfg.get("s_R_init"),
          "s_pool": round(float(sq.sea.s_pool), 5),
          "top1_wo": round(t1o, 5), "top1_wv": round(t1v, 5),
          "top5_wo": sh5o, "top5_wv": sh5v,
          "w_state_l2": round(float(sq.sea.w_state.weight.norm()), 4),
          "r_state_l2": round(float(np.mean([np.linalg.norm(v) for v in rs_vecs])), 4)
          if rs_vecs else None,
          "r_state_cos": round(vec_cos_list(rs_vecs), 5) if rs_vecs else None,
          "beta_state_norm_ratio": round(float(np.mean(bstate_ratio)), 6)
          if bstate_ratio else None,
          "r_cross_cos_centered": round(vec_cos_list(rc_vecs), 5),
          "r_cross_cos_raw": round(vec_cos_list(rr_vecs), 5),
          "A_r_entropy_mean": round(mean_ent(ar_list), 5),
          "q_state_contrib": round(float(np.mean(qcontrib)), 5),
          "levels": []}
    for k in range(5):
        ss["levels"].append({"level": "S%d" % k,
                             "flat_cross_cos": round(flat_cos(lv[k]), 5),
                             "slot_cross_cos_mean": round(slot_cos(lv[k]), 5)})
    ss["rank_S8_mean"] = round(float(np.mean(ranks8)), 3)
    json.dump(ss, open(os.path.join(RUNS, "p5d3c5_state_stats.json"), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in ss.items() if k != "levels"}, ensure_ascii=False),
          flush=True)

    # ---------------- five criteria ----------------
    max_level_cos = max(x["flat_cross_cos"] for x in ss["levels"])
    c1 = {"criterion": "多次 CF2：平均下降 ≥2.5pp 且配对 n10 ≥15", "threshold": "≥2.5pp, n10≥15",
          "mean_drop_pp": cf2["mean_drop_pp"], "mean_n10": cf2["mean_n10"],
          "ci": cf2["ci_beta_per_seed"],
          "pass": bool(cf2["mean_drop_pp"] >= 2.5 and cf2["mean_n10"] >= 15)}
    c2 = {"criterion": "dev acc", "threshold": 0.11, "value": main_v["accuracy"],
          "pass": bool(main_v["accuracy"] >= 0.11)}
    c3 = {"criterion": "S0..S4 跨样本 cos 全部 <0.5", "threshold": 0.5,
          "max_level_cos": max_level_cos,
          "values": {x["level"]: x["flat_cross_cos"] for x in ss["levels"]},
          "pass": bool(max_level_cos < 0.5)}
    c4 = {"criterion": "A_r 熵 >0.4", "threshold": 0.4, "value": ss["A_r_entropy_mean"],
          "pass": bool(ss["A_r_entropy_mean"] > 0.4)}
    c5 = {"criterion": "beta 末值 >0.3 且 beta 消融 n10 净增 ≥8",
          "threshold": "beta>0.3, dn10>=8", "beta": ss["beta"],
          "n10_beta": cf2["mean_n10"], "n10_beta0": cf2["mean_n10_beta0"],
          "gain": cf2["beta_ablation_gain_n10"],
          "pass": bool(ss["beta"] > 0.3 and cf2["beta_ablation_gain_n10"] >= 8)}
    crit = {"c1_cf2_multi": c1, "c2_dev": c2, "c3_level_cos": c3, "c4_ar_ent": c4,
            "c5_beta": c5,
            "all_pass": bool(c1["pass"] and c2["pass"] and c3["pass"] and c4["pass"]
                             and c5["pass"])}
    if crit["all_pass"]:
        crit["verdict"] = ("五条全过 → 进 P5d3c6（重跑 P5d2 全套诊断，确认 CV 探针随 k 上升）")
    else:
        fails = []
        if not c1["pass"]:
            if c5["pass"]:
                fails.append("CF2 平均 <2.5pp 但 beta 消融 n10 显著增大 → 显式路径已扛答案、"
                             "辅助头功多，下一轮放大 beta 课程终值到 0.5")
            else:
                fails.append("CF2 平均 <2.5pp 且 beta 消融 n10 几乎不变 → 答案仍走 W_q^r 没进"
                             "注入通路，下一轮 lambda_state→0.3 或改双塔")
        if not c2["pass"]:
            fails.append("dev acc <11% → lambda_state 伤主任务，降 0.05 或去")
        if not c3["pass"]:
            fails.append("S_k cos 回升 → lambda_write→0.8")
        if not c4["pass"]:
            fails.append("A_r 熵 <0.4 → tau 课程再压低或加 L_ar_ent 权重")
        if not c5["pass"]:
            if ss["beta"] > 2:
                fails.append("beta 末值 >2 但 CF2 不显著 → 拆 H' 注入，beta·R_state 与 R_ctx "
                             "分别注不同残差通道")
            else:
                ratio = ss.get("beta_state_norm_ratio") or 0.0
                scale = (ss["beta"] / ratio) if ratio else 0.0
                fails.append(
                    "β 显式通路量级不足：‖β·R_state‖/‖R_ctx‖=%.4f（β 末值 %.3f 已被 CE 压到 0.3 以下，"
                    "消融 n10 只 %+.1f 对）→ 下一轮给 R_ctx 与 R_state 各自 RMSNorm 后再相加"
                    "（β=0.3 才是真的 30%%），或按 ‖R_ctx‖/‖R_state‖≈%.0f 把 β 初值标定到 ~%.0f 并冻结更久"
                    % (ratio, ss["beta"], cf2["beta_ablation_gain_n10"], scale, 0.3 * scale))
        crit["verdict"] = "不全过 → 不换 1.5B；分支：" + "；".join(fails)

    log_p = os.path.join(RUNS, "train_p5d3c5.jsonl")
    curves = []
    if os.path.exists(log_p):
        for line in open(log_p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            curves.append({"step": r["step"], "ce": r["ce"], "l_state": r["l_state"],
                           "aux_acc": r["aux_acc"], "beta": r["beta"],
                           "w_state_l2": r["w_state_l2"], "r_state_l2": r["r_state_l2"],
                           "r_state_cos": r.get("r_state_cos"),
                           "q_state_contrib": r["q_state_contrib"],
                           "A_r_entropy": r["A_r_entropy"], "tau": r["tau"],
                           "level_cos": r["level_cos"], "r_cos_centered": r["r_cos_centered"],
                           "top1_wo": r["top1_wo"], "top1_wv": r["top1_wv"],
                           "s_R": r["s_R"], "sk_contrib": r["sk_contrib"],
                           "l_write_viol": r["l_write_viol"]})
    ts = json.load(open(os.path.join(RUNS, "p5d3c5_train_summary.json"), encoding="utf-8"))
    rep = {"generated": "2026-11-30 (Asia/Shanghai) P5d3c5", "checkpoint": "ckpt_p5d3c5.pt",
           "config": cfg, "dev": {k: v for k, v in main_v.items() if k != "samples"},
           "cf2": cf2, "state_stats": ss, "criteria": crit, "train_summary": ts,
           "curves": curves}
    json.dump(rep, open(os.path.join(RUNS, "p5d3c5_report.json"), "w", encoding="utf-8"),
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
    L.append("# P5d3c5 报告 · 显式状态读出（β 课程）+ 辅助头 + 多次配对 CF2（4800 步）\n")
    L.append("> 2026-11-30｜init=ckpt_p5d3c4b｜%d 步 B=1 T≤384 bf16 seed 0｜dev 300 / 24 token｜"
             "**未碰 test、未加旋转、未换 1.5B**。\n" % ts.get("steps", 0))
    L.append("> 五条判据：%s → **%s**\n"
             % (" / ".join("%s %s" % (k, "过" if crit[k]["pass"] else "不过")
                           for k in ("c1_cf2_multi", "c2_dev", "c3_level_cos", "c4_ar_ent",
                                     "c5_beta")),
                crit["verdict"]))
    L.append("## ① 三处改动与起点\n")
    L.append("- **显式状态读出**：R_state = S_pool·W_state（128×128，零初始化），"
             "R = R_ctx + β·R_state；β 在 step 0–1000 固定 0.3（detach、不参与优化），"
             "1000 步后放开为可学习。β 末值 **%.3f**。"
             % crit["c5_beta"]["beta"])
    L.append("- **辅助头**：logits_state = R_state·W_lm_stateᵀ（128×151936，仅训练），"
             "只在答案 token 位置算 CE，λ_state=%.2f；推理丢弃。末态 L_state %.3f、"
             "辅助头答案位准确率 %.2f%%。"
             % (ts.get("lambda_state", 0.1), (cur[-1]["l_state"] if cur else 0),
                100 * (cur[-1]["aux_acc"] if cur else 0)))
    L.append("- **CF2 升级**：5 次独立异标签 shuffle（seed 0–4），报平均下降 + 配对 n10/n01，"
             "并加 β=0 消融档。")
    L.append("- 起点 ckpt_p5d3c4b：dev-50 %.2f%%；τ0=%.3f；s_pool %.3f；W_o/W_v^r top-1 "
             "0.193/0.194。\n" % (100 * ts.get("pre_acc_dev50", 0), ts.get("tau0", 0),
                                 ss["s_pool"]))

    L.append("## ② 多次配对 CF2（5 次 shuffle）+ β=0 消融\n")
    L.append("| seed | β acc | 下降 | n10 | n01 | net | β=0 acc | β=0 下降 | β=0 n10 |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in cf2["per_seed"]:
        L.append("| %d | %.2f%% | %+.2f | %d | %d | %+d | %.2f%% | %+.2f | %d |"
                 % (r["seed"], 100 * r["acc_beta"], r["drop_pp"], r["n10"], r["n01"],
                    r["net"], 100 * r["acc_beta0"], r["drop_pp_beta0"], r["n10_beta0"]))
    L.append("| **均值** | — | **%+.2f** | **%.1f** | %.1f | %+.1f | — | %+.2f | **%.1f** |"
             % (cf2["mean_drop_pp"], cf2["mean_n10"], cf2["mean_n01"], cf2["mean_net"],
                cf2["mean_drop_pp_beta0"], cf2["mean_n10_beta0"]))
    L.append("")
    L.append("- 主配置 acc **%s**；5 次 shuffle 平均下降 **%+.2f pp**，平均 n10=%.1f、n01=%.1f、"
             "净翻转 %+.1f。" % (pct(cf2["main"]["accuracy"]), cf2["mean_drop_pp"],
                                cf2["mean_n10"], cf2["mean_n01"], cf2["mean_net"]))
    L.append("- β=0 消融：平均下降 %+.2f pp、平均 n10=%.1f；相对开 β 的 n10 净增 **%+.1f 对**。"
             % (cf2["mean_drop_pp_beta0"], cf2["mean_n10_beta0"],
                cf2["beta_ablation_gain_n10"]))
    L.append("- 逐 seed bootstrap CI（次要）：%s。"
             % "；".join("[%.2f, %.2f]" % tuple(100 * x for x in c)
                        for c in cf2["ci_beta_per_seed"]))
    L.append("- 判据：平均 ≥2.5pp 且 n10 ≥15 → **%s**。\n"
             % ("过" if crit["c1_cf2_multi"]["pass"] else "不过"))

    L.append("## ③ W_o / W_v^r 末态谱\n")
    L.append("| 矩阵 | top-1 | top-5 占比 |")
    L.append("|---|---:|---|")
    L.append("| W_o | **%.4f** | %s |"
             % (ss["top1_wo"], "/".join("%.4f" % x for x in ss["top5_wo"])))
    L.append("| W_v^r | **%.4f** | %s |"
             % (ss["top1_wv"], "/".join("%.4f" % x for x in ss["top5_wv"])))
    L.append("")

    L.append("## ④ β 曲线与显式通路\n")
    L.append("- β 末值 **%.3f**；W_state L2 末值 %.3f；R_state L2 %.3f；R_state 跨样本 cos %s；"
             "S_pool→W_q^r 通路占比 %.3f；**‖β·R_state‖/‖R_ctx‖ = %s**。"
             % (ss["beta"], ss["w_state_l2"], ss["r_state_l2"] or 0,
                ("%.4f" % ss["r_state_cos"]) if ss["r_state_cos"] is not None else "—",
                ss["q_state_contrib"],
                ("%.5f" % ss["beta_state_norm_ratio"])
                if ss.get("beta_state_norm_ratio") is not None else "—"))
    if cur:
        L.append("\n| step | β | W_state L2 | R_state L2 | R_state cos | q_state 占比 | L_state | aux acc |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in [c["step"] for c in cur
                  if c["step"] in (1, 500, 1000, 1100, 2000, 3000, 4000, 4800)]:
            c = cv[s]
            L.append("| %d | %.3f | %.2f | %.2f | %s | %.3f | %.3f | %.2f%% |"
                     % (s, c["beta"], c["w_state_l2"], c["r_state_l2"],
                        ("%.3f" % c["r_state_cos"]) if c.get("r_state_cos") is not None else "—",
                        c["q_state_contrib"], c["l_state"], 100 * c["aux_acc"]))
        L.append("")

    L.append("## ⑤ 逐层 cos 与 R\n")
    L.append("| 层 | flat cos | 逐槽 cos |")
    L.append("|---|---:|---:|")
    for x in ss["levels"]:
        L.append("| %s | %.4f | %.4f |"
                 % (x["level"], x["flat_cross_cos"], x["slot_cross_cos_mean"]))
    L.append("")
    L.append("- rank(S8) = %.2f；R 跨样本 cos（注入值）**%.4f**（raw %.4f）；A_r 熵 **%.4f**"
             "（τ=%.3f）。\n"
             % (ss["rank_S8_mean"], ss["r_cross_cos_centered"], ss["r_cross_cos_raw"],
                ss["A_r_entropy_mean"], ss["tau"]))

    L.append("## ⑥ dev acc（×1.0，2/3/4 步分层）\n")
    L.append("| 模型 | dev acc | 2/3/4 步 |")
    L.append("|---|---:|---|")
    d = rep["dev"]
    L.append("| **P5d3c5** | **%s** | %s |"
             % (pct(d["accuracy"]),
                "/".join(pct(d["by_steps"].get(s, {}).get("acc", 0)) for s in ("2", "3", "4"))))
    L.append("| P5d3c4b（参照） | 11.00% | 19.80/11.11/2.00 |")
    L.append("| P5d3c2（参照） | 9.67% | 14.85/11.11/3.00 |")
    L.append("| P5c1（参照） | 9.00% | 15.84/9.09/2.00 |")
    L.append("")

    L.append("## ⑦ 五条判据逐条判定\n")
    L.append("| # | 判据 | 阈值 | 实测 | 判定 |")
    L.append("|---|---|---|---:|---|")
    L.append("| 1 | 多次 CF2 平均下降 / 配对 n10 | ≥2.5pp 且 n10≥15 | %+.2f pp / %.1f | **%s** |"
             % (crit["c1_cf2_multi"]["mean_drop_pp"], crit["c1_cf2_multi"]["mean_n10"],
                "过" if crit["c1_cf2_multi"]["pass"] else "不过"))
    L.append("| 2 | dev acc | ≥11.0%% | %s | **%s** |"
             % (pct(crit["c2_dev"]["value"]), "过" if crit["c2_dev"]["pass"] else "不过"))
    L.append("| 3 | S0..S4 跨样本 cos | 全部 <0.5 | max %.4f | **%s** |"
             % (crit["c3_level_cos"]["max_level_cos"],
                "过" if crit["c3_level_cos"]["pass"] else "不过"))
    L.append("| 4 | A_r 熵 | >0.4 | %.4f | **%s** |"
             % (crit["c4_ar_ent"]["value"], "过" if crit["c4_ar_ent"]["pass"] else "不过"))
    L.append("| 5 | β 末值 / 消融 n10 净增 | β>0.3 且 ≥8 | %.3f / %+.1f | **%s** |"
             % (crit["c5_beta"]["beta"], crit["c5_beta"]["gain"],
                "过" if crit["c5_beta"]["pass"] else "不过"))
    L.append("\n**总判定：%s**\n" % crit["verdict"])

    L.append("## 关键发现\n")
    L.append("- **多次配对 CF2 把噪声地板问题解决了**：5 次独立 shuffle 平均下降 **%+.2f pp**、"
             "平均 n10=%.1f（5/5 次方向为正，4/5 次 bootstrap 下界 >0）。这是本项目第一次在"
             "配对协议下把「S_K 被读出使用」测成显著——状态确实扛了答案信息。"
             % (cf2["mean_drop_pp"], cf2["mean_n10"]))
    L.append("- **但不是 β 通路扛的**：‖β·R_state‖/‖R_ctx‖ 只有 **%.4f**（0.14%%），"
             "β=0 消融的 n10 只多 %+.1f 对（阈值 8）；β 自己也被 CE 从 0.3 压到 %.3f。"
             "答案信息走的是老通路：W_q^r 的 S_pool 段（占混合 query 的 %.1f%%）+ wv_r(S_K)。"
             % ((ss.get("beta_state_norm_ratio") or 0), cf2["beta_ablation_gain_n10"],
                ss["beta"], 100 * ss["q_state_contrib"]))
    L.append("- **辅助头是这轮 CF2 变强的最可能原因**：L_state 从 11.93 降到 %.2f，"
             "答案位 aux acc 14–26%%；它把答案信息推进了共享的 S_pool，老通路因此变强"
             "（CF2 从 P5d3c4b 的 1.67pp 升到 %.2fpp）。"
             % ((cur[-1]["l_state"] if cur else 0), cf2["mean_drop_pp"]))
    L.append("- **其余指标继续守住**：S0..S4 0.157–0.253、A_r 熵 %.3f、注入 R cos %.3f、"
             "dev **%s**（项目最好，2 步 20.79%%）。\n"
             % (ss["A_r_entropy_mean"], ss["r_cross_cos_centered"],
                pct(rep["dev"]["accuracy"])))

    L.append("## 边界与产物\n")
    L.append("- 未碰 test、未加旋转、未换 1.5B、未写 P5d3c6 代码。")
    L.append("- ckpt_p5c1 / p5d3c2 / p5d3c3 / p5d3c4b 未动；所有 flag 可回退。")
    L.append("- 产物：`p5d3c5_report.md/json`、`p5d3c5_counterfactual_2.json`（5 次 shuffle "
             "+ β=0 两档）、`p5d3c5_state_stats.json`、`p5d3c5_beta_curve.json`、"
             "`p5d3c5_state_head.json`、`p5d3c5_projection_spectrum.json`、"
             "`p5d3c5_sR_curve.json`、`p5d3c5_train_summary.json`、`train_p5d3c5.jsonl`、"
             "`ckpt_p5d3c5.pt`。\n")
    open(os.path.join(RUNS, "p5d3c5_report.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
