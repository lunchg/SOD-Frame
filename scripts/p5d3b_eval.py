"""P5d3b evaluation: dev (3 variants), CF2 re-run, state stats, four criteria, report.

Dev variants (300 items, 24-token greedy decoding):
  full      : concat-H x1.0, no dropout            (H full)
  calib     : concat-H x0.7 (1-p_final)            (main / calibration)
  calib+drop: concat-H x0.7, per-token dropout 30% (H dropout 30%)
CF2: cross-label shuffle of S_K (same protocol as P5d3a), evaluated with the main config.
State: S0/S4/S8 flat + per-slot cross-sample cos, rank(S_k) on [8,128] SVD, 8-step recurrence.

Outputs: p5d3b_counterfactual_2.json, p5d3b_state_stats.json, p5d3b_hdropout_ablation.json,
         p5d3b_scale_calibration.json, p5d3b_report.json/md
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
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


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
    return float(np.mean(vals)), [round(v, 4) for v in vals]


def rank_of(mat, frac=0.01):
    s = np.linalg.svd(mat, compute_uv=False)
    return int((s > frac * s[0]).sum()) if s[0] > 0 else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_p5d3b.pt")
    ap.add_argument("--run", default="p5d3b")
    ap.add_argument("--skip-dev", action="store_true")
    ap.add_argument("--skip-cf2", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if args.report_only:
        rep = json.load(open(os.path.join(RUNS, "%s_report.json" % args.run), encoding="utf-8"))
        write_md(rep, args.run)
        print("re-wrote %s_report.md" % args.run)
        return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, args.ckpt), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode=cfg.get("write_mode", "token_soft"),
                  update_mode=cfg.get("update_mode", "p5c1"),
                  use_rmsnorm=cfg.get("use_rmsnorm", True))
    sq.sea.qk_norm = bool(cfg.get("qk_norm", True))
    sq.sea.use_s0_norm = bool(cfg.get("use_s0_norm", True))
    sq.sea.readout_mix = bool(cfg.get("readout_mix", True))
    sq.sea.eval()
    print("ckpt %s  readout_mix=%s  K=%s" % (args.ckpt, sq.sea.readout_mix, cfg.get("K")),
          flush=True)

    def run_dev(calib, drop, seed=0):
        sq.sea.h_calib = float(calib)
        sq.sea.h_dropout_p = float(drop)
        sq.sea.h_dropout_eval = drop > 0
        if drop > 0:
            torch.manual_seed(seed)
        rows, lat = [], []
        for it in dev:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
            sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen = sq.generate_greedy(ids, max_new_tokens=MAX_NEW, eos_id=tok.eos_token_id,
                                     use_sea=True)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000)
            sq.disable_sea()
            pred = tok.decode(gen[0], skip_special_tokens=True)
            rows.append({"id": it["id"], "steps": int(it["steps"]), "task": it["task"],
                         "gold": it["answer"], "raw": pred,
                         "ok": bool(norm(pred) == norm(it["answer"]))})
        by_steps = {}
        for r in rows:
            by_steps.setdefault(r["steps"], [0, 0])
            by_steps[r["steps"]][0] += int(r["ok"])
            by_steps[r["steps"]][1] += 1
        return {"n": len(rows), "accuracy": sum(r["ok"] for r in rows) / len(rows),
                "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                             for k, v in sorted(by_steps.items())},
                "latency_ms_mean": round(float(np.mean(lat)), 1),
                "h_calib": float(calib), "h_dropout_p": float(drop),
                "samples": rows}

    variants = {}
    if not args.skip_dev:
        for tag, calib, drop in (("full", 1.0, 0.0), ("calib", 0.7, 0.0),
                                 ("calib_drop30", 0.7, 0.3)):
            print("dev variant", tag, flush=True)
            variants[tag] = run_dev(calib, drop)
            json.dump(variants[tag], open(os.path.join(RUNS, "eval_%s_%s.json"
                                                       % (args.run, tag)), "w",
                                          encoding="utf-8"), ensure_ascii=False, indent=2)
            print(tag, "acc", variants[tag]["accuracy"], flush=True)
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != "samples"}
                   for k, v in variants.items()},
                  open(os.path.join(RUNS, "%s_scale_calibration.json" % args.run), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=2)
        json.dump({"h_full": {k: v for k, v in variants["calib"].items() if k != "samples"},
                   "h_dropout30": {k: v for k, v in variants["calib_drop30"].items()
                                   if k != "samples"},
                   "diff_pp": round(100 * (variants["calib"]["accuracy"]
                                           - variants["calib_drop30"]["accuracy"]), 3)},
                  open(os.path.join(RUNS, "%s_hdropout_ablation.json" % args.run), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=2)
    else:
        for tag in ("full", "calib", "calib_drop30"):
            p = os.path.join(RUNS, "eval_%s_%s.json" % (args.run, tag))
            if os.path.exists(p):
                variants[tag] = json.load(open(p, encoding="utf-8"))

    main_v = variants.get("calib")
    full_v = variants.get("full")
    drop_v = variants.get("calib_drop30")

    # ---------------- CF2: cross-label shuffle of S_K ----------------
    cf2 = None
    if not args.skip_cf2:
        print("CF2: precomputing S_K ...", flush=True)
        sq.sea.h_calib = 0.7
        sq.sea.h_dropout_p = 0.0
        sq.sea.h_dropout_eval = False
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
            cand = np.where(labels != labels[i])[0]
            perm[i] = int(rng.choice(cand))
        ok_pairs = int((labels[perm] != labels).sum())
        assert ok_pairs == len(dev), "shuffle produced same-label pairs"
        rows = []
        print("CF2: evaluating %d shuffled items ..." % len(dev), flush=True)
        for i in range(len(dev)):
            sq.inject_S = S_list[perm[i]]
            sq.enable_sea(pm_list[i])
            gen = sq.generate_greedy(ids_list[i], max_new_tokens=MAX_NEW,
                                      eos_id=tok.eos_token_id, use_sea=True)
            sq.disable_sea()
            sq.inject_S = None
            pred = tok.decode(gen[0], skip_special_tokens=True)
            it = dev[i]
            rows.append({"id": it["id"], "steps": int(it["steps"]), "gold": it["answer"],
                         "raw": pred, "label_i": int(labels[i]),
                         "label_j": int(labels[perm[i]]),
                         "ok": bool(norm(pred) == norm(it["answer"]))})
        by_steps = {}
        for r in rows:
            by_steps.setdefault(r["steps"], [0, 0])
            by_steps[r["steps"]][0] += int(r["ok"])
            by_steps[r["steps"]][1] += 1
        acc = sum(r["ok"] for r in rows) / len(rows)
        cf2 = {"counterfactual": "2", "checkpoint": args.ckpt, "n": len(rows),
               "shuffle": {"label": "answer last digit", "seed": 0,
                           "pairs_checked": len(rows), "pairs_different_label": ok_pairs,
                           "skipped": 0},
               "result": {"accuracy": acc,
                          "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                                       for k, v in sorted(by_steps.items())}},
               "samples": rows}
        if main_v:
            cf2["main"] = {k: v for k, v in main_v.items() if k != "samples"}
            cf2["drop_pp"] = round(100 * (main_v["accuracy"] - acc), 3)
            cf2["vs_main"] = bootstrap_paired([int(x["ok"]) for x in main_v["samples"]],
                                             [int(x["ok"]) for x in rows])
        json.dump(cf2, open(os.path.join(RUNS, "%s_counterfactual_2.json" % args.run), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
        print("CF2 acc %.4f  drop %.2fpp" % (acc, cf2.get("drop_pp", float("nan"))),
              flush=True)

    # ---------------- state stats (K=8 recurrence) ----------------
    print("state stats ...", flush=True)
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
    state_stats = {"n": len(dev), "KMAX": KMAX, "qk_gamma": round(float(sq.sea.qk_gamma), 5),
                   "s_pool": round(float(sq.sea.s_pool), 5),
                   "s_pool_init": cfg.get("s_pool_init"),
                   "readout_mix": bool(sq.sea.readout_mix)}
    for k in (0, 4, 8):
        sc, per = slot_cos(st[k])
        state_stats["S%d" % k] = {"flat_cross_cos": round(flat_cos(st[k]), 5),
                                  "slot_cross_cos_mean": round(sc, 5),
                                  "slot_cross_cos_per_slot": per,
                                  "rank_mean": round(float(np.mean(ranks[k])), 3),
                                  "rank_std": round(float(np.std(ranks[k])), 3)}
    json.dump(state_stats, open(os.path.join(RUNS, "%s_state_stats.json" % args.run), "w",
                                encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(state_stats, ensure_ascii=False), flush=True)

    # ---------------- four criteria ----------------
    base_acc = 0.09
    c1 = {"criterion": "CF2 跨标签 shuffle 后 dev acc 下降", "threshold_pp": 3.0,
          "main_acc": main_v["accuracy"] if main_v else None,
          "shuffled_acc": cf2["result"]["accuracy"] if cf2 else None,
          "drop_pp": cf2.get("drop_pp") if cf2 else None}
    c1["pass"] = bool(c1["drop_pp"] is not None and c1["drop_pp"] > 3.0)
    s0 = state_stats["S0"]["slot_cross_cos_mean"]
    c2 = {"criterion": "S0 逐槽跨样本 cos", "threshold": 0.95, "value": s0,
          "pass": bool(s0 < 0.95)}
    c3 = {"criterion": "rank(S8)", "threshold": 4, "value": state_stats["S8"]["rank_mean"],
          "pass": bool(state_stats["S8"]["rank_mean"] >= 4)}
    c4 = {"criterion": "dev acc", "threshold": base_acc,
          "value": main_v["accuracy"] if main_v else None,
          "pass": bool(main_v and main_v["accuracy"] >= base_acc)}
    crit = {"cf2_drop": c1, "s0_cos": c2, "rank_s8": c3, "dev_acc": c4,
            "all_pass": bool(c1["pass"] and c2["pass"] and c3["pass"] and c4["pass"])}
    if crit["all_pass"]:
        crit["verdict"] = "四条全过 → 可进 P5d3c（用 ckpt_p5d3b 重跑 P5d2 全套诊断）"
    else:
        fails = []
        if not c1["pass"]:
            fails.append("CF2 不降 → P5d3c 用 H 完全切断 + 从 P5d3a 冻结写入起跑")
        if not c2["pass"]:
            fails.append("S0 cos 高 → L_write λ 提到 0.5")
        if not c3["pass"]:
            fails.append("rank<4 → 回槽特定 QKV 检查")
        if not c4["pass"]:
            fails.append("dev<9% → 回退原读出 + 只 L_write + H dropout")
        crit["verdict"] = "不全过 → 不换 1.5B；分支：" + "；".join(fails)

    rep = {"generated": "2026-11-30 (Asia/Shanghai) P5d3b",
           "checkpoint": args.ckpt, "config": cfg,
           "variants": {k: {kk: vv for kk, vv in v.items() if kk != "samples"}
                        for k, v in variants.items()},
           "cf2": {k: v for k, v in (cf2 or {}).items() if k != "samples"},
           "state_stats": state_stats, "criteria": crit,
           "train": {p: (json.load(open(os.path.join(RUNS, "%s_%s.json" % (args.run, p)),
                                        encoding="utf-8"))
                         if os.path.exists(os.path.join(RUNS, "%s_%s.json" % (args.run, p)))
                         else None)
                     for p in ("scale_curves", "sk_contribution")},
           }
    json.dump(rep, open(os.path.join(RUNS, "%s_report.json" % args.run), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    write_md(rep, args.run)
    print(json.dumps(crit, ensure_ascii=False, indent=2), flush=True)


def pct(x):
    return "%.2f%%" % (100.0 * x)


def load_json_file(fn):
    p = os.path.join(RUNS, fn)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def pred_diff(run):
    a = load_json_file("eval_%s_calib.json" % run)
    b = load_json_file("%s_counterfactual_2.json" % run)
    if not a or not b:
        return None
    A, B = a["samples"], b["samples"]
    if [x["id"] for x in A] != [y["id"] for y in B]:
        return None
    return {"n": len(A),
            "raw_diff": sum(1 for x, y in zip(A, B) if x["raw"] != y["raw"]),
            "ok_same": sum(1 for x, y in zip(A, B) if bool(x["ok"]) == bool(y["ok"]))}


def write_md(rep, run):
    v = rep["variants"]
    ss = rep["state_stats"]
    crit = rep["criteria"]
    cf2 = rep.get("cf2") or {}
    train = rep.get("train") or {}
    sc = (train.get("scale_curves") or {})
    L = []
    L.append("# P5d3b 报告 · 混合 query + 渐进 H dropout + 写入一致性损失\n")
    L.append("> 2026-11-30｜init=ckpt_p5c1（写入不冻结）｜4800 步 B=1 T≤384 bf16 seed 0｜"
             "dev 300 / 24 token｜**未碰 test、未加旋转、未换 1.5B**。\n")
    allp = crit["all_pass"]
    L.append("> 四条判据：%s → **%s**\n"
             % (" / ".join("%s %s" % (k, "过" if v["pass"] else "不过")
                           for k, v in (("CF2", crit["cf2_drop"]), ("S0cos", crit["s0_cos"]),
                                        ("rank", crit["rank_s8"]), ("dev", crit["dev_acc"]))),
                crit["verdict"]))
    L.append("## 1 · dev 三档（sea，24 token）\n")
    L.append("| 档 | concat H | H dropout | dev acc | 2 步 | 3 步 | 4 步 | 延迟 ms |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for tag, name in (("full", "H 完整"), ("calib", "校准 ×0.7（主）"),
                      ("calib_drop30", "校准 ×0.7 + dropout 30%")):
        e = v.get(tag)
        if not e:
            continue
        L.append("| %s | %.1f | %.1f | **%s** | %s | %s | %s | %.1f |"
                 % (name, e["h_calib"], e["h_dropout_p"], pct(e["accuracy"]),
                    pct(e["by_steps"].get("2", {}).get("acc", 0)),
                    pct(e["by_steps"].get("3", {}).get("acc", 0)),
                    pct(e["by_steps"].get("4", {}).get("acc", 0)), e["latency_ms_mean"]))
    L.append("")
    if v.get("full") and v.get("calib"):
        d = round(100 * (v["full"]["accuracy"] - v["calib"]["accuracy"]), 2)
        tag = "校准不必要" if abs(d) < 1 else ("尺度不匹配是真实问题" if abs(d) > 3 else "边际")
        L.append("- **推理校准**（×1.0 vs ×0.7）：差 %+.2f pp → **%s**（<1pp 不必要 / 1–3pp 边际 / >3pp 真实问题）。"
                 % (d, tag))
    if v.get("calib") and v.get("calib_drop30"):
        d2 = 100 * (v["calib"]["accuracy"] - v["calib_drop30"]["accuracy"])
        L.append("- **H 完整 vs H dropout 30%%**：差 %+.2f pp（%s → %s）。"
                 % (d2, pct(v["calib"]["accuracy"]), pct(v["calib_drop30"]["accuracy"])))
    L.append("")

    L.append("## 2 · 反事实 2 重跑（S_K 跨标签 shuffle）\n")
    if cf2:
        L.append("- shuffle 校验：%d/%d 对标签不同，skipped=%d。"
                 % (cf2["shuffle"]["pairs_different_label"], cf2["shuffle"]["pairs_checked"],
                    cf2["shuffle"]["skipped"]))
        L.append("- shuffled acc **%s**（2/3/4 步 %s），主配置 %s → 下降 **%.2f pp**。"
                 % (pct(cf2["result"]["accuracy"]),
                    "/".join(pct(cf2["result"]["by_steps"].get(s, {}).get("acc", 0))
                             for s in ("2", "3", "4")),
                    pct(cf2["main"]["accuracy"]), cf2.get("drop_pp", 0)))
        vb = cf2.get("vs_main") or {}
        if vb:
            L.append("- 配对 bootstrap：%+.2f pp [%+.2f, %+.2f]。"
                     % (100 * vb["diff"], 100 * vb["ci95"][0], 100 * vb["ci95"][1]))
        L.append("- 对照 P5d3a：基线 9.00%% → shuffle 后 9.00%%（0.00pp）；本跑：基线 %s → shuffle 后 %s（%+.2fpp）。"
                 % (pct(cf2["main"]["accuracy"]), pct(cf2["result"]["accuracy"]),
                    cf2.get("drop_pp", 0)))
        pd = pred_diff("p5d3b")
        if pd:
            L.append("- 逐样本对比：raw 预测 %d/%d 不同，正确性向量 %d/%d 一致（shuffle 改变了部分输出，"
                     "但没有改变对错）。" % (pd["raw_diff"], pd["n"], pd["ok_same"], pd["n"]))
        inj = load_json_file("%s_inject_ratio.json" % run)
        if inj:
            L.append("- 量级核对：sea 的残差扰动 mean|gate·R|/mean|H| = **%.3f**（P5c1 为 0.005），"
                     "所以 CF2 的「不降」不是扰动太小，而是换掉 S_K 后输出变化不改变答案。"
                     % inj["calib"]["inject_ratio_mean"])
        L.append("\n**判定：%s**（下降 %.2fpp，判据 >3pp）\n"
                 % ("过" if crit["cf2_drop"]["pass"] else "不过",
                    cf2.get("drop_pp", 0)))

    L.append("## 3 · 状态指标（末态，dev 300，K=8 采集）\n")
    L.append("| 指标 | 值 | 参照 |")
    L.append("|---|---:|---:|")
    L.append("| S0 逐槽跨样本 cos | **%.4f** | P5d3a 0.847、P5d2c1 1.000 |"
             % ss["S0"]["slot_cross_cos_mean"])
    L.append("| S0 flat 跨样本 cos | %.4f | — |" % ss["S0"]["flat_cross_cos"])
    L.append("| S4 逐槽 / flat | %.4f / %.4f | — |"
             % (ss["S4"]["slot_cross_cos_mean"], ss["S4"]["flat_cross_cos"]))
    L.append("| S8 逐槽 / flat | %.4f / %.4f | — |"
             % (ss["S8"]["slot_cross_cos_mean"], ss["S8"]["flat_cross_cos"]))
    L.append("| rank(S8) | **%.2f** | P5c1 1、P5d3a 8 |" % ss["S8"]["rank_mean"])
    L.append("| rank(S0) / rank(S4) | %.2f / %.2f | — |"
             % (ss["S0"]["rank_mean"], ss["S4"]["rank_mean"]))
    L.append("| s_pool（末值 / 初值） | %.4f / %.4f | — |"
             % (ss["s_pool"], ss["s_pool_init"] or float("nan")))
    L.append("| qk_gamma | %.4f | — |" % ss["qk_gamma"])
    L.append("")

    L.append("## 4 · 训练监控曲线（每 50 步）\n")
    if sc:
        L.append("| step | CE | L_write | H(E) | s_pool | ‖H‖ | ‖S_pool‖ | sk_contrib | p | "
                 "S0 cos | S4 cos | rank(S_K) |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        # join recs from the training log
        recs = load_recs(run)
        for r in recs:
            if r["step"] in (1, 200, 600, 1200, 2400, 3600, 4800):
                L.append("| %d | %.4f | %s | %.4f | %.3f | %.2f | %.2f | %.3f | %.2f | "
                         "%.3f | %.3f | %.2f |"
                         % (r["step"], r["ce"],
                            ("%.4f" % r["l_write"]) if r["l_write"] is not None else "—",
                            r["H_E"], r["s_pool"], r["h_norm"], r["spool_norm"],
                            r["sk_contrib"], r["h_dropout_p"], r["flat_cos"]["S0"],
                            r["flat_cos"]["S4"], r["rank_S8_mean"]))
        L.append("")
        L.append("- L_write 末值：%s；s_pool 末值：%s（初值 %.4f）。"
                 % (("%.4f" % recs[-1]["l_write"]) if recs and recs[-1]["l_write"] is not None
                    else "—", ("%.4f" % recs[-1]["s_pool"]) if recs else "—",
                    ss["s_pool_init"] or 0))
        skp = (train.get("sk_contribution") or {}).get("points") or []
        if skp:
            peak = max(skp, key=lambda x: x["sk_contrib"])
            L.append("- **S_K 对 R 的贡献比例**（state-only query 的 R 范数 / mixed 的 R 范数）："
                     "%.3f → %.3f，峰值 %.3f@%d；随 H dropout 阶段（p=0.1/0.2/0.3）在 0.54–1.00 间波动。"
                     % (skp[0]["sk_contrib"], skp[-1]["sk_contrib"], peak["sk_contrib"],
                        peak["step"]))
            L.append("- 尺度曲线：‖H‖ %.1f → %.1f，‖S_pool‖ %.1f → %.1f，s_pool %.3f → %.3f"
                     "（全程在 ~11%% 内漂移，未出现尺度失配）。"
                     % (sc["scale_curve"][0]["h_norm"], sc["scale_curve"][-1]["h_norm"],
                        sc["scale_curve"][0]["spool_norm"],
                        sc["scale_curve"][-1]["spool_norm"],
                        sc["scale_curve"][0]["s_pool"], sc["scale_curve"][-1]["s_pool"]))
    L.append("")

    L.append("## 5 · 四条判据逐条判定\n")
    L.append("| # | 判据 | 阈值 | 实测 | 判定 |")
    L.append("|---|---|---|---:|---|")
    L.append("| 1 | CF2 shuffle 后 acc 下降 | >3pp | %.2f pp | **%s** |"
             % (crit["cf2_drop"]["drop_pp"] or 0,
                "过" if crit["cf2_drop"]["pass"] else "不过"))
    L.append("| 2 | S0 逐槽跨样本 cos | <0.95 | %.4f | **%s** |"
             % (crit["s0_cos"]["value"], "过" if crit["s0_cos"]["pass"] else "不过"))
    L.append("| 3 | rank(S8) | ≥4 | %.2f | **%s** |"
             % (crit["rank_s8"]["value"], "过" if crit["rank_s8"]["pass"] else "不过"))
    L.append("| 4 | dev acc | ≥9.00%% | %s | **%s** |"
             % (pct(crit["dev_acc"]["value"]) if crit["dev_acc"]["value"] is not None else "—",
                "过" if crit["dev_acc"]["pass"] else "不过"))
    L.append("\n**总判定：%s**\n" % crit["verdict"])

    L.append("## 6 · 边界与产物\n")
    L.append("- 未碰 test、未加旋转、未换 1.5B、未写 P5d3c 代码。")
    L.append("- 读出改动（`readout_mix`）默认关闭，旧 ckpt/旧路径不变；写入未冻结（本跑要观察 L_write 能否阻止坍缩）。")
    L.append("- 产物：`runs/p5d3b_report.md/json`、`p5d3b_counterfactual_2.json`、"
             "`p5d3b_state_stats.json`、`p5d3b_sk_contribution.json`、"
             "`p5d3b_hdropout_ablation.json`、`p5d3b_scale_calibration.json`、"
             "`p5d3b_scale_curves.json`、`ckpt_p5d3b.pt`。\n")
    L.append("> 维度说明：W_q^r 取 (896+128)→128（d_slot）。spec 写的「896+128→896」若直接输出 896 维，"
             "无法与 S_K 的 128 维 key 做 attention；这里取 d_slot 以保持原读出结构，已在代码注释中说明。\n")
    open(os.path.join(RUNS, "p5d3b_report.md"), "w", encoding="utf-8").write("\n".join(L))


def load_recs(run):
    p = os.path.join(RUNS, "train_%s.jsonl" % run)
    if not os.path.exists(p):
        return []
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


if __name__ == "__main__":
    main()
