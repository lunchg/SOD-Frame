"""P5d3c7a · which readout channel limits the V path? (no training, dev 300, clean ckpt)

D1  W_v^r rank relaxation (numerical-safety version): s_i <- max(s_i, eps*s_1) then
    s_i <- s_i * (s_1/s_i)^0.5, rebuilt and re-evaluated. Reports effective rank,
    condition number and the top-k token distribution (logit-inflation check).
D2  A_r -> uniform over the 8 slots: does the query-side slot selection matter at all?
D3  direct value injection: R += beta_v * mean_pool(wv_r(S_K)), beta_v in {0.05, 0.1, 0.2}.

Single assignment = the item with the largest dev-acc gain (ties <0.5pp prefer D1;
all <0.5pp => ceiling).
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
EPS = 1e-3
BETAS = (0.05, 0.1, 0.2)


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def norm(s):
    s = re.sub(r"\s+", "", s.strip().lower())
    return s.rstrip("。.!?；;，,")


def top1_share(w):
    s = torch.linalg.svdvals(w.detach().float())
    e = s ** 2
    return float(e[0] / e.sum()), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dev", type=int, default=300)
    ap.add_argument("--n-logit", type=int, default=100)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))[:args.n_dev]
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3c6_clean.pt"), map_location="cuda",
                    weights_only=False)
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sea = sq.sea
    sea.qk_norm = True
    sea.use_s0_norm = True
    sea.readout_token = False
    sea.readout_mix = True
    sea.readout_stateq = False
    sea.readout_normR = True
    sea.r_center = True
    sea.use_state_readout = False
    sea.state_inject = False
    sea.ar_temp_learnable = True
    sea.ar_uniform = False
    sea.v_direct_beta = 0.0
    sea.eval()
    sea.h_calib = 1.0
    sea.h_dropout_p = 0.0
    print("clean ckpt loaded", flush=True)

    items = []
    with torch.no_grad():
        for it in dev:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
            items.append({"it": it, "ids": ids})

    def run_acc():
        ok, rows = 0, []
        for rec in items:
            ids = rec["ids"]
            sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
            gen = sq.generate_greedy(ids, max_new_tokens=MAX_NEW, eos_id=tok.eos_token_id,
                                     use_sea=True)
            sq.disable_sea()
            pred = tok.decode(gen[0], skip_special_tokens=True)
            good = bool(norm(pred) == norm(rec["it"]["answer"]))
            ok += int(good)
            rows.append({"id": rec["it"]["id"], "steps": int(rec["it"]["steps"]), "ok": good})
        by = {}
        for r in rows:
            by.setdefault(r["steps"], [0, 0])
            by[r["steps"]][0] += int(r["ok"])
            by[r["steps"]][1] += 1
        return {"acc": ok / len(items), "correct": ok, "n": len(items),
                "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                             for k, v in sorted(by.items())}, "rows": rows}

    def logit_stats(n=None):
        """Top-1 logit magnitude and top-5 token sets on the prefill position."""
        n = n or args.n_logit
        t1, sets = [], []
        with torch.no_grad():
            for rec in items[:n]:
                ids = rec["ids"]
                sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
                out = sq.forward(ids)
                sq.disable_sea()
                lg = out.logits[0, -1].float()
                t1.append(float(lg.max()))
                sets.append(set(lg.topk(5).indices.tolist()))
        return {"top1_logit_mean": float(np.mean(t1)), "top5_sets": sets}

    # ---------- baseline ----------
    print("arm clean(baseline) ...", flush=True)
    base = run_acc()
    base_lg = logit_stats()
    print("  %.4f" % base["acc"], flush=True)

    # ---------- D1: rank relaxation ----------
    wv = sea.wv_r.weight.detach().float().clone()
    t1_before, s_before = top1_share(sea.wv_r.weight)
    d1 = {"top1_before": round(t1_before, 5),
          "skipped": bool(t1_before >= 0.3)}
    if not d1["skipped"]:
        U, S, Vh = torch.linalg.svd(wv, full_matrices=False)
        s1 = S[0]
        S_cl = torch.clamp(S, min=EPS * s1)
        S_rw = S_cl * (s1 / S_cl).pow(0.5)
        W_new = (U * S_rw) @ Vh
        sea.wv_r.weight.data.copy_(W_new.to(sea.wv_r.weight.dtype))
        t1_after, s_after = top1_share(sea.wv_r.weight)
        print("D1 relaxed: top1 %.4f -> %.4f" % (t1_before, t1_after), flush=True)
        r1 = run_acc()
        lg1 = logit_stats()
        # top-5 overlap with the baseline
        ov = [len(a & b) / 5.0 for a, b in zip(base_lg["top5_sets"], lg1["top5_sets"])]
        d1.update({"acc": r1["acc"], "by_steps": r1["by_steps"],
                   "top1_after": round(t1_after, 5),
                   "eff_rank_before": int((s_before > EPS * s_before[0]).sum()),
                   "eff_rank_after": int((s_after > EPS * s_after[0]).sum()),
                   "cond_before": float(s_before[0] / s_before[-1]),
                   "cond_after": float(s_after[0] / s_after[-1]),
                   "sigma_min_before": float(s_before[-1]),
                   "sigma_min_after": float(s_after[-1]),
                   "top1_logit_before": base_lg["top1_logit_mean"],
                   "top1_logit_after": lg1["top1_logit_mean"],
                   "logit_change_pct": round(100 * (lg1["top1_logit_mean"]
                                                    / base_lg["top1_logit_mean"] - 1), 3),
                   "top5_overlap": round(float(np.mean(ov)), 4),
                   "gain_pp": round(100 * (r1["acc"] - base["acc"]), 3)})
        # restore
        sea.wv_r.weight.data.copy_(wv.to(sea.wv_r.weight.dtype))
    else:
        d1["note"] = "top-1 >= 0.3: V 通路未被秩正则限制，跳过"
    print(json.dumps({k: v for k, v in d1.items() if k not in ("by_steps",)}, ensure_ascii=False),
          flush=True)

    # ---------- D2: uniform A_r ----------
    sea.ar_uniform = True
    print("D2 uniform A_r ...", flush=True)
    r2 = run_acc()
    with torch.no_grad():
        ents = []
        for rec in items[:60]:
            ids = rec["ids"]
            sq.disable_sea()
            sq.capture_hidden = True
            sq.forward(ids)
            Hf = sq.captured_H.float()
            sq.captured_H = None
            sq.capture_hidden = False
            pm = torch.ones(Hf.shape[:2], dtype=torch.bool, device=Hf.device)
            S0 = sea.write_state(Hf, pm)
            S, _ = sea._recur(S0)
            sea.readout(Hf, S)
            A = sea.last_A_r[0].double()
            ents.append(float((-(A.clamp_min(1e-30).log()) * A).sum(-1).mean()))
    sea.ar_uniform = False
    d2 = {"acc": r2["acc"], "by_steps": r2["by_steps"],
          "entropy_uniform": round(float(np.mean(ents)), 5),
          "gain_pp": round(100 * (r2["acc"] - base["acc"]), 3)}
    print("  %.4f (H=%.4f)" % (r2["acc"], d2["entropy_uniform"]), flush=True)

    # ---------- D3: direct value injection ----------
    d3 = {"arms": []}
    for bv in BETAS:
        sea.v_direct_beta = bv
        print("D3 beta_v=%.2f ..." % bv, flush=True)
        r = run_acc()
        d3["arms"].append({"beta_v": bv, "acc": r["acc"], "by_steps": r["by_steps"],
                           "gain_pp": round(100 * (r["acc"] - base["acc"]), 3)})
        print("  %.4f" % r["acc"], flush=True)
    sea.v_direct_beta = 0.0
    best3 = max(d3["arms"], key=lambda a: a["acc"])
    d3["best"] = best3

    # ---------- single assignment ----------
    cands = [("D1_rank_relax", d1.get("gain_pp", None)),
             ("D2_uniform_ar", d2["gain_pp"]),
             ("D3_v_direct", best3["gain_pp"])]
    cands_f = [(k, v) for k, v in cands if v is not None]
    best = max(cands_f, key=lambda kv: kv[1])
    if best[1] < 0.5:
        verdict = "ceiling"
        verdict_txt = ("三项增益全部 <0.5pp（最大 %s %+.2fpp）→ V 通路吃满，0.5B 天花板确认"
                       % (best[0], best[1]))
    else:
        close = [k for k, v in cands_f if best[1] - v < 0.5]
        if len(close) > 1 and "D1_rank_relax" in close:
            verdict = "D1_rank_relax"
            verdict_txt = ("多项增益相近（%s），按规则优先选「去秩正则」（架构最简）"
                           % " / ".join("%s %+.2fpp" % (k, v) for k, v in cands_f))
        else:
            verdict = best[0]
            verdict_txt = "增益最大项：%s %+.2fpp" % (best[0], best[1])

    out = {"checkpoint": "ckpt_p5d3c6_clean.pt", "n_dev": len(items),
           "baseline": {k: v for k, v in base.items() if k != "rows"},
           "D1_rank_relax": d1, "D2_uniform_ar": d2, "D3_v_direct": d3,
           "verdict": verdict, "verdict_text": verdict_txt,
           "candidates_gain_pp": {k: v for k, v in cands_f}}
    json.dump(out, open(os.path.join(RUNS, "p5d3c7a_diag.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    L = []
    L.append("# P5d3c7a · V 通路诊断（不训练，dev %d，clean ckpt）\n" % len(items))
    L.append("> 2026-11-30｜ckpt_p5d3c6_clean.pt｜24 token 贪心｜dev %d｜未碰 test\n" % len(items))
    L.append("基线（clean，β 与 S_pool 段已删）：**%.2f%%**（2/3/4 = %s）。\n"
             % (100 * base["acc"],
                "/".join("%.2f" % (100 * base["by_steps"].get(s, {}).get("acc", 0))
                         for s in ("2", "3", "4"))))
    L.append("## ① W_v^r 秩放宽（数值安全版）\n")
    if d1.get("skipped"):
        L.append("- W_v^r top-1 = %.4f ≥ 0.3 → **跳过**：V 通路未被秩正则限制。\n" % d1["top1_before"])
    else:
        L.append("| 项 | 放宽前 | 放宽后 |")
        L.append("|---|---:|---:|")
        L.append("| top-1 占比 | %.4f | %.4f |" % (d1["top1_before"], d1["top1_after"]))
        L.append("| 有效秩（σ>1e-3·σ₁） | %d | %d |" % (d1["eff_rank_before"], d1["eff_rank_after"]))
        L.append("| 条件数 σ₁/σ_min | %.1f | %.1f |" % (d1["cond_before"], d1["cond_after"]))
        L.append("| σ_min | %.6f | %.6f |" % (d1["sigma_min_before"], d1["sigma_min_after"]))
        L.append("| dev acc | %.2f%% | **%.2f%%** |" % (100 * base["acc"], 100 * d1["acc"]))
        L.append("")
        L.append("- top-1 logit 均值：%.3f → %.3f（变化 %+.2f%%）" %
                 (d1["top1_logit_before"], d1["top1_logit_after"], d1["logit_change_pct"]))
        L.append("- top-5 token 与正常档平均重合度：%.2f" % d1["top5_overlap"])
        real = (d1["gain_pp"] > 1.0) and (abs(d1["logit_change_pct"]) < 20)
        L.append("- 判定：%s（增益 %+.2fpp，logit 变化 %+.1f%%）\n"
                 % ("**真实增益**" if real else "**伪增益**（未同时满足 >1pp 且 logit 变化 <20%）",
                    d1["gain_pp"], d1["logit_change_pct"]))
    L.append("## ② A_r 均匀权重消融\n")
    L.append("- 均匀权重 dev acc **%.2f%%**（基线 %.2f%%，%+.2fpp）；A_r 熵 %.4f。"
             % (100 * d2["acc"], 100 * base["acc"], d2["gain_pp"], d2["entropy_uniform"]))
    L.append("- 判定：%s\n"
             % ("均匀化反而更好/不掉 → 槽选择不重要，可直接简化"
                if d2["gain_pp"] >= -1.0 else "选槽有实质作用（掉 >1pp）"))
    L.append("## ③ V 通路直接注入（β_v 扫描）\n")
    L.append("| β_v | dev acc | 2/3/4 步 | 相对基线 |")
    L.append("|---:|---|---:|---:|")
    for a in d3["arms"]:
        L.append("| %.2f | **%.2f%%** | %s | %+.2f pp |"
                 % (a["beta_v"], 100 * a["acc"],
                    "/".join("%.2f" % (100 * a["by_steps"].get(s, {}).get("acc", 0))
                             for s in ("2", "3", "4")), a["gain_pp"]))
    L.append("")
    L.append("- 最优档：β_v=%.2f（%+.2fpp）。\n"
             % (best3["beta_v"], best3["gain_pp"]))
    L.append("## ④ 单一定位结论\n")
    L.append("**%s。**\n" % verdict_txt)
    open(os.path.join(RUNS, "p5d3c7a_diag.md"), "w", encoding="utf-8").write("\n".join(L))
    print(json.dumps({"verdict": verdict, "verdict_text": verdict_txt,
                      "gains": {k: v for k, v in cands_f}}, ensure_ascii=False, indent=2),
          flush=True)


if __name__ == "__main__":
    main()
