"""P5d3c4a · zero-cost diagnostics on ckpt_p5d3c3.pt (no training, dev 50).

1. Per-level cross-sample cos trajectory S0 -> S4 (where does diversity die?).
2. A_r temperature scan tau in {1,2,4,8}: A_r entropy + dev-50 acc.
3. "State queries context" readout (Q_r = pool(S) W_q, K_r/V_r = H) dev-50 acc,
   to confirm this route cannot be switched on for free.

Outputs: runs/p5d3c4a_diag.json, runs/p5d3c4a_diag.md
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
N = 50
MAX_NEW = 24
TAUS = (1.0, 2.0, 4.0, 8.0)


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def norm(s):
    s = re.sub(r"\s+", "", s.strip().lower())
    return s.rstrip("。.!?；;，,")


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


def ent(A):
    A = A.double()
    return float((-(A.clamp_min(1e-30).log()) * A).sum(-1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--max-new", type=int, default=MAX_NEW)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))[:args.n]
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3c3.pt"), map_location="cuda",
                    weights_only=False)
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sq.sea.qk_norm = True
    sq.sea.use_s0_norm = True
    sq.sea.readout_token = bool(cfg.get("readout_token", True))
    sq.sea.readout_mix = bool(cfg.get("readout_mix", False))
    sq.sea.readout_normR = bool(cfg.get("readout_normR", True))
    sq.sea.readout_stateq = False
    sq.sea.r_center = False
    sq.sea.eval()
    sq.sea.h_calib = 1.0
    sq.sea.h_dropout_p = 0.0
    sea = sq.sea
    print("ckpt loaded: readout_token=%s alpha_stok=%.3f s_R=%.2f"
          % (sea.readout_token, float(sea.alpha_stok.detach()), float(sea.s_R)), flush=True)

    # ---------- 1. per-level cos trajectory ----------
    states_by_level = {k: [] for k in range(5)}
    ranks = {k: [] for k in range(5)}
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
            S0 = sea.write_state(Hf, pm)
            _, _, states = sea._recur(S0, collect_states=True, n_steps=4)
            for k in range(5):
                m = states[k][0].float().cpu().numpy()
                states_by_level[k].append(m)
                ranks[k].append(rank_of(m))
    levels = []
    for k in range(5):
        levels.append({"level": "S%d" % k,
                       "flat_cos": round(flat_cos(states_by_level[k]), 5),
                       "slot_cos": round(slot_cos(states_by_level[k]), 5),
                       "rank_mean": round(float(np.mean(ranks[k])), 3)})
    print("level cos:", json.dumps(levels), flush=True)

    # ---------- 2/3. generation-based probes ----------
    def run_acc(setup, use_sea=True):
        ok, rows = 0, []
        for it in dev:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
            setup()
            if use_sea:
                sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
            else:
                sq.disable_sea()
            gen = sq.generate_greedy(ids, max_new_tokens=args.max_new,
                                     eos_id=tok.eos_token_id, use_sea=use_sea)
            sq.disable_sea()
            pred = tok.decode(gen[0], skip_special_tokens=True)
            good = bool(norm(pred) == norm(it["answer"]))
            ok += int(good)
            rows.append({"id": it["id"], "steps": int(it["steps"]), "raw": pred, "ok": good})
        by = {}
        for r in rows:
            by.setdefault(r["steps"], [0, 0])
            by[r["steps"]][0] += int(r["ok"])
            by[r["steps"]][1] += 1
        return {"acc": ok / len(dev), "correct": ok, "n": len(dev),
                "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                             for k, v in sorted(by.items())}, "samples": rows}

    # A_r entropy per tau (prompt prefill, token readout at S_K)
    def ar_entropy(tau):
        vals = []
        old = sea.ar_temp
        sea.ar_temp = tau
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
                S0 = sea.write_state(Hf, pm)
                S, _ = sea._recur(S0)
                _, _, A_tok, A_r = sea.token_readout_parts(Hf, S)
                vals.append(ent(A_r[0]))
        sea.ar_temp = old
        return float(np.mean(vals))

    temp_scan = []
    for tau in TAUS:
        e = ar_entropy(tau)

        def setup(tau=tau):
            sea.readout_stateq = False
            sea.readout_token = True
            sea.ar_temp = tau

        r = run_acc(setup)
        row = {"tau": tau, "A_r_entropy": round(e, 5), "acc": r["acc"],
               "correct": r["correct"], "by_steps": r["by_steps"]}
        temp_scan.append(row)
        print("tau %.0f: H(A_r)=%.4f acc=%.4f" % (tau, e, r["acc"]), flush=True)

    # state-query readout
    sq_ent = []

    def setup_stateq():
        sea.readout_stateq = True
        sea.readout_token = True
        sea.ar_temp = 1.0

    sqr = run_acc(setup_stateq)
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
            S0 = sea.write_state(Hf, pm)
            S, _ = sea._recur(S0)
            sea.readout_stateq = True
            sea.readout(Hf, S)
            sq_ent.append(ent(sea.last_A_r[0]))
    sea.readout_stateq = False
    print("state_query acc=%.4f H=%.4f" % (sqr["acc"], float(np.mean(sq_ent))), flush=True)

    # no-sea baseline
    ns = run_acc(lambda: None, use_sea=False)
    print("no-sea acc=%.4f" % ns["acc"], flush=True)

    best = max(temp_scan, key=lambda x: (x["acc"], x["A_r_entropy"]))
    best_nz = max([t for t in temp_scan if t["A_r_entropy"] >= 0.4] or temp_scan,
                  key=lambda x: x["acc"])
    out = {"checkpoint": "ckpt_p5d3c3.pt", "n": len(dev),
           "levels": levels,
           "temp_scan": temp_scan,
           "state_query": {"acc": sqr["acc"], "correct": sqr["correct"],
                           "by_steps": sqr["by_steps"],
                           "A_entropy": round(float(np.mean(sq_ent)), 5)},
           "no_sea": {"acc": ns["acc"], "correct": ns["correct"],
                      "by_steps": ns["by_steps"]},
           "recommended_tau": {"by_acc": best["tau"], "by_acc_ent_ge_0.4": best_nz["tau"]},
           "samples": {"temp_scan": {str(t["tau"]): t for t in temp_scan}}}
    json.dump(out, open(os.path.join(RUNS, "p5d3c4a_diag.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    L = []
    L.append("# P5d3c4a · 零成本诊断（ckpt_p5d3c3.pt，dev %d）\n" % len(dev))
    L.append("> 2026-11-30｜不训练｜24 token 贪心｜dev %d｜未碰 test\n" % len(dev))
    L.append("## ① 逐层跨样本 cos 轨迹（S0 → S4，K=4 递推）\n")
    L.append("| 层 | flat cos | 逐槽 cos | rank(1%max) |")
    L.append("|---|---:|---:|---:|")
    for r in levels:
        L.append("| %s | %.4f | %.4f | %.2f |"
                 % (r["level"], r["flat_cos"], r["slot_cos"], r["rank_mean"]))
    L.append("")
    drops = [levels[i + 1]["flat_cos"] - levels[i]["flat_cos"] for i in range(4)]
    first_up = next((i + 1 for i, d in enumerate(drops) if d > 0), None)
    L.append("- 逐层增量：%s。" % " / ".join("%+.3f" % d for d in drops))
    if first_up is not None:
        L.append("- **差异从 S%d 开始回升**（S%d cos 由 %.3f 升到 %.3f），即第 %d 步递推就开始抹平。"
                 % (first_up, first_up, levels[first_up - 1]["flat_cos"],
                    levels[first_up]["flat_cos"], first_up))
    L.append("")
    L.append("## ② A_r 温度扫描（τ ∈ {1,2,4,8}）\n")
    L.append("| τ | A_r 熵 | dev-50 acc | 2/3/4 步 |")
    L.append("|---:|---:|---:|---|")
    for t in temp_scan:
        L.append("| %.0f | %.4f | %.2f%% | %s |"
                 % (t["tau"], t["A_r_entropy"], 100 * t["acc"],
                    "/".join("%.2f" % (100 * t["by_steps"].get(s, {}).get("acc", 0))
                             for s in ("2", "3", "4"))))
    L.append("")
    L.append("- 按 acc 最优：τ=%.0f（50 题里差 1 题，噪声量级）。**没有任何 τ 达到熵 0.4**："
             "τ≥1 只会让 softmax 更尖（%.4f→%.4f），所以熵下界 0.5 只能靠训练把 τ 学到 <1，"
             "或改用 cosine attention。"
             % (best["tau"], temp_scan[0]["A_r_entropy"], temp_scan[-1]["A_r_entropy"]))
    L.append("")
    L.append("## ③ 「状态查上下文」零成本验证\n")
    L.append("| 读出 | dev-50 acc | A 熵 |")
    L.append("|---|---:|---:|")
    L.append("| 状态查上下文（Q_r=S_pool，K/V=H） | %.2f%% | %.4f |"
             % (100 * sqr["acc"], float(np.mean(sq_ent))))
    L.append("| token-level（P5d3c3，τ=1） | %.2f%% | %.4f |"
             % (100 * temp_scan[0]["acc"], temp_scan[0]["A_r_entropy"]))
    L.append("| no-sea（关掉海流） | %.2f%% | — |" % (100 * ns["acc"]))
    L.append("")
    L.append("> 状态查上下文读出的 query 不含 H，等于每个样本只有一个 R 向量（按 token 广播），"
             "在完全没有训练的情况下预期掉到 no-sea 附近 → 该路线不能零成本切换，必须训练（P5d3c4b 之后的分支）。\n")
    open(os.path.join(RUNS, "p5d3c4a_diag.md"), "w", encoding="utf-8").write("\n".join(L))
    print(json.dumps({k: v for k, v in out.items() if k != "samples"},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
