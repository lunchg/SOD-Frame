"""P5d3c6a · where does L_state act? (no training, dev 300, ckpt_p5d3c5.pt)

Three inference arms:
  A  normal            (beta = learned 0.193)
  B  beta = 0          (explicit injection ablated)
  C  S_pool frozen     (S_pool replaced by the TRAIN-set mean -> no sample dependence)

Plus: S_pool diagnostics (pairwise cos, rank, norm distribution), W_q^r split self-check
and the ||W[:, H:]|| / ||W[:, :H]|| ratio.

Conclusion = the arm with the largest accuracy drop (single assignment, no thresholds).
Outputs: runs/p5d3c6a_diag.json, runs/p5d3c6a_diag.md, runs/p5d3c6a_spool_mean.pt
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
N_TRAIN_MEAN = 200


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def norm(s):
    s = re.sub(r"\s+", "", s.strip().lower())
    return s.rstrip("。.!?；;，,")


def vec_cos_list(vecs):
    M = np.stack([np.asarray(v).reshape(-1) for v in vecs]).astype(np.float64)
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    return float((C.sum() - n) / (n * (n - 1)))


def rank_of(mat, frac=0.01):
    s = np.linalg.svd(mat, compute_uv=False)
    return int((s > frac * s[0]).sum()) if s[0] > 0 else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dev", type=int, default=300)
    ap.add_argument("--n-train-mean", type=int, default=N_TRAIN_MEAN)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))[:args.n_dev]
    train = load_jsonl(os.path.join(DATA, "train.jsonl"))[:args.n_train_mean]
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3c5.pt"), map_location="cuda",
                    weights_only=False)
    sq.sea.enable_state_readout(len(tok))
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sea = sq.sea
    sea.qk_norm = True
    sea.use_s0_norm = True
    sea.readout_token = False
    sea.readout_mix = True
    sea.readout_stateq = False
    sea.readout_normR = bool(cfg.get("readout_normR", True))
    sea.r_center = bool(cfg.get("r_center", True))
    sea.use_state_readout = True
    sea.state_inject = True
    sea.ar_temp_learnable = True
    sea.beta_override = None
    sea.spool_override = None
    sea.eval()
    sea.h_calib = 1.0
    sea.h_dropout_p = 0.0
    beta = float(sea.beta_state.detach())
    print("ckpt loaded: beta=%.4f" % beta, flush=True)

    # ---------- W_q^r split self-check ----------
    H = int(sq.model.config.hidden_size)
    Wq = sea.wq_r_mix.weight.detach().float()
    d_in = int(Wq.shape[1])
    assert d_in == H + sea.d_slot, (d_in, H, sea.d_slot)
    n_h = float(Wq[:, :H].norm())
    n_s = float(Wq[:, H:].norm())
    w_ratio = n_s / (n_h + 1e-12)
    print("hidden=%d  wq_r_mix in=%d (=%d+%d)  ||W_s||/||W_h||=%.4f"
          % (H, d_in, H, sea.d_slot, w_ratio), flush=True)

    # ---------- cached train-set S_pool mean ----------
    spool_train = []
    with torch.no_grad():
        for it in train:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
            sq.disable_sea()
            sq.capture_hidden = True
            sq.forward(ids, attention_mask=torch.ones_like(ids))
            Hf = sq.captured_H.float()
            sq.captured_H = None
            sq.capture_hidden = False
            pm = torch.ones(Hf.shape[:2], dtype=torch.bool, device=Hf.device)
            S0 = sea.write_state(Hf, pm)
            S, _ = sea._recur(S0)
            spool_train.append(sea._pool_scale(S)[0].float().cpu())
    m_train = torch.stack(spool_train).mean(dim=0)
    torch.save(m_train, os.path.join(RUNS, "p5d3c6a_spool_mean.pt"))
    print("S_pool train mean: ||m||=%.3f (typical ||S_pool||=%.3f, n=%d)"
          % (float(m_train.norm()),
             float(np.mean([float(v.norm()) for v in spool_train])), len(spool_train)),
          flush=True)

    # ---------- encode dev once ----------
    items = []
    with torch.no_grad():
        for it in dev:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
            items.append({"it": it, "ids": ids})

    def run_arm(setup):
        setup()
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
                             for k, v in sorted(by.items())},
                "rows": rows}

    def s_normal():
        sea.beta_override = None
        sea.spool_override = None

    def s_beta0():
        sea.beta_override = 0.0
        sea.spool_override = None

    def s_frozen():
        sea.beta_override = None
        sea.spool_override = m_train.unsqueeze(0).to(sq.device)

    print("arm A: normal ...", flush=True)
    a = run_arm(s_normal)
    print("  acc %.4f" % a["acc"], flush=True)
    print("arm B: beta=0 ...", flush=True)
    b = run_arm(s_beta0)
    print("  acc %.4f" % b["acc"], flush=True)
    print("arm C: S_pool frozen ...", flush=True)
    c = run_arm(s_frozen)
    print("  acc %.4f" % c["acc"], flush=True)
    sea.beta_override = None
    sea.spool_override = None

    # ---------- S_pool diagnostics ----------
    spool_dev = []
    with torch.no_grad():
        for rec in items:
            ids = rec["ids"]
            sq.disable_sea()
            sq.capture_hidden = True
            sq.forward(ids, attention_mask=torch.ones_like(ids))
            Hf = sq.captured_H.float()
            sq.captured_H = None
            sq.capture_hidden = False
            pm = torch.ones(Hf.shape[:2], dtype=torch.bool, device=Hf.device)
            S0 = sea.write_state(Hf, pm)
            S, _ = sea._recur(S0)
            spool_dev.append(sea._pool_scale(S)[0].float().cpu().numpy())
    norms = [float(np.linalg.norm(v)) for v in spool_dev]
    sp = {"cross_cos": round(vec_cos_list(spool_dev), 5),
          "rank_mean": round(float(np.mean([rank_of(v.reshape(1, -1)) for v in spool_dev])), 3),
          "norm_mean": round(float(np.mean(norms)), 3),
          "norm_std": round(float(np.std(norms)), 3),
          "norm_min": round(float(np.min(norms)), 3),
          "norm_max": round(float(np.max(norms)), 3),
          "frozen_mean_norm": round(float(m_train.norm()), 3)}
    # rank of the [N, ds] matrix (cross-sample) tells how many directions S_pool spans
    sp["rank_cross_sample"] = rank_of(np.stack(spool_dev))

    # ---------- empirical query segment share ----------
    q_share = []
    with torch.no_grad():
        for rec in items[:60]:
            ids = rec["ids"]
            sq.disable_sea()
            sq.capture_hidden = True
            sq.forward(ids, attention_mask=torch.ones_like(ids))
            Hf = sq.captured_H.float()
            sq.captured_H = None
            sq.capture_hidden = False
            pm = torch.ones(Hf.shape[:2], dtype=torch.bool, device=Hf.device)
            S0 = sea.write_state(Hf, pm)
            S, _ = sea._recur(S0)
            Sp = sea._pool_scale(S)
            T = Hf.shape[1]
            q_full = sea.wq_r_mix(torch.cat([Hf, Sp.unsqueeze(1).expand(-1, T, -1)], dim=-1))
            q_h = sea.wq_r_mix(torch.cat([Hf, torch.zeros_like(Sp).unsqueeze(1)
                                          .expand(-1, T, -1)], dim=-1))
            q_s = sea.wq_r_mix(torch.cat([torch.zeros_like(Hf),
                                          Sp.unsqueeze(1).expand(-1, T, -1)], dim=-1))
            q_share.append(float(q_s.norm() / (q_h.norm() + 1e-12)))
    q_ratio = float(np.mean(q_share))
    expected = (0.085 / 0.915) ** 0.5
    split_ok = bool(0.5 * expected <= (q_ratio / expected) ** 0.5 <= 2.0)
    print("q_state/q_H = %.4f (expected ~%.3f)  split_check=%s"
          % (q_ratio, expected, split_ok), flush=True)

    # ---------- conclusion ----------
    drops = {"A_normal": 0.0,
             "B_beta0": round(100 * (a["acc"] - b["acc"]), 3),
             "C_spool_frozen": round(100 * (a["acc"] - c["acc"]), 3)}
    top = max(drops.items(), key=lambda kv: kv[1])
    if top[1] < 2.0:
        concl = "none"          # branch 3
        concl_text = ("三档掉幅都 <2pp（最大 %s %+.2fpp）→ S_K 参与已接近架构上限"
                      % (top[0], top[1]))
    elif top[0] == "C_spool_frozen":
        concl = "spool"
        concl_text = ("掉得最多的是 S_pool 冻结档（%+.2fpp）→ 主通路 = S_pool → W_q^r"
                      % top[1])
    elif top[0] == "B_beta0":
        concl = "beta"
        concl_text = "掉得最多的是 β 强制 0 档（%+.2fpp）→ 主通路 = β·R_state" % top[1]
    else:
        concl = "none"
        concl_text = "无法判定"

    out = {"checkpoint": "ckpt_p5d3c5.pt", "n_dev": len(items), "beta": round(beta, 5),
           "arms": {"A_normal": {k: v for k, v in a.items() if k != "rows"},
                    "B_beta0": {k: v for k, v in b.items() if k != "rows"},
                    "C_spool_frozen": {k: v for k, v in c.items() if k != "rows"}},
           "drops_pp": drops, "conclusion": concl, "conclusion_text": concl_text,
           "spool": sp,
           "wq_split": {"hidden_dim": H, "d_in": d_in, "d_slot": sea.d_slot,
                        "w_state_seg_norm": round(n_s, 4), "w_h_seg_norm": round(n_h, 4),
                        "w_ratio": round(w_ratio, 5),
                        "q_state_over_q_h": round(q_ratio, 5),
                        "expected_ratio": round(float(expected), 5),
                        "check_pass": split_ok},
           "samples": {k: v["rows"] for k, v in (("A", a), ("B", b), ("C", c))}}
    json.dump(out, open(os.path.join(RUNS, "p5d3c6a_diag.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    L = []
    L.append("# P5d3c6a · L_state 作用位置诊断（不训练，dev %d）\n" % len(items))
    L.append("> 2026-11-30｜ckpt_p5d3c5.pt｜24 token 贪心｜dev %d｜未碰 test\n" % len(items))
    L.append("## ① 三档消融\n")
    L.append("| 档 | 配置 | dev acc | 2/3/4 步 | 相对正常档 |")
    L.append("|---|---|---:|---|---:|")
    for key, name, cfg_txt in (("A_normal", "A 正常", "β=%.3f" % beta),
                               ("B_beta0", "B 强制 β=0", "去掉显式注入"),
                               ("C_spool_frozen", "C 冻结 S_pool", "训练集均值，无样本依赖")):
        r = out["arms"][key]
        dd = "" if key == "A_normal" else "%+.2f pp" % drops[key]
        L.append("| %s | %s | **%.2f%%** | %s | %s |"
                 % (name, cfg_txt, 100 * r["acc"],
                    "/".join("%.2f" % (100 * r["by_steps"].get(s, {}).get("acc", 0))
                             for s in ("2", "3", "4")), dd))
    L.append("")
    L.append("**单一定位结论：%s。**\n" % concl_text)
    L.append("## ② S_pool 诊断（dev %d）\n" % len(items))
    L.append("| 指标 | 值 |")
    L.append("|---|---:|")
    L.append("| 跨样本 pairwise cos | %.4f |" % sp["cross_cos"])
    L.append("| rank（单样本 SVD>1%%max，均值） | %.2f |" % sp["rank_mean"])
    L.append("| rank（跨样本矩阵） | %d |" % sp["rank_cross_sample"])
    L.append("| ‖S_pool‖ 均值 ± 标准差 | %.2f ± %.2f |" % (sp["norm_mean"], sp["norm_std"]))
    L.append("| ‖S_pool‖ min / max | %.2f / %.2f |" % (sp["norm_min"], sp["norm_max"]))
    L.append("| 冻结用训练均值 ‖m‖ | %.2f |" % sp["frozen_mean_norm"])
    L.append("")
    L.append("## ③ W_q^r 切分点自检与权重分布\n")
    L.append("| 项 | 值 |")
    L.append("|---|---:|")
    L.append("| hidden_dim（config） | %d |" % H)
    L.append("| wq_r_mix 输入维 | %d（= %d + %d） |" % (d_in, H, sea.d_slot))
    L.append("| ‖W[:, H:]‖₂（S_pool 段） | %.4f |" % n_s)
    L.append("| ‖W[:, :H]‖₂（H 段） | %.4f |" % n_h)
    L.append("| 权重范数比 | %.5f |" % w_ratio)
    L.append("| 实测 ‖Q_state‖/‖Q_H‖ | %.5f |" % q_ratio)
    L.append("| 期望比 √(0.085/0.915) | %.4f |" % expected)
    L.append("| 切分点自检 | %s |" % ("通过" if split_ok else "**异常（偏差 >2×）**"))
    L.append("")
    open(os.path.join(RUNS, "p5d3c6a_diag.md"), "w", encoding="utf-8").write("\n".join(L))
    print(json.dumps({k: v for k, v in out.items() if k != "samples"},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
