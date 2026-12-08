# -*- coding: utf-8 -*-
"""
P0.88 定位「输出恒定」的断点（零训练，只跑前向）

四档判据（从低到高）：
  M0 答案位 logits 跨样本 std > 0.5   模型至少「看见了」输入
  M1 输出 2 字符比例 ≥ 30%            学会答案长度
  M2 distinct predictions ≥ 3         不是常数
  M3 exact ≥ 10%                      检索开始工作

四条探针：
  1 loss mask 审计（每样本被监督 token 数）
  2 读出端参数范数（wo_r / s_R / alpha_r / w_bias / a）
  3 状态随输入的变化（40 条 prompt 的状态两两余弦）
  4 答案位 logits 的跨样本 std 与 argmax 集合（量化 M0）

边界：只加载 ckpt 跑前向；不改 sod_layer.py；B=1；不碰 test。
用法： py -3.11 scripts/v2_p0_88_dead_input.py --ckpt runs/v2_p0_81_A1_afix095_last.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RUNS = os.path.join(os.path.dirname(HERE), "runs")

import sod_layer as SL                  # noqa: E402
import v2_p0_74_train_batched as T      # noqa: E402

EOS = 2


def load(ckpt, dev="cuda"):
    from types import SimpleNamespace
    blob = torch.load(ckpt, map_location=dev, weights_only=False)
    cfg = SimpleNamespace(**blob["cfg"])
    m = SL.SODModel(cfg).to(dev)
    miss, unexp = m.load_state_dict(blob["model"], strict=False)
    m.eval()
    return m, cfg, blob.get("step"), list(miss), list(unexp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(RUNS, "v2_p0_81_A1_afix095_last.pt"))
    ap.add_argument("--n-state", type=int, default=40)
    ap.add_argument("--n-gen", type=int, default=60)
    args = ap.parse_args()
    dev = "cuda"
    tokens, stoi = T.load_vocab()
    model, cfg, step, miss, unexp = load(args.ckpt, dev)

    ev = json.load(open(os.path.join(RUNS, "v2_p0_68_kv_eval.json"), encoding="utf-8"))["samples"]
    rows = [r for Tk in ("64", "32", "16") for r in ev[Tk]][:max(args.n_state, args.n_gen)]
    out = {"ckpt": os.path.basename(args.ckpt), "step": step,
           "load_missing": miss, "load_unexpected": unexp,
           "cfg": {k: v for k, v in vars(cfg).items() if isinstance(v, (int, float, str, bool))}}

    # ---------------- 探针 1：loss mask ----------------
    tr = T.read_jsonl(os.path.join(RUNS, "v2_p0_68_kv_train.jsonl"))[:30]
    sup, example = [], None
    for r in tr:
        p = T.encode(r["prompt"], stoi) + [EOS]
        a = T.encode(r["answer"], stoi) + [EOS]
        n_sup = len(a)                      # labels 只保留答案段（prompt 段 -100）
        sup.append(n_sup)
        if example is None:
            example = {"prompt_len": len(p), "answer_len": len(a),
                       "n_supervised": n_sup, "answer": r["answer"],
                       "answer_tokens": a}
    out["probe1_mask"] = {
        "n_samples": len(sup), "n_supervised_min": min(sup), "n_supervised_max": max(sup),
        "n_supervised_mean": round(sum(sup) / len(sup), 2),
        "n_supervised_eq_1_pct": round(sum(1 for x in sup if x == 1) / len(sup) * 100, 1),
        "example": example,
        "note": "labels = [-100]*len(prompt) + answer+EOS，所以每样本被监督 token 数应 = len(answer)+1",
    }

    # ---------------- 探针 2：读出端参数范数 ----------------
    pat = ("wo_r", "s_R", "alpha_r", "w_bias", "a_logit", "log_lambda")
    pnorm = {}
    for n, p in model.named_parameters():
        if any(k in n for k in pat):
            pnorm[n] = {"norm": float(p.detach().norm()), "shape": list(p.shape),
                        "absmean": float(p.detach().abs().mean())}
    # 只看第一层 + 汇总
    first = {k: v for k, v in pnorm.items() if k.startswith("layers.0.") or k.endswith("s_R")}
    out["probe2_readout"] = {
        "layer0_and_global": first,
        "n_params_matched": len(pnorm),
        "wo_r_norm_layer0": [v["norm"] for k, v in pnorm.items()
                             if k.startswith("layers.0.") and "wo_r" in k],
        "s_R_norm": [v["norm"] for k, v in pnorm.items() if k.endswith("s_R")][:3],
    }

    # ---------------- 探针 3：状态是否随输入变化 ----------------
    S_list = []
    with torch.no_grad():
        for r in rows[:args.n_state]:
            ids = torch.tensor([T.encode(r["prompt"], stoi) + [EOS]], device=dev)
            model(ids)
            cell = model.sea_cells[-1]
            S = cell._saved.get("S_out")
            if S is None:
                S = cell._saved.get("S")
            S_list.append(S.reshape(S.shape[0], -1)[0].float().cpu())
    S = torch.stack(S_list)
    Sn = S / S.norm(dim=1, keepdim=True).clamp_min(1e-12)
    C = Sn @ Sn.T
    off = C[~torch.eye(C.shape[0], dtype=torch.bool)]
    out["probe3_state"] = {
        "n": int(S.shape[0]), "state_dim": int(S.shape[1]),
        "pairwise_cos_mean": round(float(off.mean()), 4),
        "pairwise_cos_min": round(float(off.min()), 4),
        "pairwise_cos_max": round(float(off.max()), 4),
        "verdict": ("WRITE_DEAD(cos≈1)" if float(off.mean()) > 0.99
                    else "state_varies(cos<0.99)"),
        "state_norm_mean": round(float(S.norm(dim=1).mean()), 4),
    }

    # ---------------- 探针 3b：状态谱（单个样本内，逐槽 SVD） ----------------
    spec = []
    with torch.no_grad():
        for r in rows[:5]:
            ids = torch.tensor([T.encode(r["prompt"], stoi) + [EOS]], device=dev)
            model(ids)
            cell = model.sea_cells[-1]
            S = cell._saved.get("S_out")
            if S is None:
                S = cell._saved.get("S")
            if S.dim() == 4:                                   # [B,n,ds,ds]（末位状态）
                M = S[0].float()
            elif S.dim() == 5:                                 # [B,T,n,ds,ds]
                M = S[0, -1].float()
            else:                                              # 向量海
                M = None
            if M is not None:
                sv = torch.linalg.svdvals(M)                   # [n,ds]
                p = sv / sv.sum(dim=1, keepdim=True).clamp_min(1e-12)
                er = torch.exp(-(p * p.clamp_min(1e-30).log()).sum(dim=1))
                spec.append({"sigma1_share": [round(float(x), 4) for x in p[:, 0].tolist()],
                             "eff_rank": [round(float(x), 2) for x in er.tolist()],
                             "sigma1": [round(float(x), 1) for x in sv[:, 0].tolist()]})
    out["probe3b_state_spectrum"] = {"per_sample": spec,
                                     "note": "sigma1_share≈1 → 该槽状态秩 1（方向被单一分量占据）"}
    L = []
    with torch.no_grad():
        for r in rows[:args.n_state]:
            ids = torch.tensor([T.encode(r["prompt"], stoi) + [EOS]], device=dev)
            lg = model(ids)
            L.append(lg[0, -1].float().cpu())
    L = torch.stack(L)
    std_per_dim = L.std(dim=0)
    am = L.argmax(dim=1)
    out["probe4_logit_std"] = {
        "n": int(L.shape[0]),
        "std_mean": round(float(std_per_dim.mean()), 4),
        "std_max": round(float(std_per_dim.max()), 4),
        "argmax_distinct": int(len(set(am.tolist()))),
        "argmax_values": sorted(set(am.tolist())),
        "argmax_tokens": sorted({tokens[i] if i < len(tokens) else "?" for i in set(am.tolist())}),
        "M0_pass": bool(float(std_per_dim.mean()) > 0.5),
    }

    # ---------------- M1/M2/M3：生成 60 条 ----------------
    prompts = [r["prompt"] for r in rows[:args.n_gen]]
    preds = T.gen_batch(model, prompts, tokens, stoi, dev)
    golds = [str(r["answer"]).replace(" ", "") for r in rows[:args.n_gen]]
    lens = [len(p) for p in preds]
    exact = sum(int(p.replace(" ", "") == g) for p, g in zip(preds, golds))
    from collections import Counter
    out["M_scores"] = {
        "n": len(preds),
        "M1_two_char_pct": round(sum(1 for x in lens if x == 2) / len(lens) * 100, 1),
        "M2_distinct_preds": len(set(preds)),
        "M2_top_preds": Counter(preds).most_common(5),
        "M3_exact_pct": round(exact / len(preds) * 100, 2),
        "pred_len_hist": dict(Counter(lens)),
        "gold_len_hist": dict(Counter(len(g) for g in golds)),
    }

    # ---------------- 判定串 ----------------
    m0 = out["probe4_logit_std"]["M0_pass"]
    p1_1 = out["probe1_mask"]["n_supervised_eq_1_pct"] > 50
    wo0 = (out["probe2_readout"]["wo_r_norm_layer0"] or [0])[0]
    s_R0 = (out["probe2_readout"]["s_R_norm"] or [0])[0]
    cos = out["probe3_state"]["pairwise_cos_mean"]
    if not m0:
        if p1_1:
            v = "MASK_BUG"
        elif wo0 < 1e-6 or s_R0 < 1e-6:
            v = "READOUT_DISCONNECTED"
        elif cos > 0.99:
            v = "WRITE_DEAD"
        else:
            v = "DEAD_INPUT(未定位)"
    elif out["M_scores"]["M1_two_char_pct"] < 30:
        v = "LENGTH_NOT_LEARNED"
    elif out["M_scores"]["M2_distinct_preds"] < 3:
        v = "M0_M1_ok_but_constant"
    else:
        v = "M2_ok"
    out["verdict"] = v

    tag = os.path.basename(args.ckpt).replace("_last.pt", "").replace("v2_p0_81_", "")
    p = os.path.join(RUNS, "v2_p0_88_dead_input_%s.json" % tag)
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("=== 探针1 loss mask ===")
    b = out["probe1_mask"]
    print(f"  每样本被监督 token: min={b['n_supervised_min']} max={b['n_supervised_max']} "
          f"mean={b['n_supervised_mean']}  等于1的比例={b['n_supervised_eq_1_pct']}%")
    print(f"  例: prompt_len={b['example']['prompt_len']} answer='{b['example']['answer']}' "
          f"answer_tokens={b['example']['answer_tokens']} n_sup={b['example']['n_supervised']}")
    print("=== 探针2 读出端范数（层0 / 全局）===")
    for k, vv in list(out["probe2_readout"]["layer0_and_global"].items())[:8]:
        print(f"  {k:44s} norm={vv['norm']:.4e} shape={vv['shape']}")
    print("=== 探针3 状态 ===")
    s = out["probe3_state"]
    print(f"  n={s['n']} dim={s['state_dim']} cos mean={s['pairwise_cos_mean']} "
          f"min={s['pairwise_cos_min']} max={s['pairwise_cos_max']} → {s['verdict']}")
    print("=== 探针4 logits 跨样本 std（M0）===")
    l = out["probe4_logit_std"]
    print(f"  std mean={l['std_mean']} max={l['std_max']} distinct argmax={l['argmax_distinct']} "
          f"tokens={l['argmax_tokens']} M0={l['M0_pass']}")
    print("=== M1/M2/M3 ===")
    m = out["M_scores"]
    print(f"  2字符比例={m['M1_two_char_pct']}%  distinct={m['M2_distinct_preds']} "
          f"top={m['M2_top_preds']}  exact={m['M3_exact_pct']}%  "
          f"pred_len={m['pred_len_hist']} gold_len={m['gold_len_hist']}")
    print(f"=== 判定 → {out['verdict']}")
    print(f"[out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


