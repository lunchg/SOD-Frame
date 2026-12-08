"""P0.17 0.2 可行性：跨 token 持续状态是否存在 + 最小改动的接线检查（不训练）

事实（先取证）：
  v2_p0_15_insert_sup_ckpt_100000.pt: no_sea=True, state_dict 中 0 个 `.sea.` 键。
  SODModel.forward(ids, labels) 无 state 参数；SeaCell 的 `_carry_in` 只用于同一次 forward
  内的层间直连（state_direct），不是跨 token / 跨 chunk 的持久状态。
  `recur()` 是固定的 K=4 步展开，不是「持续重算到不动点」。
  生成是每 token 重跑全前缀（无 KV cache / 无状态增量）。

本脚本只做：
  1) 最小改动接线：S0 = exp(-softplus(λ)) * S_prev + write(H_chunk)（cfg.persist_state）
     + recompute_on=False 时跳过 K 步（解析极限 = 一次求值）；
  2) 单 chunk（≤64）与双 chunk（100 token）的 logits 对照；
  3) 只测 33/100 档基线（纯主干），三栏/三轴一律 NOT_MEASURED_ON_MODEL。

输出 runs/v2_p0_17_feasibility.json
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import torch
from types import SimpleNamespace

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import sod_layer as SL                        # noqa: E402

CKPT = os.path.join(RUNS, "v2_p0_15_insert_sup_ckpt_100000.pt")
TEST = os.path.join(RUNS, "v2_p0_16a_anchor_testset.json")
OUT = os.path.join(RUNS, "v2_p0_17_feasibility.json")

_s = importlib.util.spec_from_file_location(
    "X", os.path.join(ROOT, "scripts", "v2_p0_16a_eval.py"))
X = importlib.util.module_from_spec(_s)
_s.loader.exec_module(X)


def build(recompute_on=True):
    blob = torch.load(CKPT, map_location="cuda", weights_only=False)
    cfg = SimpleNamespace(**blob["cfg"])
    cfg.no_sea = False
    cfg.persist_state = True
    cfg.recompute_on = bool(recompute_on)
    m = SL.SODModel(cfg).cuda()
    miss, unexp = m.load_state_dict(blob["model"], strict=False)
    m.eval()
    return m, cfg, list(miss), list(unexp)


def main():
    toks, _ = X.load_vocab()
    test = json.load(open(TEST, encoding="utf-8"))
    by_tier = {}
    for s in test["samples"]:
        by_tier.setdefault(s["filler_count"], []).append(s)

    out = {"experiment": "P0.17 0.2 可行性（真实 ckpt 前向，不训练）",
           "ckpt": os.path.basename(CKPT),
           "evidence": {
               "no_sea": True, "sea_keys_in_ckpt": 0,
               "forward_signature": "SODModel.forward(ids, labels) —— 无 state 参数",
               "carry_scope": "SeaCell._carry_in 仅用于同一次 forward 的层间 state_direct",
               "recur": "固定 K=4 步展开，不是持续重算到不动点",
               "generation": "每 token 重跑全前缀（无 KV cache / 无状态增量）",
           },
           "minimal_change": {
               "persist_state": "S0 = exp(-softplus(log_lambda)) * S_prev + write(H_chunk)",
               "recompute_on": "False 时跳过 recur()，直接用 S0 读出（解析极限 = 一次求值）",
               "scope": "只改 SeaCell/SODModel，默认关；老 ckpt 不受影响",
           }}

    m, cfg, miss, unexp = build(True)
    print("build: sea cells", len(m.sea_cells), "missing", len(miss), "unexpected", len(unexp))
    print("lambda(per slot, pre-softplus):", [round(float(v.detach()), 3) for v in m.sea_cells[0].log_lambda])
    eng = X.Eng(m, cfg, toks)

    # 1) 单 chunk（33 token）标准 vs 带 state 的 chunked：初始应完全一致（wo_r=0）
    p33 = by_tier[0][0]["prompt"]
    ids33 = torch.tensor([eng.encode(p33) + [eng.eos]], device="cuda")
    with torch.no_grad():
        lg_full = m(ids33)
        lg_chunk, st = m(ids33, return_state=True)
    diff_single = float((lg_full - lg_chunk).abs().max())
    print("single-chunk max|diff| =", diff_single)

    # 2) 双 chunk（100 token）：chunked 会截断跨 chunk 注意力
    p100 = by_tier[4][0]["prompt"]
    ids100 = torch.tensor([eng.encode(p100) + [eng.eos]], device="cuda")
    with torch.no_grad():
        lg_all = m(ids100)
        lg1, s1 = m(ids100[:, :64], return_state=True)
        lg2, s2 = m(ids100[:, 64:], state_in=s1, return_state=True)
    diff_two = float((lg_all[:, -1] - lg2[:, -1]).abs().max())
    print("two-chunk last-logit max|diff| =", diff_two)
    state_norms = [round(float(t.norm()), 3) for t in s2]

    # 3) recompute_on=False：解析极限路径（一次求值）
    m2, cfg2, _, _ = build(False)
    eng2 = X.Eng(m2, cfg2, toks)
    with torch.no_grad():
        lg_all2 = m2(ids100)
        _ = m2(ids33, return_state=True)
    diff_norec = float((lg_all - lg_all2).abs().max())
    print("recompute_off vs on max|diff| =", diff_norec)

    # 4) 33/100 档基线（纯主干生成；不走 state，因为生成没有 KV cache）
    ax = {}
    for tier in (0, 4, 8, 16, 28):
        rows = by_tier[tier][:100]
        hit = sum(1 for s in rows if X.gen_max(eng, s["prompt"], 6) == s["gold"])
        ax[str(tier)] = {"n": len(rows), "exact": hit, "rate": round(hit / len(rows), 4),
                         "tokens": test["token_lengths"][str(tier)]["mean"]}
        print("anchor tier", tier, ax[str(tier)])

    out.update({
        "wiring_check": {
            "single_chunk_max_abs_logit_diff": round(diff_single, 8),
            "two_chunk_last_logit_max_abs_diff": round(diff_two, 6),
            "recompute_off_vs_on_max_abs_diff": round(diff_norec, 8),
            "note": "初始 wo_r=0（读出为零），sea 分支对 logits 无贡献；"
                    "单 chunk 完全一致是预期。双 chunk 的差异来自跨 chunk 注意力被截断，"
                    "不是状态机制在起作用。",
        },
        "state_shapes": [list(t.shape) for t in s2],
        "state_norms": state_norms,
        "lambda_softplus_decay_per_chunk": round(
            float(torch.exp(-torch.nn.functional.softplus(
                m.sea_cells[0].log_lambda[0]))), 4),
        "baseline_anchor_33_100": ax,
        "three_columns": {
            "memory": "NOT_MEASURED_ON_MODEL（需要训练后的持续状态与 KV/状态增量读数）",
            "long_context": "NOT_MEASURED_ON_MODEL（33→100 只有基线；长档未测）",
            "addressability": "NOT_MEASURED_ON_MODEL（不动点/地址读出未实现）",
        },
        "three_axes": {"exact_match": "NOT_MEASURED_ON_MODEL",
                       "ms_per_step": "NOT_MEASURED_ON_MODEL",
                       "peak_mem_GB": "NOT_MEASURED_ON_MODEL"},
        "structural_prereq": [
            "跨 token/跨 chunk 的持久状态（本轮接线了模型内的最小版本，但未训练）",
            "持续重算 on/off 的真循环（当前 recur 是固定 K=4 展开，不是收敛判据）",
            "慢模态 λ 与真实子空间必须训练得出（现在是 log_lambda=0 的初值）",
            "生成侧的状态增量（当前每 token 重跑全前缀，没有 KV cache）",
            "长上下文锚点训练数据（现有 p15 最大 99 token）",
        ],
        "verdict": "STRUCTURAL_PREREQ",
    })
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
