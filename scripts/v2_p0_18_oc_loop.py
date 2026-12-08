"""P0.18 ①′ 事实取证：回路闭合点 + 解析开关语义（零训练）

1) 回路：prefill 末态（SODModel.forward 的 state_out）→ 生成首步 → 逐步回传
   现状：生成函数每 token 重跑全前缀，不接收/回传 state → LOOP_NOT_CLOSED。
2) 解析开关：on=真循环到不动点（_converge）；off=闭式 S*（未推导 -> NotImplemented）。
   测：收敛所需迭代、残差、S* 与固定 K=4 的差距。
输出 runs/v2_p0_18_analytic_switch.json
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

_s = importlib.util.spec_from_file_location(
    "X", os.path.join(ROOT, "scripts", "v2_p0_16a_eval.py"))
X = importlib.util.module_from_spec(_s)
_s.loader.exec_module(X)

CKPT = os.path.join(RUNS, "v2_p0_15_insert_sup_ckpt_100000.pt")
OUT = os.path.join(RUNS, "v2_p0_18_analytic_switch.json")
TEST = os.path.join(RUNS, "v2_p0_16a_anchor_testset.json")


def build(mode, tol=1e-4, maxit=64):
    blob = torch.load(CKPT, map_location="cuda", weights_only=False)
    cfg = SimpleNamespace(**blob["cfg"])
    cfg.no_sea = False
    cfg.persist_state = True
    cfg.state_mode = mode
    cfg.state_tol = tol
    cfg.max_state_iters = maxit
    m = SL.SODModel(cfg).cuda()
    m.load_state_dict(blob["model"], strict=False)
    m.eval()
    return m, cfg


def main():
    toks, _ = X.load_vocab()
    test = json.load(open(TEST, encoding="utf-8"))
    p33 = [s for s in test["samples"] if s["filler_count"] == 0][0]["prompt"]
    m0, cfg0 = build("fixed_k")
    eng0 = X.Eng(m0, cfg0, toks)
    ids = torch.tensor([eng0.encode(p33) + [eng0.eos]], device="cuda")
    del m0
    torch.cuda.empty_cache()

    # --- converge ---
    m_conv, cfg_conv = build("converge")
    with torch.no_grad():
        m_conv(ids)
    conv = [{"cell": i, "iters": int(c._saved.get("conv_iters", -1)),
             "resid": float(c._saved.get("conv_resid", -1)),
             "S_out": c._saved["S_out"].detach().clone()}
            for i, c in enumerate(m_conv.sea_cells)]
    torch.cuda.empty_cache()

    # --- fixed K=4 ---
    m_k, cfg_k = build("fixed_k")
    with torch.no_grad():
        m_k(ids)
    fixed = [c._saved["S_out"].detach().clone() for c in m_k.sea_cells]
    torch.cuda.empty_cache()

    cmp = []
    for i, c in enumerate(m_conv.sea_cells):
        d = (conv[i]["S_out"] - fixed[i]).norm()
        ref = conv[i]["S_out"].norm().clamp_min(1e-8)
        cmp.append({"cell": i, "rel_diff_conv_vs_fixedK": round(float(d / ref), 6),
                    "conv_norm": round(float(conv[i]["S_out"].norm()), 4),
                    "fixedK_norm": round(float(fixed[i].norm()), 4)})

    # --- closed form：必须显式 NotImplemented，不得 skip-recur ---
    closed = {"status": None, "msg": None}
    try:
        m_cf, _ = build("closed_form")
        with torch.no_grad():
            m_cf(ids)
        closed = {"status": "RAN", "msg": "unexpected"}
    except NotImplementedError as e:
        closed = {"status": "NOT_IMPLEMENTED", "msg": str(e)}
    except Exception as e:  # noqa: BLE001
        closed = {"status": "ERROR", "msg": "%s: %s" % (type(e).__name__, e)}

    # --- 生成回路：每 token 是否重跑全前缀 ---
    m_gen, cfg_gen = build("fixed_k")
    eng = X.Eng(m_gen, cfg_gen, toks)
    calls = {"n": 0, "lens": []}
    orig = m_gen.forward

    def wrapped(ids_, *a, **kw):
        calls["n"] += 1
        calls["lens"].append(int(ids_.shape[1]))
        return orig(ids_, *a, **kw)

    m_gen.forward = wrapped
    cur = list(eng.encode(p33) + [eng.eos])
    gen = []
    with torch.no_grad():
        for _ in range(5):
            lg = m_gen(torch.tensor([cur], device="cuda"))
            nx = int(lg[0, -1].argmax())
            if nx == eng.eos:
                break
            gen.append(nx)
            cur.append(nx)
    m_gen.forward = orig

    out = {
        "experiment": "P0.18 ①′ 回路闭合 + 解析开关语义（零训练）",
        "ckpt": os.path.basename(CKPT), "step": 100000,
        "loop": {
            "prefill_state_out": "SODModel.forward(..., return_state=True) 返回 state_out（sod_layer.py:520）",
            "generation_uses_state": False,
            "generation_forwards": calls["n"],
            "generation_input_lengths": calls["lens"],
            "total_tokens_processed": sum(calls["lens"]),
            "note": "每生成 1 token 重跑一次全前缀；state_in 从未传入、state_out 从未回传",
            "verdict": "LOOP_NOT_CLOSED",
        },
        "switch_semantics": {
            "on_converge": "state_mode='converge'：_converge() 迭代到相对残差 < tol",
            "off_closed_form": "state_mode='closed_form'：未推导 -> 显式 NotImplementedError；"
                               "不再把 skip-recur 叫作解析极限",
            "closed_form_probe": closed,
        },
        "convergence": {
            "tol": 1e-4, "max_iters": 64,
            "cells": [{"cell": c["cell"], "iters": c["iters"], "resid": c["resid"]}
                      for c in conv],
        },
        "same_S_star": {
            "criterion": "闭式 S* 与收敛 S* 数值相等（容差内）才叫解析极限",
            "status": "NOT_MEASURED",
            "why": "闭式未推导；当前只能证明『真循环收敛』，不能证明『闭式等于它』",
            "conv_vs_fixedK": cmp,
        },
        "verdict": "LOOP_NOT_CLOSED",
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("conv", [(c["cell"], c["iters"], round(c["resid"], 6)) for c in conv])
    print("fixedK vs conv", cmp)
    print("closed", closed["status"])
    print("gen forwards", calls["n"], calls["lens"], "tokens", sum(calls["lens"]))
    print("verdict", out["verdict"])


if __name__ == "__main__":
    main()
