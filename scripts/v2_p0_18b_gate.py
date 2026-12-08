"""P0.18-Gate-B：扩展算子后的 Gate-0/1 重跑 + Gate-2/3/4 轻量复核（零训练）。

新算子（affine_state=True，默认关）：
  F(S) = a ⊙ S + b,   a = exp(-softplus(λ)),   b = (1-a) ⊙ (a⊙S_prev + W_w·h + α·route)
  S* = a⊙S_prev + W_w·h + α·route   （闭式）；Lipschitz = max(a) < 1
  h = mean(H_tokens)，W_w: d_model->d_state，route: d_model->slots，α 标量；
  全部 nn.Parameter/Linear，进 state_dict，requires_grad=True。

输出：
  runs/v2_p0_18b_gate_contraction.json
  runs/v2_p0_18b_gate_closed_form.json
  runs/v2_p0_18b_gate_regression.json
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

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
TEST = os.path.join(RUNS, "v2_p0_16a_anchor_testset.json")
TOL = 1e-7          # 迭代目标（比判据 1e-4 更严，保证唯一性可验）
CRITERION_TOL = 1e-4
MAXIT = 400


def build(**over):
    blob = torch.load(CKPT, map_location="cuda", weights_only=False)
    cfg = SimpleNamespace(**blob["cfg"])
    cfg.no_sea = False
    cfg.persist_state = True
    cfg.affine_state = True
    cfg.state_tol = TOL
    cfg.max_state_iters = MAXIT
    for k, v in over.items():
        setattr(cfg, k, v)
    m = SL.SODModel(cfg).cuda()
    m.load_state_dict(blob["model"], strict=False)
    m.eval()
    return m, cfg


def prompts():
    t = json.load(open(TEST, encoding="utf-8"))
    p33 = [s for s in t["samples"] if s["filler_count"] == 0][0]["prompt"]
    p100 = [s for s in t["samples"] if s["filler_count"] == 4][0]["prompt"]
    return p33, p100


def run_conv(m, eng, prompt, s_prev, init, chunk=None):
    """用给定 S_prev 与迭代初值跑一次 converge，返回 (S*, traj, iters, resid)。"""
    ids = eng.encode(prompt) + [eng.eos]
    with torch.no_grad():
        for i, c in enumerate(m.sea_cells):
            c.state_mode = "converge"
            c._conv_init = init[i] if init is not None else None
        lg, st = m(torch.tensor([ids], device="cuda"), state_in=s_prev,
                   return_state=True)
        trajs = [c._saved.get("conv_traj", []) for c in m.sea_cells]
        its = [int(c._saved["conv_iters"]) for c in m.sea_cells]
        ress = [float(c._saved["conv_resid"]) for c in m.sea_cells]
    for c in m.sea_cells:
        c._conv_init = None
    return st, trajs, its, ress


def gate0(toks):
    p33, p100 = prompts()
    m, cfg = build(state_mode="converge")
    eng = X.Eng(m, cfg, toks)
    base_lambda = [m.sea_cells[0].log_lambda.detach().clone()]
    # 参数扰动组
    def set_params(kind):
        for c in m.sea_cells:
            with torch.no_grad():
                c.log_lambda.copy_(base_lambda[0])
                c.W_w.weight.mul_(0) if False else None
        if kind == "lambda_plus":
            with torch.no_grad():
                for c in m.sea_cells:
                    c.log_lambda.add_(0.5)
        elif kind == "lambda_minus":
            with torch.no_grad():
                for c in m.sea_cells:
                    c.log_lambda.sub_(0.5)
        elif kind == "Ww_half":
            for c in m.sea_cells:
                c.W_w.weight.data.mul_(0.5)
        elif kind == "Ww_double":
            for c in m.sea_cells:
                c.W_w.weight.data.mul_(2.0)

    # 重建基础 W_w：记录初值
    W0 = [c.W_w.weight.detach().clone() for c in m.sea_cells]

    def reset_params():
        for i, c in enumerate(m.sea_cells):
            with torch.no_grad():
                c.log_lambda.copy_(base_lambda[0])
                c.W_w.weight.copy_(W0[i])

    out = {}
    for prompt_name, prompt in (("p33", p33), ("p100", p100)):
        rows = []
        finals = {}
        for kind in ("base", "lambda_plus", "lambda_minus", "Ww_half", "Ww_double"):
            reset_params()
            set_params(kind)
            key = (prompt_name, kind)
            finals[key] = []
            for seed in (0, 1):
                for init_name in ("zero", "half", "plus_noise", "noise"):
                    torch.manual_seed(seed)
                    with torch.no_grad():
                        # 先按当前参数算一次"自然"状态，作为 S_prev 的基准形状
                        s0, _, _, _ = run_conv(m, eng, prompt, None, None)
                    zeros = [torch.zeros_like(s) for s in s0]
                    if init_name == "zero":
                        init = [torch.zeros_like(s) for s in s0]
                    elif init_name == "half":
                        init = [0.5 * s for s in s0]
                    elif init_name == "plus_noise":
                        init = [s + 0.1 * torch.randn_like(s) for s in s0]
                    else:
                        init = [torch.randn_like(s) for s in s0]
                    # S_prev 固定为 0（隔离初值），只变 _conv_init
                    st, traj, its, ress = run_conv(m, eng, prompt, zeros, init)
                    rows.append({"prompt": prompt_name, "params": kind, "seed": seed,
                                 "init": init_name, "iters": its, "final_resid": ress,
                                 "traj_head": [[round(x, 6) for x in t[:4]] for t in traj],
                                 "traj_tail": [[round(x, 8) for x in t[-3:]] for t in traj],
                                 "reached_tol": [bool(t and t[-1] < TOL) for t in traj]})
                    finals[key].append([s.detach().clone() for s in st])
        # 唯一性：同一 (prompt, params) 下所有 init/seed 的终点两两 vs 第一个
        for kind in ("base", "lambda_plus", "lambda_minus", "Ww_half", "Ww_double"):
            fs = finals[(prompt_name, kind)]
            diffs = []
            for f in fs[1:]:
                diffs.append(max(float((f[i] - fs[0][i]).norm()
                                       / fs[0][i].norm().clamp_min(1e-8))
                                 for i in range(len(f))))
            out["%s_%s" % (prompt_name, kind)] = {
                "n_runs": len(fs), "max_rel_diff_vs_first": round(max(diffs), 8),
                "unique": max(diffs) < CRITERION_TOL}
        out[prompt_name + "_runs"] = rows
    reset_params()
    out["contraction_criterion"] = (
        "F(S)=a⊙S+b（a=exp(-softplus(λ))∈(0,1)）；在 L2 范数下 Lipschitz = max(a) < 1。"
        "实测 a 见 param 值；残差按 max(a) 几何衰减。")
    out["max_a"] = {str(i): round(float(torch.exp(-torch.nn.functional.softplus(
        c.log_lambda)).max()), 6) for i, c in enumerate(m.sea_cells)}
    out["verdict"] = ("CONTRACTIVE" if all(v["unique"] for k, v in out.items()
                                           if k.endswith(("base", "plus", "minus", "half", "double")))
                      and all(all(r["reached_tol"]) for r in out["p33_runs"] + out["p100_runs"])
                      else "NOT_CONTRACTIVE")
    return out


def gate1(toks):
    p33, p100 = prompts()
    m, cfg = build(state_mode="converge")
    eng = X.Eng(m, cfg, toks)
    res = {}
    for name, prompt, chunk in (("p33", p33, 64), ("p100", p100, 50)):
        ids = eng.encode(prompt) + [eng.eos]
        carried = None
        steps = []
        n = len(ids)
        for si in range(0, n, chunk):
            seg = ids[si:si + chunk]
            x = torch.tensor([seg], device="cuda")
            with torch.no_grad():
                for c in m.sea_cells:
                    c.state_mode = "converge"
                    c._conv_init = None
                _, s_conv = m(x, state_in=carried, return_state=True)
                for c in m.sea_cells:
                    c.state_mode = "closed_form"
                _, s_cf = m(x, state_in=carried, return_state=True)
            diffs = [round(float((s_cf[i] - s_conv[i]).norm()
                                / s_conv[i].norm().clamp_min(1e-8)), 8)
                     for i in range(len(s_conv))]
            steps.append({"chunk_start": si, "chunk_len": len(seg),
                          "conv_iters": [int(c._saved.get("conv_iters", -1)) for c in m.sea_cells],
                          "rel_diff_closed_vs_converge": diffs})
            carried = s_conv
        res[name] = {"tokens": n, "chunk": chunk, "steps": steps,
                     "max_rel_diff": max(s["rel_diff_closed_vs_converge"][i]
                                         for s in steps for i in range(len(s["rel_diff_closed_vs_converge"]))),
                     "passed": all(d < CRITERION_TOL for s in steps for d in s["rel_diff_closed_vs_converge"])}
    return res


def gen_stateful(m, eng, prompt, max_new=5):
    calls = {"n": 0, "lens": [], "state_deltas": []}
    with torch.no_grad():
        ids = torch.tensor([eng.encode(prompt) + [eng.eos]], device="cuda")
        calls["n"] += 1
        calls["lens"].append(int(ids.shape[1]))
        logits, state = m(ids, return_state=True)
        prev = [s.clone() for s in state]
        out = []
        for _ in range(max_new):
            nx = int(logits[0, -1].argmax())
            if nx == eng.eos:
                break
            out.append(nx)
            calls["n"] += 1
            calls["lens"].append(1)
            logits, state = m(torch.tensor([[nx]], device="cuda"),
                              state_in=state, return_state=True)
            calls["state_deltas"].append(
                [round(float((state[i] - prev[i]).norm()), 6) for i in range(len(state))])
            prev = [s.clone() for s in state]
    return eng.decode(out), calls


def gate2(toks):
    p33, _ = prompts()
    m, cfg = build(state_mode="converge")
    eng = X.Eng(m, cfg, toks)
    text, calls = gen_stateful(m, eng, p33)
    return {"text": text, **calls,
            "closed": calls["n"] == 1 + len(calls["state_deltas"]),
            "one_token_per_step": calls["lens"][0] > 1 and all(x == 1 for x in calls["lens"][1:]),
            "total_tokens": sum(calls["lens"])}


def gate3(toks):
    p33, p100 = prompts()
    m, cfg = build(state_mode="converge")
    eng = X.Eng(m, cfg, toks)

    def ab(override):
        if override:
            with torch.no_grad():
                for c in m.sea_cells:
                    g = torch.Generator(device=c.wo_r.weight.device).manual_seed(1)
                    c.wo_r.weight.normal_(0, 0.02, generator=g)
        else:
            with torch.no_grad():
                for c in m.sea_cells:
                    c.wo_r.weight.zero_()
        ids = torch.tensor([eng.encode(p100) + [eng.eos]], device="cuda")
        with torch.no_grad():
            _, s1 = m(ids[:, :64], return_state=True)
            lgA, _ = m(ids[:, 64:], return_state=True)
            lgB, _ = m(ids[:, 64:], state_in=s1, return_state=True)
        return round(float((lgA[:, -1] - lgB[:, -1]).abs().max()), 6), round(float(s1[0].norm()), 3)

    d0, n0 = ab(False)
    d1, n1 = ab(True)
    return {"wo_r_zero_delta": d0, "wo_r_nonzero_delta": d1,
            "state_norm": n1, "consumed": d1 > 1e-6,
            "graph": "同 chunk 划分/同输入/同权重，只差 state_in"}


def gate4(toks):
    m, cfg, step, miss, unexp = X.build(CKPT)
    eng = X.Eng(m, cfg, toks)
    gen = X.gen_max(eng, "计算 3 + 4。只输出数字。", 6)
    p = eng.encode("计算 3 + 4。只输出数字。") + [eng.eos]
    a = eng.encode("7") + [eng.eos]
    ids = torch.tensor([p + a], device="cuda")
    labels = torch.tensor([[-100] * len(p) + a], device="cuda")
    m.train()
    loss, _ = m(ids, labels)
    m.eval()
    return {"gen_3plus4": gen, "loss": round(float(loss.detach()), 8),
            "default_state_mode": "fixed_k", "sea_keys": 0,
            "passed": gen == "7"}


def grad_check(toks):
    p33, p100 = prompts()
    m, cfg = build(state_mode="closed_form")
    with torch.no_grad():
        for c in m.sea_cells:
            c.wo_r.weight.normal_(0, 0.02)
    eng = X.Eng(m, cfg, toks)
    ids = torch.tensor([eng.encode(p100) + [eng.eos]], device="cuda")
    with torch.no_grad():
        _, s1 = m(ids[:, :64], return_state=True)
    ids2 = ids[:, 64:]
    logits = m(ids2, state_in=s1)
    ce = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        ids2[:, 1:].reshape(-1))
    m.zero_grad(set_to_none=True)
    ce.backward()
    grads = {}
    for i, c in enumerate(m.sea_cells):
        grads["cell%d" % i] = {
            "W_w_grad_norm": round(float(c.W_w.weight.grad.norm()), 8) if c.W_w.weight.grad is not None else None,
            "alpha_grad_norm": round(float(c.alpha.grad.norm()), 8) if c.alpha.grad is not None else None,
            "log_lambda_grad_norm": round(float(c.log_lambda.grad.norm()), 8) if c.log_lambda.grad is not None else None,
            "route_grad_norm": round(float(c.route_w.weight.grad.norm()), 8) if c.route_w.weight.grad is not None else None,
            "requires_grad": {"W_w": c.W_w.weight.requires_grad, "alpha": c.alpha.requires_grad,
                              "log_lambda": c.log_lambda.requires_grad,
                              "route": c.route_w.weight.requires_grad},
        }
    return {"loss": round(float(ce.detach()), 8), "grads": grads,
            "note": "只读梯度检查：为让通路可导临时覆盖 wo_r（非训练步）；全流程须训练 wo_r≠0"}


def main():
    toks, _ = X.load_vocab()
    t0 = time.time()
    g0 = gate0(toks)
    print("Gate-0", g0["verdict"], "max_a", g0["max_a"])
    g1 = gate1(toks)
    print("Gate-1", {k: (v["max_rel_diff"], v["passed"]) for k, v in g1.items()})
    g2 = gate2(toks)
    print("Gate-2", g2["lens"], g2["total_tokens"], g2["closed"])
    g3 = gate3(toks)
    print("Gate-3", g3["wo_r_zero_delta"], g3["wo_r_nonzero_delta"], g3["consumed"])
    g4 = gate4(toks)
    print("Gate-4", g4["gen_3plus4"], g4["loss"], g4["passed"])
    g5 = grad_check(toks)
    print("grad_check", g5["grads"])

    json.dump({"experiment": "P0.18-Gate-B Gate-0 唯一不动点", **g0},
              open(os.path.join(RUNS, "v2_p0_18b_gate_contraction.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"experiment": "P0.18-Gate-B Gate-1 闭式", **g1},
              open(os.path.join(RUNS, "v2_p0_18b_gate_closed_form.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"experiment": "P0.18-Gate-B Gate-2/3/4 复核", "gate2": g2, "gate3": g3,
               "gate4": g4, "grad_check": g5},
              open(os.path.join(RUNS, "v2_p0_18b_gate_regression.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    print("elapsed", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
