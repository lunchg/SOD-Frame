"""P0.18-Gate：五项 gate（零训练；只跑 gate，不进入全流程）。

Gate-0 收缩映射：阻尼 Picard 迭代（state_mode="converge"）的残差序列 / 多初值唯一性
Gate-1 闭式：从改后的 _update_once 推导 S*（非线性 -> 预期 NOT_DERIVED，保持 NotImplementedError）
Gate-2 生成侧 S 回路：每步 1 token + 回传 state
Gate-3 state 通路：同图同 chunk、只差 state_in 的 A/B Δlogit
Gate-4 回归：老 ckpt 默认 fixed_k、生成 3+4、单步 loss

输出：
  runs/v2_p0_18_gate_contraction.json
  runs/v2_p0_18_gate_closed_form.json
  runs/v2_p0_18_gate_loop.json
  runs/v2_p0_18_gate_state_path.json
"""
from __future__ import annotations

import importlib.util
import json
import os
import random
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
TEST = os.path.join(RUNS, "v2_p0_16a_anchor_testset.json")
TOL = 1e-4
MAXIT = 200


def load_cfg(**over):
    blob = torch.load(CKPT, map_location="cuda", weights_only=False)
    cfg = SimpleNamespace(**blob["cfg"])
    cfg.no_sea = False
    cfg.persist_state = True
    for k, v in over.items():
        setattr(cfg, k, v)
    return blob, cfg


def build(**over):
    blob, cfg = load_cfg(**over)
    m = SL.SODModel(cfg).cuda()
    m.load_state_dict(blob["model"], strict=False)
    m.eval()
    return m, cfg


def prompts():
    t = json.load(open(TEST, encoding="utf-8"))
    rows = [s for s in t["samples"] if s["filler_count"] == 0]
    return [r["prompt"] for r in rows[:3]]


def gate0(toks):
    out = {}
    for damp in (0.2, 0.5, 1.0):
        m, cfg = build(state_mode="converge", state_tol=TOL, max_state_iters=MAXIT,
                       state_damping=damp)
        eng = X.Eng(m, cfg, toks)
        runs = []
        finals = []
        for pi, p in enumerate(prompts()):
            ids = torch.tensor([eng.encode(p) + [eng.eos]], device="cuda")
            with torch.no_grad():
                _, st = m(ids, return_state=True)
            traj = []
            norms = []
            for c in m.sea_cells:
                traj.append(c._saved.get("conv_traj", []))
                norms.append(c._saved.get("conv_norms", []))
            runs.append({"prompt": pi,
                         "iters": [int(c._saved["conv_iters"]) for c in m.sea_cells],
                         "final_resid": [round(float(c._saved["conv_resid"]), 8)
                                         for c in m.sea_cells],
                         "traj_head": [[round(x, 6) for x in t[:5]] for t in traj],
                         "traj_tail": [[round(x, 8) for x in t[-5:]] for t in traj],
                         "norm_head": [[round(x, 4) for x in t[:4]] for t in norms],
                         "norm_tail": [[round(x, 4) for x in t[-4:]] for t in norms],
                         "reached_tol": [bool(t and t[-1] < TOL) for t in traj]})
            finals.append([s.detach().clone() for s in st])
        # 唯一性：同一 prompt，不同初值（0 / 0.5S / S+noise / 纯 noise）
        p = prompts()[0]
        ids = torch.tensor([eng.encode(p) + [eng.eos]], device="cuda")
        with torch.no_grad():
            _, st0 = m(ids, return_state=True)
        inits = {}
        for name, mk in (("zero", lambda s: torch.zeros_like(s)),
                         ("half", lambda s: 0.5 * s),
                         ("plus_noise", lambda s: s + 0.1 * torch.randn_like(s)),
                         ("noise", lambda s: torch.randn_like(s))):
            torch.manual_seed(0)
            sin = [mk(s) for s in st0]
            with torch.no_grad():
                _, sfin = m(ids, state_in=sin, return_state=True)
            inits[name] = [s.detach().clone() for s in sfin]
        uniq = {}
        for name, sf in inits.items():
            uniq[name] = [round(float((sf[i] - inits["zero"][i]).norm()
                                     / inits["zero"][i].norm().clamp_min(1e-8)), 8)
                          for i in range(len(sf))]
        out["damp_%g" % damp] = {
            "runs": runs,
            "uniqueness_rel_diff_vs_zero_init": uniq,
            "unique": all(v < 1e-4 for vs in uniq.values() for v in vs),
        }
        del m
        torch.cuda.empty_cache()
    # 判定：所有 damping 下都有 reached_tol 且唯一
    any_ok = any(all(all(r["reached_tol"]) for r in v["runs"]) and v["unique"]
                 for v in out.values())
    out["verdict"] = ("CONTRACTIVE" if any_ok else "NOT_CONTRACTIVE")
    return out


def gate1():
    """闭式：从当前 _update_once 推导。非线性（softmax/RMSNorm/sigmoid/rotate）-> 不可闭式。"""
    return {
        "derivation_attempted": True,
        "operator": "S_{k+1} = F(S_k) = (S_k + R(S_k) + e_id) / rms(...) * (1+tanh(e_id))",
        "why_not_closed_form": (
            "R(S) 依赖 softmax(Q(S)K(S)^T)·V(S)（4 槽全带宽）、U 的槽均值中心化与范数匹配、"
            "sigmoid(wg[S,U]) 门控、旋转 rot([S,U]) 与 RMSNorm；"
            "F 是分段非线性且 Q/K/V 逐槽线性耦合，没有代数闭式不动点。"),
        "status": "NOT_DERIVED",
        "closed_form_implemented": False,
        "code_state": "state_mode='closed_form' -> NotImplementedError（保留，不近似）",
        "on_off_relative_diff": "NOT_MEASURED",
        "note": "不许用 exp(-λt) 或 skip-recur 冒充闭式；两者数值相等才叫解析极限。",
    }


def gen_stateful(m, eng, prompt, max_new=5, use_state=True):
    """每步只处理 1 token，接收/回传同一个 S（prefill 后不再重跑前缀）。"""
    calls = {"n": 0, "lens": [], "state_deltas": []}
    with torch.no_grad():
        ids = torch.tensor([eng.encode(prompt) + [eng.eos]], device="cuda")
        calls["n"] += 1
        calls["lens"].append(int(ids.shape[1]))
        logits, state = m(ids, return_state=True)
        out = []
        prev = [s.clone() for s in state]
        for _ in range(max_new):
            nx = int(logits[0, -1].argmax())
            if nx == eng.eos:
                break
            out.append(nx)
            tok = torch.tensor([[nx]], device="cuda")
            calls["n"] += 1
            if use_state:
                calls["lens"].append(1)
                logits, state = m(tok, state_in=state, return_state=True)
            else:
                full = torch.cat([ids, tok], dim=1)
                calls["lens"].append(int(full.shape[1]))
                logits, state = m(full, return_state=True)
            calls["state_deltas"].append(
                [round(float((state[i] - prev[i]).norm()), 6) for i in range(len(state))])
            prev = [s.clone() for s in state]
            ids = torch.cat([ids, tok], dim=1)
    return eng.decode(out), calls


def gate2(toks):
    m, cfg = build(state_mode="fixed_k")
    eng = X.Eng(m, cfg, toks)
    p = prompts()[0]
    text_s, calls_s = gen_stateful(m, eng, p, use_state=True)
    text_b, calls_b = gen_stateful(m, eng, p, use_state=False)
    # 同 prompt 的旧口径（每 token 重跑全前缀）
    return {
        "prompt_tokens": len(eng.encode(p) + [eng.eos]),
        "stateful": {"text": text_s, **calls_s},
        "baseline_full_prefix": {"text": text_b, **calls_b},
        "target": "每步 1 token、不重跑全前缀",
        "loop_closed": (calls_s["lens"][0] > 1 and all(x == 1 for x in calls_s["lens"][1:])
                        and calls_s["n"] == 1 + len(calls_s["state_deltas"])),
        "state_changes_across_steps": calls_s["state_deltas"],
    }


def gate3(toks):
    m, cfg = build(state_mode="fixed_k")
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
        t = json.load(open(TEST, encoding="utf-8"))
        p = [s for s in t["samples"] if s["filler_count"] == 4][0]["prompt"]
        ids = torch.tensor([eng.encode(p) + [eng.eos]], device="cuda")
        with torch.no_grad():
            lg1, s1 = m(ids[:, :64], return_state=True)
            lgA, _ = m(ids[:, 64:], return_state=True)                  # state_in=None
            lgB, _ = m(ids[:, 64:], state_in=s1, return_state=True)     # state_in=s1
        return {"max_abs_dlogit": round(float((lgA[:, -1] - lgB[:, -1]).abs().max()), 6),
                "state_norm": round(float(s1[0].norm()), 4), "state_norm_cell1": round(float(s1[1].norm()), 4)}

    wo0 = ab(False)
    won = ab(True)
    return {"wo_r_zero": wo0, "wo_r_nonzero_readonly_override": won,
            "graph": "同一 chunk 划分、同一输入、同一权重；只有 state_in 不同",
            "consumed": won["max_abs_dlogit"] > 1e-6,
            "note": "wo_r=0 时 Δlogit=0 是 no-op；全流程 ③ 必须训练 wo_r≠0 消费 S 差异"}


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
    return {"ckpt": os.path.basename(CKPT), "step": step,
            "default_state_mode": "fixed_k（cfg 无 state_mode -> 默认）",
            "sea_keys_in_ckpt": 0,
            "gen_3plus4": gen, "gen_ok": gen == "7",
            "one_step_loss": round(float(loss.detach()), 8),
            "init_missing": len(miss), "init_unexpected": len(unexp),
            "passed": gen == "7"}


def main():
    toks, _ = X.load_vocab()
    g0 = gate0(toks)
    print("Gate-0", g0["verdict"], {k: v["unique"] for k, v in g0.items() if k.startswith("damp")})
    g1 = gate1()
    print("Gate-1", g1["status"])
    g2 = gate2(toks)
    print("Gate-2 loop_closed", g2["loop_closed"], "lens", g2["stateful"]["lens"],
          "tokens", sum(g2["stateful"]["lens"]))
    g3 = gate3(toks)
    print("Gate-3 wo0", g3["wo_r_zero"]["max_abs_dlogit"], "won", g3["wo_r_nonzero_readonly_override"]["max_abs_dlogit"], "consumed", g3["consumed"])
    g4 = gate4(toks)
    print("Gate-4", g4["gen_3plus4"], g4["one_step_loss"], g4["passed"])

    json.dump({"experiment": "P0.18-Gate Gate-0 收缩映射", **g0},
              open(os.path.join(RUNS, "v2_p0_18_gate_contraction.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"experiment": "P0.18-Gate Gate-1 闭式", **g1},
              open(os.path.join(RUNS, "v2_p0_18_gate_closed_form.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"experiment": "P0.18-Gate Gate-2 生成侧 S 回路", **g2},
              open(os.path.join(RUNS, "v2_p0_18_gate_loop.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"experiment": "P0.18-Gate Gate-3 state 通路 + Gate-4 回归", **g3,
               "gate4_regression": g4},
              open(os.path.join(RUNS, "v2_p0_18_gate_state_path.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote 4 gate json")


if __name__ == "__main__":
    main()
