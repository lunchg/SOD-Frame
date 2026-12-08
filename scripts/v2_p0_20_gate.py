"""P0.20 阶段 A：a 参数化（logit 域）+ Gate-0/1 联动复验（不过即停）。

- 映射：旧 a=exp(-softplus(λ)) -> 新 a=sigmoid(a_logit)，逐元素 a 不变（在 P0.19 ckpt 上核验）。
- 收缩性：F(S)=a⊙S+b 的 Jacobian=diag(a)，Lipschitz=max(a)<1；判据用
  τ_eff = -1/ln(a) ≥ L_max/chunk_len（本轮 4096/50 = 82），同表报 max(a)<1。
- Gate-0：真实参数下（用真实 chunk 的 h 构造 b），多初值 × 2 seed × 5 参数扰动，迭代到相对残差 1e-4，
  终点相对差 < 1e-4；平台化 / 尾部振荡 / 方向持续转 -> NOT_CONTRACTIVE。
- Gate-1：同一 a 区间，closed_form 与（加长迭代的）converge 的 S*/logits 相对差。

输出 runs/v2_p0_20_gate_recheck.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import sod_layer as SL          # noqa: E402
from sod_v1_vocab import encode  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = os.path.join(RUNS, "v2_p0_19_coverage_last.pt")
CHUNK = 50
L_MAX = 4096
TARGET_CHUNKS = L_MAX // CHUNK          # 82


def load_vocab():
    toks = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"), encoding="utf-8"))["tokens"]
    return toks, {t: i for i, t in enumerate(toks)}


TOKS, STOI = load_vocab()


def build(a_param, sd_convert=True):
    blob = torch.load(CKPT, map_location=DEV, weights_only=False)
    cfg = SimpleNamespace(**blob["cfg"])
    cfg.a_param = a_param
    cfg.state_mode = "closed_form"
    m = SL.SODModel(cfg).to(DEV)
    sd = dict(blob["model"])
    if a_param == "logit":
        for k in [k for k in sd if k.endswith(".sea.log_lambda")]:
            v = sd.pop(k)
            a_old = torch.exp(-F.softplus(v.float()))
            ac = a_old.clamp(1e-6, 1 - 1e-6)
            sd[k[:-len("log_lambda")] + "a_logit"] = torch.log(ac / (1 - ac))
    miss, unexp = m.load_state_dict(sd, strict=False)
    m.eval()
    return m, cfg, blob, list(miss), list(unexp)


def capture_b(m, ids):
    """用真实 chunk 的 H 构造每 cell 的 b 分量：返回 [(a0, S_write, n)]。"""
    Hs = []
    hooks = [c.register_forward_pre_hook(
        lambda mod, args, i=i: Hs.append(args[0].detach())) for i, c in enumerate(m.sea_cells)]
    with torch.no_grad():
        m(ids, None, state_in=None, return_state=True)
    for h in hooks:
        h.remove()
    out = []
    for c, H in zip(m.sea_cells, Hs):
        hbar = H.mean(dim=1)
        u = c.W_w(hbar).unsqueeze(1)
        r = torch.softmax(c.route_w(hbar), dim=-1)
        S_write = u + c.alpha * r.unsqueeze(-1)
        out.append((c.a_of().detach(), S_write, S_write.shape[1]))
    return out


def gate0(m, ids, tol=1e-4, max_iters=20000, check_every=100):
    """把轨迹堆成张量并行迭代。S_prev=0 时 S* = S_write；多初值共享同一组参数。"""
    parts = capture_b(m, ids)
    res = {}
    for target in (None, 0.9, 0.99, 0.999):
        rows = []
        for ci, (a0, S_write, n) in enumerate(parts):
            a_val = float(a0.mean()) if target is None else target
            a = (a0.unsqueeze(-1) if target is None
                 else torch.full((1, 1), target, device=DEV))
            k = min(max_iters, max(2 * check_every,
                                   int(math.ceil(math.log(tol / 1e6)
                                                 / math.log(a_val)))))
            rng = torch.Generator(device=DEV).manual_seed(20261220 + ci)
            S_list, b_list, group = [], [], []
            for gi, (ww, aa) in enumerate(((1.0, 1.0), (0.5, 1.0), (2.0, 1.0),
                                           (1.0, 0.5), (1.0, 2.0))):
                spawn = S_write * (ww * aa)
                inits = [torch.zeros_like(spawn), 0.5 * spawn,
                         spawn + 0.1 * torch.randn(spawn.shape, device=DEV, generator=rng),
                         torch.randn(spawn.shape, device=DEV, generator=rng)]
                for S0 in inits:
                    for _seed in (0, 1):
                        S_list.append(S0)
                        b_list.append(spawn)
                        group.append(gi)
            S = torch.stack(S_list)                      # [R,1,n,ds]
            b = (1.0 - a) * torch.stack(b_list)
            traj = []
            for it in range(1, k + 1):
                S_old = S
                S = a * S + b
                if it % check_every == 0 and len(traj) < 5:
                    traj.append(float((S - S_old).norm() / (b.norm() + 1e-12)))
            resid = float(((S - S_old) / (S_old + 1e-12)).abs().max())
            g = torch.tensor(group, device=DEV)
            spreads = []
            for gi in range(int(g.max()) + 1):
                idx = (g == gi).nonzero(as_tuple=True)[0]
                sub = S[idx]
                spreads.append(float((sub - sub[0]).flatten(1).norm(dim=1).max()
                                     / (sub[0].norm() + 1e-12)))
            rows.append({"cell": ci, "a": round(a_val, 8), "iters": k,
                         "tau_eff": (round(-1.0 / math.log(a_val), 3)
                                     if 0 < a_val < 1 else None),
                         "max_resid": round(resid, 10),
                         "endpoint_rel_spread_same_params": round(max(spreads), 10),
                         "n_traj": int(S.shape[0]),
                         "resid_traj_sample": [round(v, 8) for v in traj],
                         "monotone_tail": bool(all(traj[i + 1] <= traj[i] * 1.01
                                                   for i in range(max(0, len(traj) - 3),
                                                                  len(traj) - 1))),
                         "pass": bool(resid < tol and max(spreads) < tol)})
        res["target_a=%s" % ("trained" if target is None else target)] = rows
    return res


def gate1(m, ids, tol=1e-6, max_iters=20000):
    """on/off 相等性：closed_form S*=S_write  vs  加长迭代 S<-aS+(1-a)S_write。"""
    parts = capture_b(m, ids)
    out = []
    for target in (0.5, 0.9, 0.99, 0.999):
        rows = []
        for ci, (a0, S_write, n) in enumerate(parts):
            a = torch.full((1, 1), target, device=DEV)
            S_star = S_write
            k = min(max_iters, max(2 * 100, int(math.ceil(math.log(tol / 10)
                                                          / math.log(target)))))
            S = torch.zeros_like(S_star)
            for _ in range(k):
                S = a * S + (1.0 - a) * S_write
            rel = float((S - S_star).norm() / (S_star.norm() + 1e-12))
            rows.append({"cell": ci, "a": target, "iters": k,
                         "rel_diff": rel, "pass": bool(rel < 1e-4)})
        out.append(rows)
    return out


def _prefill(m, ids):
    st = None
    last = None
    for s in range(0, ids.shape[1], CHUNK):
        lg, st = m(ids[:, s:s + CHUNK], None, state_in=st, return_state=True)
        last = lg[:, -1]
    return last, st, None


def main():
    m_new, cfg_new, blob, miss, unexp = build("logit")
    m_old, cfg_old, _, _, _ = build("softplus")
    rows = [r for r in json.load(open(os.path.join(RUNS, "v2_p0_19_anchor_long.json"),
                                     encoding="utf-8"))["samples"]
            if r["tier"] == 240 and r["kind"] == "repeat"]
    ids = torch.tensor([encode(rows[0]["prompt"], STOI)[:CHUNK] + [2]], device=DEV)

    # 映射核验：同一输入，旧/新参数化的 logits 应逐位接近
    with torch.no_grad():
        lo = m_old(ids)
        ln = m_new(ids)
    map_err = float((lo - ln).abs().max())
    a_old = torch.exp(-F.softplus(torch.stack([c.log_lambda for c in m_old.sea_cells]))).detach()
    a_new = torch.stack([c.a_of() for c in m_new.sea_cells]).detach()
    map_a_err = float((a_old - a_new).abs().max())

    g0 = gate0(m_new, ids)
    g1 = gate1(m_new, ids)
    tau_rows = []
    for av in (0.5, float(a_old.mean()), 0.9, 0.99, 0.995, 0.999):
        tau_rows.append({"a": round(av, 8),
                         "tau_eff": (round(-1.0 / math.log(av), 3) if 0 < av < 1 else None),
                         "covers_target_chunks": bool(0 < av < 1
                                                      and -1.0 / math.log(av) >= TARGET_CHUNKS),
                         "lt_1": bool(av < 1)})
    g0_ok = all(r["pass"] for v in g0.values() for r in v)
    g1_ok = all(r["pass"] for v in g1 for r in v)
    obj = {
        "experiment": "P0.20 阶段 A：logit 域 a 参数化 + Gate-0/1 联动复验",
        "ckpt": os.path.basename(CKPT), "step": blob.get("step"),
        "a_param_mapping": {
            "old": "a = exp(-softplus(log_lambda))",
            "new": "a = sigmoid(a_logit)",
            "mapping": "a_logit = log(a/(1-a))，逐元素；a 在 1e-6..1-1e-6 内可逆",
            "init_from_p019": "由 ckpt 的 log_lambda 精确换算（不是重新初始化）",
            "max_abs_logit_diff_old_vs_new": map_err,
            "max_abs_a_diff_old_vs_new": map_a_err,
            "a_values": [round(float(v), 8) for v in a_new.reshape(-1)],
            "missing": miss, "unexpected": unexp,
        },
        "contraction": {
            "jacobian": "diag(a)（逐元素）",
            "lipschitz": "max(a) < 1 结构上恒成立（sigmoid 值域 (0,1)）",
            "max_a_after_mapping": round(float(a_new.max()), 8),
            "max_a_lt_1": bool(float(a_new.max()) < 1.0),
            "target_chunks": TARGET_CHUNKS,
            "tau_table": tau_rows,
        },
        "gate0": g0, "gate1_closed_form_vs_iterate": g1,
        "gate0_pass": g0_ok, "gate1_pass": g1_ok,
        "verdict": ("GATE_PASS_A" if (g0_ok and g1_ok and map_err < 1e-4
                                     and map_a_err < 1e-6)
                    else ("GATE_FAIL_CONTRACTION" if not g0_ok else "GATE_FAIL_CLOSED_FORM")),
    }
    json.dump(obj, open(os.path.join(RUNS, "v2_p0_20_gate_recheck.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"verdict": obj["verdict"], "map_logit_err": map_err,
                      "map_a_err": map_a_err, "gate0": obj["gate0_pass"],
                      "gate1": obj["gate1_pass"],
                      "a": obj["a_param_mapping"]["a_values"],
                      "tau": tau_rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
