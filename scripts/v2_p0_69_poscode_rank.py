"""P0.69-C 位置码对状态秩的影响（只读，不训练）。

要回答的唯一问题：
  海流块拿到的 h 在各位置几乎同向（h_cos≈0.88 / v_cos≈0.98 / k_cos≈0.99），
  这是否就是「末位置状态秩恒为 1」的原因？
  若是，那么给 k（或 v）注入一个与位置一一对应的正交/近正交码，
  应当让 rank 随 T 增长。

四个对照臂（全部零训练，只改前向时的张量计算，不动任何权重）：
  A_down_to_ds   原样：k = W_k(h)，再投影到 ds —— 复现现状
  B_up_proj      W_k 的降维被怀疑是主因：改成在 d 维上做外积（ds=d 假想），
                 检验「低维投影 vs 内容塌缩」谁负责
  C_poscode_k    给 k 加 Hadamard 位置码（按 token 位置，T<=64）
  D_poscode_pair 给 k 加「按对」的位置码（每 4 个 token 一对，T/4 个码）
  E_poscode_v    同上但加在 v 上（分离到底是键还是值的问题）

判据：只看 rank 是否随 T 增长（T=4/8/16），不设绝对阈值。
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402

RANK_FRAC = 0.01
CKPT = os.path.join(RUNS, "v2_p0_68_armA_ckpt_05000.pt")


def hadamard(n):
    """最小 2 的幂 >= n 的 Sylvester Hadamard，返回 [M, n]（截取前 n 行）。"""
    m = 1
    while m < n:
        m *= 2
    H = torch.ones(1, 1, device=V.DEV)
    while H.shape[0] < m:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H[:n]


def cosstats(A):
    A = A.detach().float()
    A = A / A.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    C = A @ A.T
    n = C.shape[0]
    return float((C.sum() - n) / (n * (n - 1)))


def rank_of(M, frac=RANK_FRAC):
    sv = torch.linalg.svdvals(M.detach().float())
    s = sv / sv[0].clamp_min(1e-12)
    return int((s > frac).sum()), float(s[1]) if len(s) > 1 else 0.0


def get_h(model, cell, prompt):
    ids = torch.tensor([V.encode(prompt, V.STOI) + [V.EOS]], device=V.DEV)
    x = model.emb(ids)
    for l in model.layers:
        x = x + l.att(l.n1(x))
        if l.ffn is not None:
            x = x + l.ffn(l.n2(x))
        if l.sea is cell:
            return x[0].detach(), len(ids[0])
        if l.sea is not None:
            x = l.sea(x)
    raise RuntimeError("cell not found")


def a_val(cell):
    p = cell.a_vec_param()
    with torch.no_grad():
        return cell.a_of(p).reshape(-1)[0].item()


def build_M(v, k, a, T):
    """用修复后的写入公式，在给定 v/k 序列上算出末位置状态（单槽，R 用全 1）。"""
    Vout = torch.stack([torch.outer(v[t], k[t]) for t in range(T)])   # [T,ds,ds]
    idx = torch.arange(T, dtype=torch.float32, device=v.device)
    dts = (idx[:, None] - idx[None, :]).clamp(min=0)
    caus = (idx[:, None] >= idx[None, :]).float()
    Wd = (a ** dts) * caus                                            # [s,t]=a^(s-t), t<=s
    M = torch.einsum("st,tef->sef", Wd, Vout)
    return M[-1]                                                      # 末位置


def main():
    torch.manual_seed(0)
    m, cfg, step, _, _ = V.build(CKPT)
    cell = m.sea_cells[-1]
    a = a_val(cell)
    ds = cell.W_w.out_features
    d = cell.W_w.in_features

    ev = json.load(open(os.path.join(RUNS, "v2_p0_68_kv_eval.json"), encoding="utf-8"))
    S16 = ev["samples"]["16"][:20]

    print("ckpt step=%s | a=%.5f | d=%d ds=%d | write_mode=%s"
          % (step, a, d, ds, getattr(cell, "write_mode", "?")))

    # ---- 先逐位置取 h 并量上游塌缩（对齐口径，避免与旧文档读数冲突）----
    rows = []
    for s in S16:
        H, L = get_h(m, cell, s["prompt"])
        with torch.no_grad():
            W_w, W_k = cell.W_w.weight, cell.W_k.weight     # [ds,d] / [ds,d]
            hb = H[:-1]                                     # 去掉 EOS
            v = hb @ W_w.T
            k = hb @ W_k.T
        rows.append({"len": L, "T": hb.shape[0],
                     "h_cos": cosstats(hb), "v_cos": cosstats(v), "k_cos": cosstats(k),
                     "h_rank": rank_of(hb)[0], "v_rank": rank_of(v)[0], "k_rank": rank_of(k)[0]})

    def avg(key):
        return float(np.mean([r[key] for r in rows]))

    print("\n=== 1. 上游方向结构（T=16 的 prompt 部分，去 EOS，n=20）===")
    print("  h  余弦=%.4f  有效秩=%.2f  (维度 %d)" % (avg("h_cos"), avg("h_rank"), d))
    print("  v  余弦=%.4f  有效秩=%.2f  (维度 %d)" % (avg("v_cos"), avg("v_rank"), ds))
    print("  k  余弦=%.4f  有效秩=%.2f  (维度 %d)" % (avg("k_cos"), avg("k_rank"), ds))
    print("  随机 64 维期望余弦 = %.4f" % (1 / math.sqrt(ds)))

    # ---- 2. 四个对照臂：都是「拿真实 h，只换 k/v 的取法」----
    Hc = hadamard(max(64, 16))
    arms = {}

    def run_arm(name, make_kv, dim):
        out = {}
        for Tn in (4, 8, 16):
            rks, s2s, mc = [], [], []
            for s in S16:
                H, L = get_h(m, cell, s["prompt"])
                hb = H[:-1]
                # 取前 4*Tn 个 token（每对 4 token："k v；" 后面是空格，实际按 prompt 结构取）
                # 这里用「前 4*Tn 个 token」近似「前 Tn 对」
                Lp = min(4 * Tn, hb.shape[0])
                hs = hb[:Lp]
                kk, vv = make_kv(hs, Lp)
                M = build_M(vv, kk, a, Lp)
                r, s2 = rank_of(M)
                rks.append(r); s2s.append(s2)
                mc.append(cosstats(kk))
            out[str(Tn)] = {"rank_mean": round(float(np.mean(rks)), 2),
                            "sv2_over_1_mean": round(float(np.mean(s2s)), 5),
                            "k_cos_mean": round(float(np.mean(mc)), 5),
                            "n_tokens": Lp}
        arms[name] = out
        return out

    with torch.no_grad():
        Wk, Ww = cell.W_k.weight, cell.W_w.weight

        # A: 原样（W_k 投影到 ds=64）
        run_arm("A_original_ds64", lambda hs, L: (hs @ Wk.T, hs @ Ww.T), ds)

        # C: k 加 Hadamard 位置码（按 token 位置），幅度用 k 自身的范数
        def c_arm(hs, L):
            k = hs @ Wk.T
            codes = Hc[:L].to(k.dtype)
            scale = k.norm(dim=-1, keepdim=True) / math.sqrt(ds)
            return k + codes * scale, hs @ Ww.T
        run_arm("C_poscode_k_token", c_arm, ds)

        # D: k 加「按对」位置码 —— 每 4 个 token 一组（"kk vv；" 实际 token 数需确认）
        def d_arm(hs, L):
            k = hs @ Wk.T
            grp = torch.arange(L, device=k.device) // 4
            codes = Hc[grp].to(k.dtype)
            scale = k.norm(dim=-1, keepdim=True) / math.sqrt(ds)
            return k + codes * scale, hs @ Ww.T
        run_arm("D_poscode_k_pair4", d_arm, ds)

        # E: 位置码加在 v 上（分离键/值）
        def e_arm(hs, L):
            v = hs @ Ww.T
            codes = Hc[:L].to(v.dtype)
            scale = v.norm(dim=-1, keepdim=True) / math.sqrt(ds)
            return hs @ Wk.T, v + codes * scale
        run_arm("E_poscode_v_token", e_arm, ds)

        # B: 不做降维 —— 直接在 d=384 维上做外积（假想 ds=d），看是不是投影害的
        def b_arm(hs, L):
            return hs, hs
        outB = {}
        for Tn in (4, 8, 16):
            rks = []
            for s in S16:
                H, L = get_h(m, cell, s["prompt"])
                hb = H[:-1][:4 * Tn]
                M = build_M(hb, hb, a, hb.shape[0])
                rks.append(rank_of(M)[0])
            outB[str(Tn)] = {"rank_mean": round(float(np.mean(rks)), 2)}
        arms["B_no_projection_d384"] = outB

    print("\n=== 2. 对照臂：rank 是否随 T 增长（零训练，只换 k/v 取法）===")
    print("  %-24s %8s %8s %8s   %s" % ("arm", "T=4", "T=8", "T=16", "增长?"))
    for name, o in arms.items():
        vals = [o[str(t)]["rank_mean"] for t in (4, 8, 16)]
        grow = vals[2] - vals[0]
        print("  %-24s %8.2f %8.2f %8.2f   %+.2f" % (name, vals[0], vals[1], vals[2], grow))

    print("\n=== 3. 位置码后 k 的余弦（看是否真的解开了）===")
    for name in ("A_original_ds64", "C_poscode_k_token", "D_poscode_k_pair4"):
        o = arms[name]
        print("  %-24s T=4:%.4f  T=8:%.4f  T=16:%.4f"
              % (name, o["4"]["k_cos_mean"], o["8"]["k_cos_mean"], o["16"]["k_cos_mean"]))

    out = {"ckpt": os.path.basename(CKPT), "step": step,
           "a": round(a, 6), "d": d, "ds": ds,
           "upstream": {"h_cos": round(avg("h_cos"), 5), "v_cos": round(avg("v_cos"), 5),
                        "k_cos": round(avg("k_cos"), 5), "h_rank": round(avg("h_rank"), 2),
                        "v_rank": round(avg("v_rank"), 2), "k_rank": round(avg("k_rank"), 2),
                        "n": len(rows), "tokens_per_sample": [r["T"] for r in rows[:5]]},
           "arms": arms}
    p = os.path.join(RUNS, "v2_p0_69_poscode_rank.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n-> %s" % p)


if __name__ == "__main__":
    main()
