"""P0.27 扩展探针：A′（rank vs 序列长度）+ B0（键正交性）+ B（反推精度）+ C（反推成本）。

按用户修正：
  A′：固定 diff + a=0.999，扫 T∈{125,250,500,1000,2000}，报 rank(M)；
      判据改为「随 T 单调增长 且 T=2000 时 rank ≥ 16」（绝对阈值不判死增长曲线）。
  B0：键正交性 ‖G − I‖_F / ‖G‖_F（G 为键的归一化 Gram）。若不正交 → B 的结论标 INCONCLUSIVE_KEY_CORRELATION。
  B ：反推不保存 V_j，只用输入序列里的键：
        v̂_j = (M_cur @ k_j) / (a^{T-1-j} · ‖k_j‖²)，逐步把 a^{T-1-j}(R⊙v̂_j)k_jᵀ 从 M 里减掉。
      报 cosine(v̂_{T-j}, v_{T-j})，j = 5/10/20/40/80，并检查溢出。
  C ：一次正向读（M@q）vs 反推 k 步的耗时，k = 5/10/20/40/80。

不含训练。产物：runs/v2_p0_27_probe_ext.json
"""
from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time

import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402

CKPT = os.path.join(RUNS, "v2_p0_26_matrix_last.pt")
CHUNK = 50
ADD_T = "计算 %d + %d。只输出数字。"
A_FIX = 0.999
T_TARGETS = [125, 250, 500, 1000, 2000]
KS = [5, 10, 20, 40, 80]
RANK_FRAC = 0.01


def make_prompt(n_fillers, seed=7):
    rng = random.Random(seed)
    pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    anchor = pairs[rng.randrange(len(pairs))]
    fill = rng.sample([p for p in pairs if p != anchor], n_fillers)
    aq = ADD_T % anchor
    return "".join([aq] + [ADD_T % p for p in fill] + [aq]), str(anchor[0] + anchor[1])


def prompt_for_len(target):
    """锚点式长度 ≈ 34 + 17N；取最接近 target 的 N。"""
    n = max(0, round((target - 34) / 17.0))
    return make_prompt(n)


def build(mode):
    ov = {"affine_state": True, "persist_state": True, "state_mode": "closed_form",
          "causal_write": True, "a_param": "logit", "chunk_len": CHUNK,
          "matrix_sea": True, "write_mode": mode}
    m, cfg, _, _, _ = V.build(CKPT, overrides=ov)
    lg = math.log(A_FIX / (1 - A_FIX))
    with torch.no_grad():
        for c in m.sea_cells:
            c.a_vec_param().fill_(lg)
    return m


def run_forward(m, prompt, collect=True):
    """逐 chunk 前向，收集每 chunk 的 hseq（W_w 输入）、末态 M，并计时。"""
    cell = m.sea_cells[0]
    bag = []
    h = cell.W_w.register_forward_hook(
        lambda mod, inp, out: bag.append(inp[0].detach()))
    ids = torch.tensor([V.encode(prompt, V.STOI) + [2]], device=V.DEV)
    t0 = time.time()
    st = None
    with torch.no_grad():
        for s0 in range(0, ids.shape[1], CHUNK):
            _, st = m(ids[:, s0:s0 + CHUNK], None, state_in=st, return_state=True)
    dt = time.time() - t0
    h.remove()
    return {"M": st[0][0].float().cpu(), "hseqs": [b[0].detach() for b in bag],
            "T": ids.shape[1], "fwd_s": dt}


def write_seqs(m, hseqs):
    """由 hseq 还原真实写入：v_s, k_s（按 chunk 拼成 [T,ds]）。"""
    cell = m.sea_cells[0]
    with torch.no_grad():
        v = torch.cat([cell.W_w(h) for h in hseqs], dim=0).cpu()
        k = torch.cat([cell.W_k(h) for h in hseqs], dim=0).cpu()
    return v, k


def rank_and_key(mode_res):
    M = mode_res["M"]
    ranks, s21 = [], []
    for i in range(M.shape[0]):
        sv = torch.linalg.svdvals(M[i])
        sn = sv / (sv[0] + 1e-12)
        ranks.append(int((sn > RANK_FRAC).sum()))
        s21.append(float(sn[1]) if len(sn) > 1 else 0.0)
    return ranks, s21


def key_orthogonality(k):
    Kn = k / (k.norm(dim=1, keepdim=True) + 1e-12)
    G = Kn @ Kn.T
    I = torch.eye(G.shape[0])
    return float((G - I).norm() / (G.norm() + 1e-12))


def reverse_recover(m, M, ks, a, k_steps, ks_meta):
    """不存 V_j：用输入侧的键 k_j 逐个解出 v_j 并从 M 里减掉。返回 cos 与溢出。"""
    cell = m.sea_cells[0]
    n_slot = M.shape[0]
    T = ks.shape[0]
    R = cell.R.cpu().float()
    cos, mx = [], 0.0
    with torch.no_grad():
        Mcur = M.clone()
        for j in range(T - 1, max(T - 1 - k_steps, -1), -1):
            kj = ks[j]
            denom = (a ** (T - 1 - j)) * (kj @ kj) + 1e-12
            for i in range(n_slot):
                est = (Mcur[i] @ kj) / denom          # ≈ R_i ⊙ v_j
                vhat = est * R[i]                     # R 自逆
                mx = max(mx, float(est.abs().max()))
                true_v = ks_meta["v"][j].float()
                c = float(torch.dot(vhat, true_v) /
                          ((vhat.norm() * true_v.norm()) + 1e-12))
                cos.append((j, i, c))
                Mcur[i] = Mcur[i] - (a ** (T - 1 - j)) * torch.outer(vhat * R[i], kj)
    # 按「距末尾 j 步」聚合
    by_lag = {}
    for j, i, c in cos:
        lag = T - 1 - j
        by_lag.setdefault(lag, []).append(c)
    return by_lag, mx


def main():
    out = {"experiment": "P0.27 扩展探针 A′/B0/B/C", "ckpt": os.path.basename(CKPT),
           "a_fixed": A_FIX, "chunk": CHUNK, "A_prime": {}, "B0": {}, "B": {}, "C": {},
           "KS": KS, "T_targets": T_TARGETS}

    # ---------- A′：diff 扫 T；另加 inst/mean 在 T=2000 的对照 ----------
    m = build("diff")
    rows = []
    for T_target in T_TARGETS:
        prompt, gold = prompt_for_len(T_target)
        r = run_forward(m, prompt)
        v, k = write_seqs(m, r["hseqs"])
        ranks, s21 = rank_and_keys = rank_and_key(r)
        rows.append({"T_target": T_target, "T_actual": r["T"],
                     "rank_mean": round(statistics.mean(ranks), 2),
                     "rank_max": int(max(ranks)),
                     "sigma2_over_1": round(statistics.mean(s21), 4),
                     "fwd_ms": round(r["fwd_s"] * 1000, 1),
                     "key_ortho": round(key_orthogonality(k), 4),
                     "T_emit": len(r["hseqs"])})
        print("diff T=%4d rank=%.2f/%d s2/s1=%.3f key_ortho=%.4f fwd=%.0fms" % (
            rows[-1]["T_actual"], rows[-1]["rank_mean"], rows[-1]["rank_max"],
            rows[-1]["sigma2_over_1"], rows[-1]["key_ortho"], rows[-1]["fwd_ms"]), flush=True)
        if T_target == T_TARGETS[-1]:
            last = (r, v, k)
    out["A_prime"]["diff_a0999"] = rows
    mono = all(rows[i + 1]["rank_mean"] >= rows[i]["rank_mean"] for i in range(len(rows) - 1))
    out["A_prime"]["monotone"] = bool(mono)
    out["A_prime"]["rank_at_T2000"] = rows[-1]["rank_mean"]
    out["A_prime"]["pass"] = bool(mono and rows[-1]["rank_mean"] >= 16)
    del m
    torch.cuda.empty_cache()

    for mode in ("inst", "mean"):
        mm = build(mode)
        prompt, _ = prompt_for_len(T_TARGETS[-1])
        r = run_forward(mm, prompt)
        v, k = write_seqs(mm, r["hseqs"])
        ranks, s21 = rank_and_key(r)
        out["A_prime"]["%s_a0999_T2000" % mode] = {
            "T_actual": r["T"], "rank_mean": round(statistics.mean(ranks), 2),
            "rank_max": int(max(ranks)),
            "sigma2_over_1": round(statistics.mean(s21), 4),
            "key_ortho": round(key_orthogonality(k), 4)}
        print("%-5s T=%d rank=%.2f/%d key_ortho=%.4f" % (
            mode, r["T"], statistics.mean(ranks), max(ranks),
            key_orthogonality(k)), flush=True)
        del mm
        torch.cuda.empty_cache()

    # ---------- B0 / B / C：用 diff + a=0.999 的 T=2000 末态 ----------
    r, v, k = last
    out["B0"] = {"mode": "diff", "T": r["T"],
                 "key_ortho": round(key_orthogonality(k), 4),
                 "rule": "若不正交 → B 的结论标 INCONCLUSIVE_KEY_CORRELATION"}
    ks_meta = {"v": [v[i] for i in range(v.shape[0])]}
    m = build("diff")
    cell = m.sea_cells[0]
    q = cell.wq_r(torch.zeros(1, 1, 384, device=V.DEV)).detach().cpu()[0, 0]

    # C：正向读一次
    t0 = time.time()
    for _ in range(20):
        _ = torch.einsum("nsu,u->ns", r["M"], q)
    fwd_ms = (time.time() - t0) / 20 * 1000
    out["C"]["forward_read_ms"] = round(fwd_ms, 3)

    # B + C：逐 k 反推
    by_lag_all = {}
    for k_steps in KS:
        t0 = time.time()
        by_lag, mx = reverse_recover(m, r["M"], k, A_FIX, k_steps, ks_meta)
        dt = (time.time() - t0) * 1000
        rec = {}
        for lag, cs in sorted(by_lag.items()):
            rec[str(lag)] = round(statistics.mean(cs), 4)
        out["B"]["k=%d" % k_steps] = {"cos_by_lag": rec,
                                      "worst_cos": round(min(rec.values()), 4),
                                      "overflow_max_abs": round(mx, 3)}
        out["C"]["reverse_k%d_ms" % k_steps] = round(dt, 2)
        out["C"]["reverse_k%d_ratio" % k_steps] = round(dt / max(fwd_ms, 1e-9), 2)
        print("k=%3d reverse %.1fms (%.0fx) worst_cos=%.3f max|.|=%.2f" % (
            k_steps, dt, dt / max(fwd_ms, 1e-9), min(rec.values()), mx), flush=True)

    # k=40 的余弦要从覆盖到 lag 40 的那次反推里取（k=80 的 lag40）
    k40 = out["B"].get("k=80", {}).get("cos_by_lag", {}).get("40")
    out["B"]["gate"] = {"k40_cos": k40,
                        "pass": bool(k40 is not None and k40 >= 0.85),
                        "key_ortho": out["B0"]["key_ortho"],
                        "verdict": ("REVERSE_OK" if (k40 or 0) >= 0.85
                                    else ("INCONCLUSIVE_KEY_CORRELATION"
                                          if out["B0"]["key_ortho"] > 0.5
                                          else "REVERSE_FAILS"))}
    json.dump(out, open(os.path.join(RUNS, "v2_p0_27_probe_ext.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"A_prime_pass": out["A_prime"]["pass"],
                      "rank_at_T2000": out["A_prime"]["rank_at_T2000"],
                      "B0_key_ortho": out["B0"]["key_ortho"],
                      "B_gate": out["B"]["gate"],
                      "C_forward_ms": out["C"]["forward_read_ms"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
