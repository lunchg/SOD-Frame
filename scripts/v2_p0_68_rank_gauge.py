"""P0.68 量具自检（只读，不训练）：matrix_rank 判据能否分辨已知秩？

问题：P0.26/P0.68 的探针一直报 matrix_rank_mean = 1.0。要先确认这是
「状态确实秩 1」还是「量具坏了 / 被 round 成 0」。

量具定义（严格照抄 scripts/p5d3c10_run.py L202-216）：
  - 取 model.sea_cells[0]._saved["states"][-1][0]  → 单槽 ds×ds（ds=64）
  - 对每个样本做 SVD，svn = sv / (sv[0] + 1e-12)
  - rank = count(svn > RANK_FRAC)，RANK_FRAC = 0.01
  - 对 batch 取均值，最后 round(., 2)

本脚本两部分：
  Part 1  合成已知秩矩阵 A[64,r]·B[r,64]，r = 1,2,4,8,16，逐个量「测得秩 vs 真值」。
          另加一组「因子近乎共线」的变体（模拟真实 h 都带一个巨大公共分量），
          用来区分「量具坏」与「真实状态确实低秩」。
  Part 2  取真实 ckpt 的状态矩阵，报 sv 前 8 项的原始值（不做 round），
          并给出 rank 对阈值的敏感度（1e-1 .. 1e-9）。

用法：
  py -3.11 scripts\\v2_p0_68_rank_gauge.py --ckpt runs\\v2_p0_68_armA_ckpt_05000.pt
产物： runs/v2_p0_68_rank_gauge.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

RUNS = r"D:\SeaCoT\runs"
SCRIPTS = r"D:\SeaCoT\scripts"
sys.path.insert(0, SCRIPTS)

RANK_FRAC = 0.01   # 与 p5d3c10_run.py:48 一致


def measured_rank(M, frac=RANK_FRAC):
    """与探针同一个判据：单矩阵 SVD，sv/sv[0] > frac 的个数。"""
    sv = np.linalg.svd(M, compute_uv=False)
    if sv.size == 0 or sv[0] <= 0:
        return 0, sv
    return int(((sv / (sv[0] + 1e-12)) > frac).sum()), sv


def part1_synthetic():
    out = {"criterion": {"RANK_FRAC": RANK_FRAC, "per_slot_svd": True,
                         "normalize_by": "sv[0]", "mean_over_batch": True,
                         "round_digits": 2},
           "cases": {}}

    # --- 1a 独立高斯因子（满秩、非共线） ---
    indep = {}
    for r in (1, 2, 4, 8, 16):
        ranks, s2 = [], []
        for seed in range(5):
            rng = np.random.default_rng(1000 + seed)
            A = rng.standard_normal((64, r))
            B = rng.standard_normal((r, 64))
            M = A @ B
            rk, sv = measured_rank(M)
            ranks.append(rk)
            s2.append(float(sv[1] / sv[0]) if len(sv) > 1 else 0.0)
        indep[str(r)] = {"true_rank": r,
                         "measured_rank_list": ranks,
                         "measured_rank_mean": round(float(np.mean(ranks)), 2),
                         "sv2_over_sv1_mean": round(float(np.mean(s2)), 6),
                         "quantifies_true_rank": bool(np.mean(ranks) == r)}
    out["cases"]["gauss_independent"] = indep

    # --- 1b 因子共线（每个因子 = 公共方向 + 小扰动），模拟真实 h ---
    for eps, name in ((0.3, "collinear_eps0.3"), (0.1, "collinear_eps0.1"),
                      (0.03, "collinear_eps0.03")):
        block = {}
        for r in (1, 2, 4, 8, 16):
            ranks, s2 = [], []
            for seed in range(5):
                rng = np.random.default_rng(2000 + seed)
                u = rng.standard_normal(64)
                u /= np.linalg.norm(u)
                # r 个「几乎同向」的归一化向量
                Af = np.stack([u + eps * rng.standard_normal(64) / np.sqrt(64)
                               for _ in range(r)], axis=1)
                Af /= np.linalg.norm(Af, axis=0, keepdims=True)
                Bf = rng.standard_normal((r, 64))
                M = (Af * 1.0) @ Bf
                rk, sv = measured_rank(M)
                ranks.append(rk)
                s2.append(float(sv[1] / sv[0]) if len(sv) > 1 else 0.0)
            block[str(r)] = {"true_rank": r, "measured_rank_list": ranks,
                             "measured_rank_mean": round(float(np.mean(ranks)), 2),
                             "sv2_over_sv1_mean": round(float(np.mean(s2)), 6)}
        out["cases"][name] = block

    # --- 1c 量级检查：把满秩矩阵缩小 1e-3 / 1e-6，看是否影响判据（应当无影响） ---
    scale = {}
    rng = np.random.default_rng(7)
    M0 = rng.standard_normal((64, 4)) @ rng.standard_normal((4, 64))
    for s in (1.0, 1e-3, 1e-6):
        rk, sv = measured_rank(M0 * s)
        scale[str(s)] = {"measured_rank": rk,
                         "sv0": float(sv[0]), "sv1_over_sv0": float(sv[1] / sv[0])}
    out["cases"]["scale_invariance"] = scale

    out["verdict"] = ("量具可分辨已知秩" if all(
        v["quantifies_true_rank"] for v in indep.values())
        else "量具不可用：对已知秩矩阵报错")
    return out


def part2_real(ckpt, n_samples=8):
    import torch
    import v2_p0_19_eval as V
    import sod_layer as SL
    from types import SimpleNamespace

    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = SimpleNamespace(**blob["cfg"])
    m = SL.SODModel(cfg)
    miss, unexp = m.load_state_dict(blob["model"], strict=False)
    m.eval()

    ev = json.load(open(os.path.join(RUNS, "v2_p0_68_kv_eval.json"), encoding="utf-8"))
    sub = ev["samples"]["16"][:n_samples]

    rows = []
    for s in sub:
        ids = torch.tensor([V.encode(s["prompt"], V.STOI) + V.encode(s["answer"], V.STOI)])
        with torch.no_grad():
            m(ids, None)
        cell = m.sea_cells[0]
        st = cell._saved["states"]
        n_states = len(st)
        S_last = st[-1]
        S_last_np = S_last.detach().float().cpu().numpy()
        raw_shape = list(S_last_np.shape)
        n_slots = S_last_np.shape[0]
        # 探针只看 slot 0；这里把每个槽都量一遍
        slots = []
        for k in range(n_slots):
            M = S_last_np[k]
            # 状态可能是 [n_slots, B, ds, ds]；只取首个样本，压成 ds×ds
            while M.ndim > 2:
                M = M[0]
            sv = np.linalg.svd(M, compute_uv=False)
            slots.append({
                "slot": k,
                "sv_top8_raw": [float(x) for x in sv[:8]],
                "sv2_over_sv1_raw": float(sv[1] / sv[0]) if len(sv) > 1 else 0.0,
                "sv3_over_sv1_raw": float(sv[2] / sv[0]) if len(sv) > 2 else 0.0,
                "fro_norm": float(np.linalg.norm(M)),
                "rank_by_threshold": {("%.0e" % t): int((sv / sv[0] > t).sum())
                                      for t in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6,
                                                1e-7, 1e-8, 1e-9)},
            })
        rows.append({"n_states_in_list": n_states,
                     "states_last_shape": raw_shape,
                     "dead_reading_note": ("states 只有 1 个元素 → 探针的 S0/S8/K_rel/slot_cos "
                                           "在本分支上全部失效（同一张量）")
                     if n_states == 1 else "states 有多个元素",
                     "n_slots": n_slots, "slots": slots})

    agg = {}
    if rows:
        s0 = rows[0]["slots"][0]
        agg["probe_slot0_rank_mean_by_1pct"] = round(float(np.mean([
            r["slots"][0]["rank_by_threshold"]["1e-02"] for r in rows])), 2)
        agg["probe_slot0_sv2_over_sv1_mean_raw"] = float(np.mean([
            r["slots"][0]["sv2_over_sv1_raw"] for r in rows]))
        agg["probe_slot0_sv_top8_first_sample_raw"] = s0["sv_top8_raw"]

    return {"ckpt": os.path.basename(ckpt),
            "step": blob.get("step"),
            "ds": int(getattr(cfg, "d_state", 64)),
            "cfg_keys_subset": {k: getattr(cfg, k, None) for k in
                                ("matrix_sea", "write_mode", "d_state", "chunk_len",
                                 "state_mode", "persist_state")},
            "load_state_dict_missing": len(miss), "unexpected": len(unexp),
            "n_samples": len(rows), "samples": rows, "aggregate": agg}


def part3_write_directions(ckpt, n_samples=4):
    """追一步：秩 1 是量具/数值问题，还是「写入内容在所有位置同向」？

    矩阵海 causal_write 分支每个 token 写入外积 v_t ⊗ k_t（sod_layer.py L596-624），
    理论上 Σ_s a^{t-s} v_s k_s^T 的秩可以到 T。若实测秩 1，最可能的原因是
    chunk 内 h 近乎不变 → 所有 v_t/k_t 同向 → 外积全同向 → Σ 后仍是秩 1。
    这里只读地量一下 v_t、k_t 的跨位置余弦。
    """
    import torch
    import v2_p0_19_eval as V
    import sod_layer as SL
    from types import SimpleNamespace

    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = SimpleNamespace(**blob["cfg"])
    m = SL.SODModel(cfg)
    m.load_state_dict(blob["model"], strict=False)
    m.eval()

    ev = json.load(open(os.path.join(RUNS, "v2_p0_68_kv_eval.json"), encoding="utf-8"))
    out = {"ckpt": os.path.basename(ckpt), "step": blob.get("step"), "samples": []}
    for s in ev["samples"]["16"][:n_samples]:
        cell = m.sea_cells[0]
        rec = []
        h = cell.W_w.register_forward_hook(
            lambda mod, inp, o: rec.append(inp[0].detach().float().clone()))
        ids = torch.tensor([V.encode(s["prompt"], V.STOI) + V.encode(s["answer"], V.STOI)])
        with torch.no_grad():
            m(ids, None)
        h.remove()
        if not rec:
            continue
        hseq = rec[0][0]                        # [T,d]
        with torch.no_grad():
            v = cell.W_w(hseq)                  # [T,ds]
            k = cell.W_k(hseq)
        vn = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        kn = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        Cv = (vn @ vn.T).cpu().numpy()
        Ck = (kn @ kn.T).cpu().numpy()
        n = Cv.shape[0]
        iu = np.triu_indices(n, 1)
        # h 本身的跨位置余弦（是否整体塌缩）
        hn = hseq / hseq.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        Ch = (hn @ hn.T).cpu().numpy()
        out["samples"].append({
            "T_tokens": int(n),
            "h_pairwise_cos_mean": round(float(Ch[iu].mean()), 6),
            "v_pairwise_cos_mean": round(float(Cv[iu].mean()), 6),
            "k_pairwise_cos_mean": round(float(Ck[iu].mean()), 6),
            "v_cos_min": round(float(Cv[iu].min()), 6),
            "k_cos_min": round(float(Ck[iu].min()), 6),
            "v_norm_mean": round(float(v.norm(dim=-1).mean()), 4),
            "h_cos_note": "h 的跨位置余弦接近 1 = chunk 内 h 塌缩 → 外积同向 → 状态秩 1",
        })
    if out["samples"]:
        out["aggregate"] = {
            "h_pairwise_cos_mean": round(float(np.mean([r["h_pairwise_cos_mean"] for r in out["samples"]])), 6),
            "v_pairwise_cos_mean": round(float(np.mean([r["v_pairwise_cos_mean"] for r in out["samples"]])), 6),
            "k_pairwise_cos_mean": round(float(np.mean([r["k_pairwise_cos_mean"] for r in out["samples"]])), 6),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="真实 ckpt（省略则只跑 Part 1）")
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(RUNS, "v2_p0_68_rank_gauge.json"))
    a = ap.parse_args()

    out = {"experiment": "P0.68 量具自检：matrix_rank 判据的分辨力",
           "part1_synthetic": part1_synthetic()}
    print("[part1]", json.dumps(out["part1_synthetic"]["verdict"], ensure_ascii=False))
    for name, block in out["part1_synthetic"]["cases"].items():
        line = "  %-18s " % name + " ".join(
            "r%s->%s" % (k, v.get("measured_rank_mean", v.get("measured_rank")))
            for k, v in block.items())
        print(line)

    if a.ckpt:
        if not os.path.exists(a.ckpt):
            raise SystemExit("ckpt 不存在: %s" % a.ckpt)
        out["part2_real"] = part2_real(a.ckpt, a.n_samples)
        ag = out["part2_real"]["aggregate"]
        print("[part2] %s step=%s n_states=%s n_slots=%s" % (
            out["part2_real"]["ckpt"], out["part2_real"]["step"],
            out["part2_real"]["samples"][0]["n_states_in_list"] if
            out["part2_real"]["samples"] else "?",
            out["part2_real"]["samples"][0]["n_slots"] if
            out["part2_real"]["samples"] else "?"))
        print("        slot0 rank@1%%=%.2f  sv2/sv1(raw)=%.3e" % (
            ag["probe_slot0_rank_mean_by_1pct"], ag["probe_slot0_sv2_over_sv1_mean_raw"]))
        print("        sv_top8(raw, 首样本) = %s" % [
            "%.6e" % x for x in ag["probe_slot0_sv_top8_first_sample_raw"]])
        out["part3_write_directions"] = part3_write_directions(a.ckpt)
        agg3 = out["part3_write_directions"].get("aggregate", {})
        print("[part3] 跨位置余弦 h=%.4f v=%.4f k=%.4f" % (
            agg3.get("h_pairwise_cos_mean", float("nan")),
            agg3.get("v_pairwise_cos_mean", float("nan")),
            agg3.get("k_pairwise_cos_mean", float("nan"))))

    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[written]", a.out)


if __name__ == "__main__":
    main()
