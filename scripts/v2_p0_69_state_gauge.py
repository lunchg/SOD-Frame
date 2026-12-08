"""P0.69 海流块记忆量具（只读，不训练）。

目的：用一个固定脚本量「海流块到底记不记得住历史 token」，
在修 sod_layer.py 的写入下标之前与之后各跑一次，读数必须同口径可比。

四个观测量（全部来自真实 ckpt 前向）：
  R1 resid_last = ‖S_last − (v_last⊙R) ⊗ k_last‖ / ‖S_last‖
     结构性 0 记忆会让它精确等于 0（状态里只剩最后一个 token 的自写）。
  R2 sv2/sv1  —— 第二名奇异值占比。0 记忆时低于 float32 噪声地板。
  R3 rank     —— sv/sv[0] > 0.01 的计数（与 P0.26/P0.68 同一判据）。
  R4 T 单调性 —— 同一模型、同一 query、把前缀截到 4/8/16 对，
     rank 与 sv2/sv1 是否随 T 增长。判据是「趋势」，不设绝对阈值。

另加 R5「因果性检验」：把前缀里第 j 对之后的内容整体删掉，
若 S_last 不受 j 之后 token 影响 → 因果；若受影响 → 有未来泄漏。

用法：
  py -3.11 scripts/v2_p0_69_state_gauge.py --ckpt runs/v2_p0_68_armA_ckpt_05000.pt \
      --tag before --out runs/v2_p0_69_gauge_before.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402

RANK_FRAC = 0.01


# ---------------------------------------------------------------- 数据
def load_eval(n_per_T=40):
    data = json.load(open(os.path.join(RUNS, "v2_p0_68_kv_eval.json"), encoding="utf-8"))
    return {T: data["samples"][T][:n_per_T] for T in ("16", "32", "64")}


def parse(prompt):
    """'k v；k v；…；q？' -> ([[k,v],...], q)"""
    body, q = prompt.rsplit("；", 1)
    pairs = [x.split(" ") for x in body.split("；")]
    return pairs, q.replace("？", "").strip()


def build_prompt(pairs, q):
    return "；".join("%s %s" % (k, v) for k, v in pairs) + "；" + q + "？"


# ---------------------------------------------------------------- 单次前向取状态
def sea_state(model, prompt):
    """返回最后一个海流块在末位置的 S_last [n_slot, ds, ds]，以及该位置的 h/v/k 原料。"""
    ids = torch.tensor([V.encode(prompt, V.STOI) + [V.EOS]], device=V.DEV)
    cell = model.sea_cells[-1]
    with torch.no_grad():
        model(ids)
    st = cell._saved.get("states")
    if st is None:
        raise RuntimeError("没有 states（该 ckpt 未启用 matrix_sea？）")
    S_last = st[-1]
    if S_last.dim() == 5:            # [B,T,n,ds,ds]
        S_last = S_last[:, -1]
    S_last = S_last[0].detach().float().cpu().numpy()   # [n,ds,ds]
    return S_last, cell, len(st)


def raw_write_terms(cell):
    """从 _saved 里取该次前向落下的 W_w/W_k 原料（若探针没存则返回 None）。"""
    return {k: cell._saved.get(k) for k in ("hseq", "v_tok", "k_tok")}


# ---------------------------------------------------------------- 观测量
def spec_stats(M):
    """M: [n,ds,ds] -> 每槽 sv 谱统计。"""
    out = []
    for i in range(M.shape[0]):
        sv = np.linalg.svd(M[i], compute_uv=False)
        sv0 = sv[0]
        if sv0 <= 0:
            out.append({"slot": i, "rank": 0, "sv2_over_1": 0.0, "sv_top4": [0, 0, 0, 0]})
            continue
        svn = sv / sv0
        out.append({
            "slot": i,
            "rank": int((svn > RANK_FRAC).sum()),
            "sv2_over_1": float(svn[1]) if len(svn) > 1 else 0.0,
            "sv_top4": [float(x) for x in sv[:4]],
            "sv2_over_1_raw": float(sv[1]) if len(sv) > 1 else 0.0,
        })
    return out


def write_directions(model, prompt, cell):
    """按当前实现重算 v_t 与 k_t（用于 R1 的重构检验），返回末位置 (v_last⊙R_i, k_last)。"""
    ids = torch.tensor([V.encode(prompt, V.STOI) + [V.EOS]], device=V.DEV)
    B = ids.shape[0]
    x = model.emb(ids)
    for l in model.layers:
        x = x + l.att(l.n1(x))
        if l.ffn is not None:
            x = x + l.ffn(l.n2(x))
        if l.sea is not None:
            if l.sea is cell:
                H = x.detach()
                break
            x = l.sea(x)
    with torch.no_grad():
        wm = getattr(cell, "write_mode", "mean")
        Tn = H.shape[1]
        den = torch.arange(1, Tn + 1, device=H.device, dtype=H.dtype).view(1, Tn, 1)
        hseq = torch.cumsum(H, dim=1) / den
        if wm == "inst":
            hseq = H
        v = cell.W_w(hseq)                                    # [B,T,ds]
        k = cell.W_k(hseq)
        R = cell.R.to(v.dtype)                                # [n,ds]
        v_last = v[0, -1]                                     # [ds]
        k_last = k[0, -1]
    return v_last, k_last, R


def resid_last(S_last, v_last, k_last, R):
    """‖S_i − (v_last⊙R_i) ⊗ k_last‖ / ‖S_i‖，逐槽。"""
    out = []
    for i in range(S_last.shape[0]):
        target = torch.outer(v_last * R[i], k_last).cpu().numpy()
        num = np.linalg.norm(S_last[i] - target)
        den = np.linalg.norm(S_last[i]) + 1e-12
        out.append(float(num / den))
    return out


# ---------------------------------------------------------------- 主流程
def run(ckpt, tag, n_per_T=40):
    model, cfg, step, miss, unexp = V.build(ckpt)
    res = {
        "tag": tag, "ckpt": os.path.basename(ckpt), "step": step,
        "cfg": {k: getattr(cfg, k, None) for k in
                ("matrix_sea", "causal_write", "write_mode", "d_state", "slots", "chunk_len")},
        "load_missing": miss, "load_unexpected": unexp,
        "per_T": {},
        "warnings": [],
    }
    ev = load_eval(n_per_T)

    for T, samples in ev.items():
        rank_all, s21_all, resid_all, nstates = [], [], [], []
        for s in samples:
            pairs, q = parse(s["prompt"])
            try:
                S_last, cell, nst = sea_state(model, s["prompt"])
            except Exception as e:
                res["warnings"].append("T=%s 前向失败: %s" % (T, e))
                continue
            nstates.append(nst)
            for d in spec_stats(S_last):
                rank_all.append(d["rank"]); s21_all.append(d["sv2_over_1"])
            v_last, k_last, R = write_directions(model, s["prompt"], cell)
            resid_all.extend(resid_last(S_last, v_last, k_last, R))
        res["per_T"][T] = {
            "n": len(samples),
            "rank_mean": round(float(np.mean(rank_all)), 2) if rank_all else None,
            "rank_min": int(min(rank_all)) if rank_all else None,
            "rank_max": int(max(rank_all)) if rank_all else None,
            "sv2_over_1_mean": round(float(np.mean(s21_all)), 6) if s21_all else None,
            "sv2_over_1_max": round(float(np.max(s21_all)), 6) if s21_all else None,
            "resid_last_mean": round(float(np.mean(resid_all)), 6) if resid_all else None,
            "resid_last_min": round(float(np.min(resid_all)), 6) if resid_all else None,
            "resid_last_max": round(float(np.max(resid_all)), 6) if resid_all else None,
            "n_states_in_list": sorted(set(nstates)),
        }

    # R4：同一 query，前缀截到 4/8/16 对，看 rank / sv2 是否随 T 增长
    base = ev["16"][0]
    pairs, q = parse(base["prompt"])
    qi = base["query_index"]
    trunc = {}
    for n in (4, 8, 16):
        if n > len(pairs):
            continue
        # 截掉 gold 之后的干扰对（保留 gold 本身），query 不变
        keep = pairs[:n]
        if qi >= n:
            trunc[str(n)] = {"skipped": "gold 落在截断区外"}
            continue
        p = build_prompt(keep, q)
        try:
            S_last, cell, nst = sea_state(model, p)
            st = spec_stats(S_last)
            trunc[str(n)] = {
                "T": n,
                "rank_mean": round(float(np.mean([d["rank"] for d in st])), 2),
                "sv2_over_1_mean": round(float(np.mean([d["sv2_over_1"] for d in st])), 6),
            }
        except Exception as e:
            trunc[str(n)] = {"error": str(e)}
    res["R4_T_monotonic"] = trunc

    # R5：因果性——把 gold 对之后的所有对删掉，S_last 应完全不变
    v_full, k_full, R5 = write_directions(model, base["prompt"], model.sea_cells[-1])
    S_full, _, _ = sea_state(model, base["prompt"])
    trunc_pairs = pairs[:qi + 1]
    p_tr = build_prompt(trunc_pairs, q)
    S_tr, _, _ = sea_state(model, p_tr)
    res["R5_causality"] = {
        "note": "删掉 gold 之后的干扰对；因果实现下 S_last 应完全不变",
        "rel_diff_S_last": round(float(np.linalg.norm(S_full - S_tr) / (np.linalg.norm(S_full) + 1e-12)), 6),
        "n_pairs_full": len(pairs), "n_pairs_trunc": len(trunc_pairs),
    }

    del model
    torch.cuda.empty_cache()
    return res


def verdict(res):
    """按「结构性 0 记忆」的指纹判定，不设人为阈值。"""
    t16 = res["per_T"].get("16") or {}
    r = t16.get("rank_mean")
    s = t16.get("sv2_over_1_mean")
    rd = t16.get("resid_last_mean")
    flags = []
    if rd is not None and rd < 1e-6:
        flags.append("ZERO_MEMORY: 状态严格等于最后一个 token 的自写（resid≈0）")
    if r is not None and r <= 1.0:
        flags.append("RANK_1: 末位置状态秩恒为 1")
    if s is not None and s < 1e-6:
        flags.append("SPECTRUM_COLLAPSED: sv2/sv1 低于数值地板")
    mono = res.get("R4_T_monotonic") or {}
    vals = [mono[k]["rank_mean"] for k in ("4", "8", "16")
            if isinstance(mono.get(k), dict) and "rank_mean" in mono[k]]
    if len(vals) >= 2 and max(vals) - min(vals) < 0.01:
        flags.append("NO_T_GROWTH: rank 不随前缀长度增长")
    res["fingerprint"] = flags
    res["verdict"] = "STRUCTURAL_ZERO_MEMORY" if len(flags) >= 2 else "HAS_MEMORY_OR_INCONCLUSIVE"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-per-T", type=int, default=40)
    a = ap.parse_args()
    res = run(a.ckpt, a.tag, a.n_per_T)
    verdict(res)
    out = a.out or os.path.join(RUNS, "v2_p0_69_gauge_%s.json" % a.tag)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: res[k] for k in ("tag", "verdict", "fingerprint", "per_T",
                                          "R4_T_monotonic", "R5_causality")},
                     ensure_ascii=False, indent=1))
    print("\n-> %s" % out)


if __name__ == "__main__":
    main()
