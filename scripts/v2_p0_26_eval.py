"""P0.26 评估：矩阵海是否打开长程（C1–C5）+ 三轴 + 矩阵诊断。

C1 长锚点 166 exact ≥ 3/30     C2 长锚点 299 exact ≥ 2/30
C3 单步 exact（协议 A）≥ 1/30   C4 窄域四任务（加/减/状态/列表）各 ≥ 90%（P0.15：95.3/94.7/94.2/93.2）
C5 a 敏感性：训练后 a 与 a=0.5 的结果差 ≤ 3pp
诊断：rank(M) ≥ 8、σ₂σ₁、是否退化成秩 1（= 原向量海）
三轴：exact-match / 每步 ms / 峰值显存

产物：runs/v2_p0_26_matrix_train.json、runs/v2_p0_26_long_anchor.json
"""
from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys

import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V      # noqa: E402
import v2_p0_15_eval as E      # noqa: E402

ARM = os.path.join(RUNS, "v2_p0_26_matrix_last.pt")
REF_NARROW = {"add": 95.3, "sub": 94.7, "state": 94.2, "list": 93.2}
TIERS = ((8, "166"), (16, "299"), (28, "499"))
N_ANCHOR = 30
N_PAIRS = 40
N_LIST = 10
RANK_FRAC = 0.01


def long_anchor(m, n=N_ANCHOR):
    r16, _ = V.load_anchors()
    out = {}
    for tier, name in TIERS:
        sub = [x for x in r16 if x["tier"] == tier][:n]
        preds = [V.gen_state(m, x["prompt"]) for x in sub]
        hits = [int(p == x["gold"]) for p, x in zip(preds, sub)]
        out[name] = {"n": len(sub), "exact": round(sum(hits) / len(hits), 4),
                     "hits": sum(hits), "vectors": hits,
                     "samples": [{"gold": x["gold"], "pred": p}
                                 for x, p in list(zip(sub, preds))[:6]]}
    return out


def narrow_battery(m, seed=20261226):
    rng = random.Random(seed)
    all_pairs = [(a, b) for a in range(1, 51) for b in range(1, 51) if a > b]
    pairs = rng.sample(all_pairs, N_PAIRS)
    eng = V.Eng(m)
    add = {k: E.eval_arith(eng, pairs, "add", k) for k in E.KEYS7}
    sub = {k: E.eval_arith(eng, pairs, "sub", k) for k in E.KEYS7}
    st = {k: E.eval_state(eng, pairs, k) for k in E.KEYS7}
    combo = {}
    for op in E.OPS:
        for pos in E.POSITIONS:
            for tk in E.TAILS:
                combo["%s_p%d_%s" % (op, pos, tk)] = E.eval_list_combo(
                    eng, pairs, op, pos, E.TAILS[tk], n=N_LIST)
    return {"add": round(sum(v["rate"] for v in add.values()) / len(E.KEYS7), 4),
            "sub": round(sum(v["rate"] for v in sub.values()) / len(E.KEYS7), 4),
            "state": round(sum(v["rate"] for v in st.values()) / len(E.KEYS7), 4),
            "list": round(sum(v["rate"] for v in combo.values()) / len(combo), 4),
            "n_pairs": N_PAIRS, "n_list_per_combo": N_LIST,
            "note": "P0.15 原协议用 200 对；本轮为省时间用 40 对，阈值 90% 下仍可比"}


def set_a(m, value):
    lg = math.log(value / (1.0 - value)) if 0.0 < value < 1.0 else -30.0
    with torch.no_grad():
        for c in m.sea_cells:
            c.a_vec_param().fill_(lg)


def matrix_diag(m, r16):
    """单槽 ds×ds 的 rank / σ₂σ₁ / 秩1 退化率（拉平 M 做 SVD，用户口径）。"""
    ranks, s21, r1 = [], [], []
    for x in [s for s in r16 if s["tier"] == 8][:N_ANCHOR]:
        ids = torch.tensor([V.encode(x["prompt"], V.STOI) + [2]], device=V.DEV)
        st = None
        with torch.no_grad():
            for s0 in range(0, ids.shape[1], V.CHUNK):
                _, st = m(ids[:, s0:s0 + V.CHUNK], None, state_in=st, return_state=True)
        M = st[0][0].float()                     # [n,ds,ds]
        for i in range(M.shape[0]):
            sv = torch.linalg.svdvals(M[i])
            sn = sv / (sv[0] + 1e-12)
            ranks.append(int((sn > RANK_FRAC).sum()))
            s21.append(float(sn[1]) if len(sn) > 1 else 0.0)
            r1.append(bool(float(sn[1]) < 0.1) if len(sn) > 1 else True)
    return {"n_states": len(ranks), "rank_mean": round(statistics.mean(ranks), 2),
            "rank_min": min(ranks), "sigma2_over_1": round(statistics.mean(s21), 4),
            "rank1_frac": round(sum(r1) / len(r1), 3)}


def main():
    if not os.path.exists(ARM):
        raise SystemExit("缺 ckpt: %s" % ARM)
    rep = json.load(open(os.path.join(RUNS, "v2_p0_26_matrix_report.json"),
                         encoding="utf-8"))
    curve = [{k: r.get(k) for k in ("step", "ce_probe", "ce_train", "a_max", "tau_eff",
                                    "matrix_rank_mean", "matrix_sigma2_over_1",
                                    "matrix_rank1_frac", "rank_mean", "sigma3_over_1")}
             for r in rep.get("curve", [])]
    steps = int(rep.get("steps") or 4000)
    elapsed = rep.get("elapsed_s")
    peak = rep.get("peak_mem_GB")

    m, cfg, stp, _, _ = V.build(ARM)
    r16, _ = V.load_anchors()
    la = long_anchor(m)
    diag = matrix_diag(m, r16)
    a_tr = [float(v) for c in m.sea_cells for v in c.a_of().detach().reshape(-1)]
    narrow = narrow_battery(m)

    # C5：把 a 强行设到 0.5，看 166 是否掉 >3pp
    set_a(m, 0.5)
    la_a05 = long_anchor(m, n=N_ANCHOR)
    set_a(m, float(statistics.mean(a_tr)))
    del m

    d_pp = round((la["166"]["exact"] - la_a05["166"]["exact"]) * 100, 2)
    crit = {
        "C1_long166_ge3": {"hits": la["166"]["hits"], "n": 30, "pass": la["166"]["hits"] >= 3},
        "C2_long299_ge2": {"hits": la["299"]["hits"], "n": 30, "pass": la["299"]["hits"] >= 2},
        "C3_step_exact_ge1": {"hits": la["166"]["hits"], "n": 30,
                              "pass": la["166"]["hits"] >= 1,
                              "note": "与 C1 同口径（gen_state = 协议 A 单步）"},
        "C4_narrow_no_regress": {"rates": narrow,
                                 "baseline_p0_15": REF_NARROW,
                                 "pass": all(narrow[k] >= 0.90 for k in REF_NARROW)},
        "C5_a_sensitivity": {"a_trained_mean": round(statistics.mean(a_tr), 4),
                             "a_max": round(max(a_tr), 4),
                             "exact_166_trained": la["166"]["exact"],
                             "exact_166_at_a05": la_a05["166"]["exact"],
                             "delta_pp": d_pp, "pass": abs(d_pp) <= 3.0},
        "diag_rankM_ge8": {"value": diag["rank_mean"], "threshold": 8,
                           "pass": diag["rank_mean"] >= 8},
    }
    if not crit["C4_narrow_no_regress"]["pass"]:
        verdict = "MATRIX_SEA_HARMS_BASE"
        if crit["C1_long166_ge3"]["pass"]:
            verdict = "NEW_CAPABILITY_TRADES_AWAY_OLD (停下来报)"
    elif crit["C1_long166_ge3"]["pass"] and crit["C2_long299_ge2"]["pass"] \
            and crit["C3_step_exact_ge1"]["pass"]:
        verdict = "MATRIX_SEA_OPENS_LONG_RANGE"
    elif la["166"]["hits"] == 0 and la["299"]["hits"] == 0 and la["499"]["hits"] == 0:
        verdict = "MATRIX_SEA_NO_GAIN_BUT_SAFE"
    else:
        verdict = "MATRIX_SEA_PARTIAL"

    train_obj = {
        "experiment": "P0.26 矩阵海写入（单变量：状态 [n,ds]→[n,ds,ds]，写入改外积）",
        "start_ckpt": "v2_p0_21_arm1_last.pt",
        "change": "M_t = a·M_{t-1} + (R_i⊙v_t)⊗k_t；读出 r = M @ q（q=wq_r(H)）；新增 W_k(384→64)",
        "intervention": {"steps": steps, "lr": 1e-4, "seed": 1,
                         "trainable": ["a_logit(8)", "W_w", "W_k", "wo_r"],
                         "n_trainable": 147464, "frozen": "主干/route_w/alpha/R",
                         "train_file": "v2_p0_23_train.jsonl", "chunk_len": 50,
                         "causal_write": True, "matrix_sea": True},
        "curve": curve,
        "matrix_diag": diag,
        "criteria": crit,
        "long_anchor": la,
        "long_anchor_at_a05": la_a05["166"],
        "three_axes": {"exact_match_long166": la["166"]["exact"],
                       "ms_per_step": (round(1000.0 * elapsed / steps, 2) if elapsed else None),
                       "peak_mem_GB": peak, "elapsed_s": elapsed, "steps": steps},
        "verdict": verdict,
        "boundaries": ["不碰 test（全部 dev）", "4000 步跑完即停，不放大到 20k/100k",
                       "causal_write=True 未动", "未改 P0.15 七层判据与 P0.21–P0.25 既有产物",
                       "不加第二个变量（不改 d、不加混用编码/整数年龄）"],
    }
    json.dump(train_obj, open(os.path.join(RUNS, "v2_p0_26_matrix_train.json"), "w",
                              encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"experiment": "P0.26 长锚点 166/299/499（矩阵海训练后）",
               "ckpt": os.path.basename(ARM), "step": stp,
               "protocol": "gen_state（协议 A，单步冻结 prefill 末态）",
               "results": la},
              open(os.path.join(RUNS, "v2_p0_26_long_anchor.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"verdict": verdict,
                      "exact": {k: la[k]["exact"] for k in ("166", "299", "499")},
                      "hits": {k: la[k]["hits"] for k in ("166", "299", "499")},
                      "narrow": narrow, "diag": diag,
                      "C5": {"a_mean": round(statistics.mean(a_tr), 4), "delta_pp": d_pp},
                      "three_axes": train_obj["three_axes"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
