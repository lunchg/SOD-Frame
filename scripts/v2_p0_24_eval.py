"""P0.24 评估：角色绑定后写入端是否真的张开（C1–C4）。

C1 rank(S0) ≥ 4（现 2.0）            → 取自训练探针曲线 rank_mean
C2 σ₃/σ₁ > 0.1（现精确 0.000）       → 取自探针曲线 sigma3_over_1
C3 S8 槽间 cos < 0.70（现 0.816）    → 探针曲线 S8_slot_cos（跨样本口径）
   + 样本内槽间 cos（用户措辞「槽与槽分开」的直接口径）
C4 长锚点 166 exact > 0（n=30）      → 训练后 ckpt 的前向

另报三轴：exact-match / 每步 ms / 峰值显存。

产物：runs/v2_p0_24_rolebind_train.json、runs/v2_p0_24_long_anchor.json
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys

import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402

TRAINED = os.path.join(RUNS, "v2_p0_24_rolebind_last.pt")
BASE_P023 = os.path.join(RUNS, "v2_p0_23_a_last.pt")   # 角色绑定关闭的对照（P0.23 终点）
TIERS = ((8, "166"), (16, "299"), (28, "499"))
N_ANCHOR = 30


def within_slot_cos(S):
    """样本内「槽与槽」两两余弦均值（用户 C3 措辞的直接口径）。"""
    M = S / (S.norm(dim=-1, keepdim=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    return float((C.sum() - float(C.trace())) / (n * (n - 1)))


def state_of(m, prompt):
    ids = torch.tensor([V.encode(prompt, V.STOI) + [2]], device=V.DEV)
    st = None
    with torch.no_grad():
        for s0 in range(0, ids.shape[1], V.CHUNK):
            _, st = m(ids[:, s0:s0 + V.CHUNK], None, state_in=st, return_state=True)
    return st[0][0].float()


def write_geometry(m, rows):
    """在固定 30 条 166 锚点上测 rank / σ 比 / 样本内槽间 cos。"""
    ranks, s21, s31, sw = [], [], [], []
    for x in rows:
        S = state_of(m, x["prompt"])
        sv = torch.linalg.svdvals(S)
        ranks.append(int((sv > 1e-6).sum()))
        s21.append(float(sv[1] / sv[0]))
        s31.append(float(sv[2] / sv[0]))
        sw.append(within_slot_cos(S))
    return {"n": len(rows),
            "rank": round(statistics.mean(ranks), 3),
            "sigma2_over_1": round(statistics.mean(s21), 4),
            "sigma3_over_1": round(statistics.mean(s31), 4),
            "within_slot_cos": round(statistics.mean(sw), 4),
            "rank_min": min(ranks), "rank_max": max(ranks)}


def long_anchor(m):
    r16, _ = V.load_anchors()
    out = {}
    for tier, name in TIERS:
        sub = [x for x in r16 if x["tier"] == tier][:N_ANCHOR]
        preds = [V.gen_state(m, x["prompt"]) for x in sub]
        hits = [int(p == x["gold"]) for p, x in zip(preds, sub)]
        rec = [int(x["recency_gold"] is not None and p == x["recency_gold"])
               for p, x in zip(preds, sub)]
        out[name] = {"n": len(sub), "exact": round(sum(hits) / len(hits), 4),
                     "hits": sum(hits), "recency": round(sum(rec) / len(rec), 4),
                     "vectors": hits,
                     "samples": [{"gold": x["gold"], "pred": p}
                                 for x, p in list(zip(sub, preds))[:5]]}
    return out


def main():
    for p in (TRAINED,):
        if not os.path.exists(p):
            raise SystemExit("缺 ckpt: %s" % p)

    rep = json.load(open(os.path.join(RUNS, "v2_p0_24_rolebind_report.json"),
                         encoding="utf-8"))
    curve = [{"step": r.get("step"), "rank_mean": r.get("rank_mean"),
              "sigma2_over_1": r.get("sigma2_over_1"),
              "sigma3_over_1": r.get("sigma3_over_1"),
              "S8_slot_cos": r.get("S8_slot_cos"),
              "a_max": r.get("a_max"), "tau_eff": r.get("tau_eff"),
              "ce_probe": r.get("ce_probe"), "ce_train": r.get("ce_train")}
             for r in rep.get("curve", [])]
    steps = int(rep.get("steps") or 4000)
    elapsed = rep.get("elapsed_s")
    peak = rep.get("peak_mem_GB")

    # 训练前后几何（固定样本，同口径）
    r16, _ = V.load_anchors()
    rows = [x for x in r16 if x["tier"] == 8][:N_ANCHOR]
    geo = {}
    for tag, path in (("p0_23_end(role_binding=off)", BASE_P023),
                      ("p0_24_trained(role_binding=on)", TRAINED)):
        if not os.path.exists(path):
            geo[tag] = {"status": "MISSING"}
            continue
        m, cfg, stp, _, _ = V.build(path)
        geo[tag] = {"step": stp, "role_binding": bool(getattr(cfg, "role_binding", False)),
                    **write_geometry(m, rows)}
        del m

    m, cfg, stp, _, _ = V.build(TRAINED)
    la = long_anchor(m)
    del m

    # ---------------- 判据 ----------------
    last = curve[-1] if curve else {}
    C1 = {"value": last.get("rank_mean"), "threshold": 4.0,
          "pass": bool((last.get("rank_mean") or 0) >= 4.0),
          "source": "探针 rank_mean（训练末步）"}
    C2 = {"value": last.get("sigma3_over_1"), "threshold": 0.1,
          "pass": bool((last.get("sigma3_over_1") or 0) > 0.1),
          "source": "探针 sigma3_over_1（训练末步）"}
    C3_reg = {"value": last.get("S8_slot_cos"), "threshold": 0.70,
              "pass": bool((last.get("S8_slot_cos") or 1.0) < 0.70),
              "source": "探针 S8_slot_cos（跨样本、同一槽跨 12 条样本的相似度）"}
    g = geo.get("p0_24_trained(role_binding=on)", {})
    gb = geo.get("p0_23_end(role_binding=off)", {})
    C3_int = {"value": g.get("within_slot_cos"), "threshold": 0.70,
              "baseline": gb.get("within_slot_cos"),
              "pass": bool((g.get("within_slot_cos") or 1.0) < 0.70),
              "source": "样本内槽间 cos（用户 C3 措辞「槽与槽分开」的直接口径）"}
    C4 = {"value": la["166"]["exact"], "threshold": 0.0, "n": la["166"]["n"],
          "hits": la["166"]["hits"], "pass": bool(la["166"]["hits"] >= 1)}

    if not C1["pass"]:
        verdict = "WRITE_PATH_STILL_COLLAPSED"
    elif C4["pass"]:
        verdict = "ROLE_BINDING_WORKS"
    elif C1["pass"] and C2["pass"] and C3_reg["pass"] and C3_int["pass"]:
        verdict = "CAPACITY_OPENED_READOUT_STILL_BLIND"
    else:
        verdict = "CAPACITY_OPENED_PARTIAL"

    axes = {"exact_match_long166": C4["value"],
            "ms_per_step": (round(1000.0 * elapsed / steps, 2) if elapsed else None),
            "peak_mem_GB": peak,
            "elapsed_s": elapsed, "steps": steps}

    train_obj = {
        "experiment": "P0.24 角色绑定写入（单变量结构改动 + 写入/读出重校准）",
        "start_ckpt": "v2_p0_21_arm1_last.pt",
        "change": "w = R(±1 角色表, buffer) ⊙ W_w(h) + α·route；原来四槽共用同一个 u=W_w(h)",
        "intervention": {"steps": steps, "lr": 1e-4, "seed": 1,
                         "trainable": ["a_logit(8)", "W_w(2x24576)", "wo_r(2x24576)"],
                         "n_trainable": 98312, "frozen": "主干 / route_w / alpha / R",
                         "train_file": "v2_p0_23_train.jsonl", "max_seq_len": 640},
        "curve": curve,
        "geometry": geo,
        "criteria": {"C1_rank": C1, "C2_sigma3_over_1": C2,
                     "C3_slot_cos_registered": C3_reg, "C3_slot_cos_within_sample": C3_int,
                     "C4_long_anchor_166": C4},
        "criteria_note": "C1/C2/C3 在本结构改动下是**结构性满足**（未训练的 R 已把 rank 张到 4、"
                         "σ₃/σ₁>0.6、样本内槽间 cos 从 0.94 掉到 -0.05）→ 真正能区分训练的是 C4，"
                         "以及训练是否把这些量维持住。",
        "three_axes": axes,
        "verdict": verdict,
        "boundaries": ["不碰 test（全部 dev）", "4000 步跑完即停，不放大到 20k/100k",
                       "causal_write=True 不回退（LEAK_FIXED）",
                       "不动 P0.15 七层判据与 P0.21/P0.22/P0.23 既有产物",
                       "不写「更聪明/无损」；只验写入端能否张开方向"],
    }
    json.dump(train_obj, open(os.path.join(RUNS, "v2_p0_24_rolebind_train.json"), "w",
                              encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"experiment": "P0.24 长锚点 166/299/499（训练后）",
               "ckpt": os.path.basename(TRAINED), "step": stp,
               "protocol": "gen_state（prompt-only，冻结 prefill 末态；与 P0.23 exact 同口径）",
               "results": la},
              open(os.path.join(RUNS, "v2_p0_24_long_anchor.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)

    print(json.dumps({"verdict": verdict,
                      "C1_rank": C1["value"], "C2_sigma3": C2["value"],
                      "C3_registered": C3_reg["value"], "C3_within": C3_int["value"],
                      "C4_long166": C4["value"], "C4_hits": C4["hits"],
                      "long_299": la["299"]["exact"], "long_499": la["499"]["exact"],
                      "geometry": geo, "three_axes": axes},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
