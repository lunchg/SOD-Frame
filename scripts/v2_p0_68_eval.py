"""P0.68 评估：三档 T × 两种解码口径（全前缀 / 仅状态）的 exact-match。

C1 A 臂 exact(T=16) ≥90%（任务可学的前置）
C2 B 臂 exact(T=16) ≥80%（状态唯一通路成立）
C3 B/A 比值(T=16) ≥0.85
C4 B 臂 exact(T=64) ≥60%
C5 A−B gap ≤10pp

对每臂都同时报「全前缀解码」（A 的自然口径）与「仅状态解码」（B 的训练口径），
避免把 A 用错口径冤枉。

产物：runs/v2_p0_68_state_only.json
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402

EVAL = os.path.join(RUNS, "v2_p0_68_kv_eval.json")
EOS = V.EOS
ARMS = {
    "A_control(full_prefix)": os.path.join(RUNS, "v2_p0_68_armA_last.pt"),
    "B_state_only": os.path.join(RUNS, "v2_p0_68_armB_last.pt"),
    "C_state_orth": os.path.join(RUNS, "v2_p0_68_armC_last.pt"),
}
T_LIST = ["16", "32", "64"]
MAX_NEW = 4


def decode_full(m, prompt):
    cur = V.encode(prompt, V.STOI) + [EOS]
    out = []
    with torch.no_grad():
        for _ in range(MAX_NEW):
            t = torch.tensor([cur], device=V.DEV)
            lg = m(t)
            nx = int(lg[0, -1].argmax())
            if nx == EOS:
                break
            out.append(nx)
            cur.append(nx)
    return "".join(V.TOKS[i] for i in out if 0 <= i < len(V.TOKS) and i > 2).strip()


def decode_state(m, prompt):
    """prefill 分块 + 冻结末态，逐 token 解码（= 训练时答案只能看状态的口径）。"""
    ids = torch.tensor([V.encode(prompt, V.STOI) + [EOS]], device=V.DEV)
    with torch.no_grad():
        last, st, _ = V.prefill(m, ids, V.CHUNK, True)
    out = []
    cur = last
    with torch.no_grad():
        for _ in range(MAX_NEW):
            nx = int(cur[0].argmax())
            if nx == EOS:
                break
            out.append(nx)
            lg, _ = m(torch.tensor([[nx]], device=V.DEV), None,
                      state_in=st, return_state=True)
            cur = lg[:, -1]
    return "".join(V.TOKS[i] for i in out if 0 <= i < len(V.TOKS) and i > 2).strip()


def eval_arm(path, samples):
    m, cfg, step, _, _ = V.build(path)
    res = {}
    for T in T_LIST:
        sub = samples[T]
        t0 = time.time()
        full = [decode_full(m, s["prompt"]) for s in sub]
        tf = (time.time() - t0) / len(sub) * 1000
        t0 = time.time()
        stt = [decode_state(m, s["prompt"]) for s in sub]
        ts = (time.time() - t0) / len(sub) * 1000
        gold = [s["answer"] for s in sub]
        res[T] = {
            "n": len(sub),
            "exact_full_prefix": round(sum(a == g for a, g in zip(full, gold)) / len(sub), 4),
            "exact_state_only": round(sum(a == g for a, g in zip(stt, gold)) / len(sub), 4),
            "ms_full": round(tf, 2), "ms_state": round(ts, 2),
            "samples": [{"gold": g, "full": a, "state": b}
                        for g, a, b in list(zip(gold, full, stt))[:6]],
        }
    del m
    torch.cuda.empty_cache()
    return {"step": step,
            "matrix_sea": bool(getattr(cfg, "matrix_sea", False)),
            "answer_tokenwise_trained": None, "per_T": res}


def main():
    data = json.load(open(EVAL, encoding="utf-8"))
    samples = {k: data["samples"][k] for k in T_LIST}
    out = {"experiment": "P0.68 状态唯一通路：三臂 × 三档 T × 两种解码",
           "eval_set": os.path.basename(EVAL), "results": {}}
    for tag, path in ARMS.items():
        if not os.path.exists(path):
            out["results"][tag] = {"status": "MISSING", "ckpt": os.path.basename(path)}
            continue
        out["results"][tag] = eval_arm(path, samples)
        r = out["results"][tag]["per_T"]
        print("%-24s T16 full=%.3f state=%.3f | T64 state=%.3f" % (
            tag, r["16"]["exact_full_prefix"], r["16"]["exact_state_only"],
            r["64"]["exact_state_only"]), flush=True)

    A = out["results"].get("A_control(full_prefix)", {})
    B = out["results"].get("B_state_only", {})
    if A.get("per_T") and B.get("per_T"):
        a16f = A["per_T"]["16"]["exact_full_prefix"]
        a16s = A["per_T"]["16"]["exact_state_only"]
        b16 = B["per_T"]["16"]["exact_state_only"]
        b64 = B["per_T"]["64"]["exact_state_only"]
        best_a = max(a16f, a16s)
        crit = {
            "C1_A_T16_ge90": {"value": best_a, "pass": best_a >= 0.90},
            "C2_B_T16_ge80": {"value": b16, "pass": b16 >= 0.80},
            "C3_B_over_A_ge085": {"value": round(b16 / max(best_a, 1e-9), 4),
                                  "pass": b16 / max(best_a, 1e-9) >= 0.85},
            "C4_B_T64_ge60": {"value": b64, "pass": b64 >= 0.60},
            "C5_gap_le10pp": {"value": round((best_a - b16) * 100, 2),
                              "pass": (best_a - b16) <= 0.10},
        }
        out["criteria"] = crit
        if crit["C2_B_T16_ge80"]["pass"] and crit["C5_gap_le10pp"]["pass"]:
            out["verdict"] = "STATE_ONLY_PATH_WORKS"
        elif b16 >= 0.40:
            out["verdict"] = "PARTIAL"
        else:
            out["verdict"] = "STATE_CANNOT_CARRY"
    else:
        out["verdict"] = "INCOMPLETE_ARMS"
    json.dump(out, open(os.path.join(RUNS, "v2_p0_68_state_only.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"verdict": out.get("verdict"), "criteria": out.get("criteria")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
