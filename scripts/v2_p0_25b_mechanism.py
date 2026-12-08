"""P0.25-B 机制诊断（零成本，不训练）：那 2.97 nat 到底是不是「答案蹭到了 chunk 内原文」。

P0.24 已测同一批 30 条 166 锚点：
  协议 A（单步、冻结 prefill 末态）              CE 3.868  exact 0
  协议 B（单步、状态随答案推进）                  CE 3.855  exact 0
  协议 C（答案与 prompt 同处末 chunk，训练口径）  CE 0.901
差 2.97 nat。本脚本加第四种协议来定位：

  协议 E：在 prompt/answer 交界处**强制切一个 chunk**，答案自成 chunk（状态从 prompt 末 chunk 传来）。
          → 答案 token 看不到 prompt 末 chunk 的原文，只能通过 S 读。

若 E ≈ A（≈3.8）→ 那 2.97 nat 确实是 chunk 内注意力给的 → 机理确认（训练对齐能有救）。
若 E ≈ C（≈0.9）→ 与 chunk 内注意力无关，机理不成立。

产物：runs/v2_p0_25b_mechanism.json
"""
from __future__ import annotations

import json
import os
import statistics
import sys

import torch
import torch.nn.functional as F

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402

TIERS = ((8, "166"), (16, "299"), (28, "499"))
N = 30
CKPTS = {
    "p0_21_start": os.path.join(RUNS, "v2_p0_21_arm1_last.pt"),
    "p0_24_rolebind": os.path.join(RUNS, "v2_p0_24_rolebind_last.pt"),
}


def _ce(m, ids, labels):
    return float(F.cross_entropy(ids, labels, ignore_index=-100))


def ce_protocol(m, prompt, answer, mode):
    p = V.encode(prompt, V.STOI) + [2]
    a = V.encode(answer, V.STOI) + [2]
    with torch.no_grad():
        if mode == "A":                      # 单步 + 冻结 prefill 末态
            cur, st, _ = V.prefill(m, torch.tensor([p], device=V.DEV), V.CHUNK, True)
            st_f = st
            ce, n = 0.0, 0
            for tok in a:
                lp = torch.log_softmax(cur[0], dim=-1)
                ce += float(-lp[tok])
                n += 1
                lg, _ = m(torch.tensor([[tok]], device=V.DEV), None,
                          state_in=st_f, return_state=True)
                cur = lg[:, -1]
            return ce / max(1, n)
        if mode == "C":                      # 答案解析位置与 prompt 同 chunk
            d = torch.tensor([p + a], device=V.DEV)
            lab = torch.tensor([[-100] * len(p) + a], device=V.DEV)
            parts, st = [], None
            for s0 in range(0, d.shape[1], V.CHUNK):
                lg, st = m(d[:, s0:s0 + V.CHUNK], None, state_in=st, return_state=True)
                parts.append(lg)
            L = torch.cat(parts, dim=1)
            return float(F.cross_entropy(L[:, :-1].reshape(-1, L.shape[-1]),
                                         lab[:, 1:].reshape(-1), ignore_index=-100))
        # 协议 E：交界处硬切，答案自成 chunk（答案 token 之间可互看，但看不到 prompt 原文）
        with torch.no_grad():
            cur, st, _ = V.prefill(m, torch.tensor([p], device=V.DEV), V.CHUNK, True)
            ce, n = 0.0, 0
            lp = torch.log_softmax(cur[0], dim=-1)      # 预测 a[0]
            ce += float(-lp[a[0]])
            n += 1
            LA, _ = m(torch.tensor([a], device=V.DEV), None, state_in=st, return_state=True)
            for i in range(len(a) - 1):                 # 位置 i 预测 a[i+1]
                lp = torch.log_softmax(LA[0, i], dim=-1)
                ce += float(-lp[a[i + 1]])
                n += 1
        return ce / max(1, n)


def main():
    r16, _ = V.load_anchors()
    out = {"experiment": "P0.25-B 机制诊断（协议 A/C/E 对比，不训练）",
           "note": "A=单步冻结；C=答案与 prompt 同 chunk（训练口径）；E=交界处硬切、答案自成 chunk",
           "results": {}}
    for tag, path in CKPTS.items():
        if not os.path.exists(path):
            out["results"][tag] = {"status": "MISSING"}
            continue
        m, cfg, step, _, _ = V.build(path)
        per = {}
        for tier, name in TIERS:
            sub = [x for x in r16 if x["tier"] == tier][:N]
            row = {}
            for mode in ("A", "C", "E"):
                row[mode] = round(statistics.mean(
                    [ce_protocol(m, x["prompt"], x["gold"], mode) for x in sub]), 4)
            row["gap_C_to_A"] = round(row["A"] - row["C"], 4)
            row["gap_E_to_C"] = round(row["E"] - row["C"], 4)
            row["gap_E_to_A"] = round(row["A"] - row["E"], 4)
            per[name] = row
        out["results"][tag] = {"step": step, "per_tier": per}
        del m

    # 机理判定（用 166 档）
    r166 = out["results"].get("p0_24_rolebind", {}).get("per_tier", {}).get("166")
    if r166:
        if r166["gap_E_to_C"] > 2.0:
            out["verdict"] = "MECHANISM_CONFIRMED_chunk_internal_attention"
        elif abs(r166["gap_E_to_C"]) < 0.5:
            out["verdict"] = "MECHANISM_NOT_SUPPORTED"
        else:
            out["verdict"] = "MECHANISM_PARTIAL"
        out["verdict_basis"] = {"tier": "166", **r166}
    json.dump(out, open(os.path.join(RUNS, "v2_p0_25b_mechanism.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"verdict": out.get("verdict"),
                      "tiers": {k: v.get("per_tier") for k, v in out["results"].items()}},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
