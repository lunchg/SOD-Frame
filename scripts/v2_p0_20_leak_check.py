"""P0.20 泄漏对照：chunk 均值写入 h=mean(H_chunk) 是非因果的。

同一位置（prompt 末的 EOS）预测第一个答案 token：
  A) 只看 prompt+EOS                -> 推理时真实可见的上下文
  B) prompt+EOS+answer（teacher forcing）-> 答案 token 进入同一 chunk 的 mean H，写进 S
若 p(correct) 在 B 远高于 A，且贪心解码在 A 下失败，则训练目标被「写入即泄漏」污染。

输出 runs/v2_p0_20_leak_check.json
"""
from __future__ import annotations

import json
import os
import sys

import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_20_eval as W   # noqa: E402


def full_logits(m, ids):
    st, parts = None, []
    with torch.no_grad():
        for s in range(0, ids.shape[1], W.CHUNK):
            lg, st = m(ids[:, s:s + W.CHUNK], None, state_in=st, return_state=True)
            parts.append(lg)
    return torch.cat(parts, dim=1)


def main():
    m, cfg, step, _, _ = W.V.build(os.path.join(RUNS, "v2_p0_20_coverage_last.pt"))
    rows, _ = W.load_anchors20()
    res = {}
    for tier in (0, 2, 4, 29):
        sub = [x for x in rows if x["tier"] == tier and x["kind"] == "firststep"][:20]
        pA, pB, emA, em_tf = [], [], 0, 0
        for x in sub:
            p = W.V.encode(x["prompt"], W.V.STOI) + [W.V.EOS]
            g = W.V.encode(x["gold"], W.V.STOI)
            idsA = torch.tensor([p], device="cuda")
            idsB = torch.tensor([p + g + [W.V.EOS]], device="cuda")
            lgA = full_logits(m, idsA)
            lgB = full_logits(m, idsB)
            pos = len(p) - 1
            probA = float(torch.softmax(lgA[0][pos], -1)[g[0]])
            probB = float(torch.softmax(lgB[0][pos], -1)[g[0]])
            pA.append(probA)
            pB.append(probB)
            emA += int(int(lgA[0][pos].argmax()) == g[0])
            ok = True
            for i, gt in enumerate(g):
                ok &= int(lgB[0][pos + i].argmax()) == gt
            em_tf += int(ok)
        res[str(tier)] = {
            "n": len(sub),
            "p_first_token_no_answer_A": round(sum(pA) / len(pA), 4),
            "p_first_token_with_answer_B": round(sum(pB) / len(pB), 4),
            "gap_B_minus_A": round((sum(pB) - sum(pA)) / len(pA), 4),
            "greedy_EM_A": round(emA / len(sub), 4),
            "teacher_forced_EM_B": round(em_tf / len(sub), 4),
        }
    obj = {"experiment": "P0.20 写入泄漏对照（非因果 chunk 均值）",
           "ckpt": "v2_p0_20_coverage_last.pt", "step": step, "chunk": W.CHUNK,
           "protocol": "同一 EOS 位置；A=不带答案，B=带答案（进入同 chunk 的 mean H）",
           "tiers": res,
           "verdict": ("LEAK_CONFIRMED" if all(v["gap_B_minus_A"] > 0.2
                                               and v["teacher_forced_EM_B"] > 0.8
                                               and v["greedy_EM_A"] < 0.3
                                               for v in res.values())
                       else "LEAK_NOT_CONFIRMED")}
    json.dump(obj, open(os.path.join(RUNS, "v2_p0_20_leak_check.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(obj, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
