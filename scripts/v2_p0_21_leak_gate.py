"""P0.21 阶段 A：泄漏修复 gate（A/B 同表 + EOS 概率 + CE/TF 差）。

同一 P0.20 ckpt（step 20000）、同一 EOS 位置：
  A = prompt+EOS（推理可见）  B = prompt+EOS+answer（训练 teacher forcing）
对比 causal_write=False（旧，应复现 P0.20 泄漏）与 True（修复后，A/B 应逐位一致）。

输出 runs/v2_p0_21_leak_gate.json
"""
from __future__ import annotations

import json
import os
import sys

import torch
import torch.nn.functional as F

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_20_eval as W   # noqa: E402

CKPT = os.path.join(RUNS, "v2_p0_20_coverage_ckpt_20000.pt")


def full_logits(m, ids):
    st, parts = None, []
    with torch.no_grad():
        for s in range(0, ids.shape[1], W.CHUNK):
            lg, st = m(ids[:, s:s + W.CHUNK], None, state_in=st, return_state=True)
            parts.append(lg)
    return torch.cat(parts, dim=1)


def measure(m, rows):
    out = {}
    for tier in (0, 2, 29):
        sub = [x for x in rows if x["tier"] == tier and x["kind"] == "firststep"][:20]
        pA, pB, eos0, emA, em_tf, ce = [], [], [], 0, 0, []
        for x in sub:
            p = W.V.encode(x["prompt"], W.V.STOI) + [W.V.EOS]
            g = W.V.encode(x["gold"], W.V.STOI)
            idsA = torch.tensor([p], device="cuda")
            idsB = torch.tensor([p + g + [W.V.EOS]], device="cuda")
            lgA = full_logits(m, idsA)
            lgB = full_logits(m, idsB)
            pos = len(p) - 1
            sA = torch.softmax(lgA[0][pos], -1)
            sB = torch.softmax(lgB[0][pos], -1)
            pA.append(float(sA[g[0]]))
            pB.append(float(sB[g[0]]))
            eos0.append(float(sA[W.V.EOS]))
            emA += int(int(lgA[0][pos].argmax()) == g[0])
            ok = all(int(lgB[0][pos + i].argmax()) == gt for i, gt in enumerate(g))
            em_tf += int(ok)
            # teacher-forced CE（整串）
            lab = torch.tensor([[-100] * len(p) + g + [W.V.EOS]], device="cuda")
            ce.append(float(F.cross_entropy(
                lgB[:, :-1].reshape(-1, lgB.shape[-1]), lab[:, 1:].reshape(-1),
                ignore_index=-100)))
        out[str(tier)] = {
            "n": len(sub),
            "pA": round(sum(pA) / len(pA), 4), "pB": round(sum(pB) / len(pB), 4),
            "gap": round((sum(pB) - sum(pA)) / len(pA), 4),
            "eos_prob_A": round(sum(eos0) / len(eos0), 4),
            "greedy_EM_A": round(emA / len(sub), 4),
            "TF_EM_B": round(em_tf / len(sub), 4),
            "TF_CE": round(sum(ce) / len(ce), 4),
            "logit_AB_maxdiff": None,
        }
    # A/B logits 逐位差（同档 5 条）
    diffs = []
    for x in [x for x in rows if x["tier"] == 2 and x["kind"] == "firststep"][:5]:
        p = W.V.encode(x["prompt"], W.V.STOI) + [W.V.EOS]
        g = W.V.encode(x["gold"], W.V.STOI)
        lgA = full_logits(m, torch.tensor([p], device="cuda"))
        lgB = full_logits(m, torch.tensor([p + g + [W.V.EOS]], device="cuda"))
        diffs.append(float((lgA[0][len(p) - 1] - lgB[0][len(p) - 1]).abs().max()))
    out["2"]["logit_AB_maxdiff"] = round(max(diffs), 10)
    return out


def main():
    rows, _ = W.load_anchors20()
    obj = {"experiment": "P0.21 泄漏修复 gate（因果写入）",
           "ckpt": os.path.basename(CKPT), "chunk": W.CHUNK,
           "note": "A/B 同一 EOS 位置；causal_write=False 复现 P0.20，True 为修复后"}
    for tag, cw in (("before_causal_write_False", False), ("after_causal_write_True", True)):
        m, cfg, step, miss, unexp = W.V.build(CKPT, {"causal_write": cw})
        obj[tag] = {"causal_write": cw, "tiers": measure(m, rows)}
    bef = obj["before_causal_write_False"]["tiers"]
    aft = obj["after_causal_write_True"]["tiers"]
    fixed = all(aft[k]["gap"] < 0.01 for k in ("0", "2", "29")) and \
        aft["2"]["logit_AB_maxdiff"] < 1e-4
    obj["comparison"] = {
        "gap_before": {k: bef[k]["gap"] for k in ("0", "2", "29")},
        "gap_after": {k: aft[k]["gap"] for k in ("0", "2", "29")},
        "eos_before": bef["0"]["eos_prob_A"], "eos_after": aft["0"]["eos_prob_A"],
        "tf_em_before": bef["2"]["TF_EM_B"], "tf_em_after": aft["2"]["TF_EM_B"],
        "ce_before": bef["2"]["TF_CE"], "ce_after": aft["2"]["TF_CE"],
    }
    obj["verdict"] = "LEAK_FIXED" if fixed else "LEAK_UNFIXED"
    json.dump(obj, open(os.path.join(RUNS, "v2_p0_21_leak_gate.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"verdict": obj["verdict"],
                      "before": obj["comparison"]["gap_before"],
                      "after": obj["comparison"]["gap_after"],
                      "eos": [obj["comparison"]["eos_before"],
                              obj["comparison"]["eos_after"]],
                      "logit_diff_after": aft["2"]["logit_AB_maxdiff"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
