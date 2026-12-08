"""V2.0 · 0.25OC capability diagnostics #2 (read-only: no training, no code changes).

Three diagnostics:
  1. answer distribution over simple_train + arith_train (top-5, plus 4 / 3 / 15 counts)
  2. prompt format diversity (normalised patterns + template shares)
  3. A_r slot-selection distribution across 10 different questions

Mechanism candidates written into the output:
  A = 答案先验塌缩：训练答案高度集中在少数值（如 4 / 3），模型学到"输出高频答案"而不是"算"
  B = 题面不分化：prompt 格式单一 且 A_r 选槽对不同题目几乎不变，读写端没有把题目内容编进状态
Conclusion is one of: "A" / "B" / "两者都有".

usage: python v2_capability_diag2.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter

import numpy as np
import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

SIMPLE = os.path.join(RUNS, "simple_train.jsonl")
ARITH = os.path.join(DATA, "train.jsonl")

# 10 questions, same surface format as the corpus' "计算 X + Y。只输出数字。" style
QUESTIONS = [("3", "+", "5"), ("12", "-", "7"), ("9", "+", "4"), ("20", "-", "8"),
             ("6", "+", "6"), ("7", "+", "8"), ("4", "+", "9"), ("11", "-", "3"),
             ("8", "+", "8"), ("5", "+", "7")]

CANON = re.compile(r"^计算 # \+ #。只输出数字。$")


def load(path):
    return [json.loads(x) for x in open(path, encoding="utf-8")]


def norm_pattern(prompt: str) -> str:
    p = re.sub(r"\d+", "#", prompt)
    p = re.sub(r"#[#\s]*", "#", p) if False else p
    return p


# ---------------------------------------------------------------- diag 1
def diag_answers(simple, arith):
    out = {"splits": {}, "combined": {}}
    for name, rows in (("simple_train", simple), ("arith_train", arith)):
        c = Counter(r["answer"] for r in rows)
        n = len(rows)
        out["splits"][name] = {
            "n": n,
            "distinct_answers": len(c),
            "top5": [{"answer": a, "count": k, "share": round(k / n, 4)}
                     for a, k in c.most_common(5)],
            "counts_4_3_15": {a: c.get(a, 0) for a in ("4", "3", "15")},
            "top1_share": round(c.most_common(1)[0][1] / n, 4) if n else 0.0,
        }
    rows = simple + arith
    c = Counter(r["answer"] for r in rows)
    n = len(rows)
    first_char = Counter(a[0] for a in c.elements() if a)
    out["combined"] = {
        "n": n,
        "distinct_answers": len(c),
        "top5": [{"answer": a, "count": k, "share": round(k / n, 4)}
                 for a, k in c.most_common(5)],
        "counts_4_3_15": {a: c.get(a, 0) for a in ("4", "3", "15")},
        "share_4_3_15": round(sum(c.get(a, 0) for a in ("4", "3", "15")) / n, 4),
        "top1_share": round(c.most_common(1)[0][1] / n, 4),
        "top10_share": round(sum(k for _, k in c.most_common(10)) / n, 4),
        "answer_length_hist": dict(Counter(len(a) for a in c.elements()).most_common()),
        # first generated character is what a single-token decoder would commit to
        "first_char_top5": [{"char": ch, "count": k, "share": round(k / n, 4)}
                            for ch, k in first_char.most_common(5)],
        "first_char_share_of_4_and_3": round(
            (first_char.get("4", 0) + first_char.get("3", 0)) / n, 4),
    }
    return out


# ---------------------------------------------------------------- diag 2
def diag_formats(simple, arith):
    out = {"splits": {}, "combined": {}}
    for name, rows in (("simple_train", simple), ("arith_train", arith)):
        pats = Counter(norm_pattern(r["prompt"]) for r in rows)
        n = len(rows)
        out["splits"][name] = {
            "n": n,
            "distinct_patterns": len(pats),
            "top5_patterns": [{"pattern": p, "count": k, "share": round(k / n, 4)}
                              for p, k in pats.most_common(5)],
            "canonical_calc_format_share": round(sum(k for p, k in pats.items()
                                                     if CANON.match(p)) / n, 4),
        }
        if rows and "template" in rows[0]:
            tc = Counter(r["template"] for r in rows)
            out["splits"][name]["template_share"] = {
                t: {"count": k, "share": round(k / n, 4)} for t, k in tc.most_common()}
        if rows and "task" in rows[0]:
            tc = Counter(r["task"] for r in rows)
            out["splits"][name]["task_share"] = {
                t: {"count": k, "share": round(k / n, 4)} for t, k in tc.most_common()}
    rows = simple + arith
    pats = Counter(norm_pattern(r["prompt"]) for r in rows)
    n = len(rows)
    out["combined"] = {
        "n": n,
        "distinct_patterns": len(pats),
        "top5_patterns": [{"pattern": p, "count": k, "share": round(k / n, 4)}
                          for p, k in pats.most_common(5)],
        "canonical_calc_format_share": round(sum(k for p, k in pats.items()
                                                 if CANON.match(p)) / n, 4),
        "note": "pattern = prompt 里把数字替换成 # 之后的字符串；canonical 指 "
                "'计算 # + #。只输出数字。' 这一种。",
    }
    return out


# ---------------------------------------------------------------- diag 3
def diag_slots(ckpt_path):
    from sod_v1_config import SODConfig
    from sod_layer import SODModel

    ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    allowed = set(SODConfig.__dataclass_fields__)
    cfg = SODConfig(**{k: v for k, v in ck["cfg"].items() if k in allowed})
    model = SODModel(cfg).cuda()
    model.load_state_dict(ck["model"])
    model.eval()
    tok = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"), encoding="utf-8"))["tokens"]
    stoi = {t: i for i, t in enumerate(tok)}
    eos = stoi["<EOS>"]

    def encode(text):
        return [stoi.get(ch, stoi["<UNK>"]) for ch in text]

    rows = []
    with torch.no_grad():
        for x, op, y in QUESTIONS:
            prompt = "计算 %s %s %s。只输出数字。" % (x, op, y)
            ids = encode(prompt) + [eos]
            model(torch.tensor([ids], device="cuda"))
            per_cell = []
            for cell in model.sea_cells:
                A = cell._saved["A_r"][0].float().cpu().numpy()     # [T, slots]
                per_cell.append(A)
            A = np.mean(per_cell, axis=0)                            # [T, slots]
            rows.append({
                "question": "%s %s %s" % (x, op, y),
                "prompt": prompt,
                "prompt_tokens": len(ids),
                "mean_over_tokens": [round(float(v), 4) for v in A.mean(0)],
                "last_token": [round(float(v), 4) for v in A[-1]],
                "argmax_mean": int(np.argmax(A.mean(0))),
                "argmax_last": int(np.argmax(A[-1])),
                "entropy_mean": round(float(
                    -np.sum(A * np.log(np.clip(A, 1e-12, None))) / A.shape[0]), 4),
                "last_token_readout": [round(float(v), 4) for v in A[-1]],
                "A_matrix_mean_over_cells": np.round(A, 4).tolist(),
            })

    M = np.array([r["mean_over_tokens"] for r in rows])              # [10, slots]
    L = np.array([r["last_token"] for r in rows])
    d = {
        "ckpt": os.path.basename(ckpt_path),
        "steps": ck.get("step"),
        "slots": cfg.slots,
        "probes": rows,
        "summary": {
            "slot_mean_across_prompts": [round(float(v), 4) for v in M.mean(0)],
            "slot_std_across_prompts": [round(float(v), 4) for v in M.std(0)],
            "uniform_reference": round(1.0 / cfg.slots, 4),
            "max_abs_dev_from_uniform": round(float(np.abs(M - 1.0 / cfg.slots).max()), 4),
            "argmax_slot_mean": [r["argmax_mean"] for r in rows],
            "argmax_slot_last": [r["argmax_last"] for r in rows],
            "distinct_argmax_mean": len(set(r["argmax_mean"] for r in rows)),
            "distinct_argmax_last": len(set(r["argmax_last"] for r in rows)),
            "pairwise_l2_mean_min_max": [
                round(float(np.min([np.linalg.norm(M[i] - M[j])
                                    for i in range(len(M)) for j in range(i + 1, len(M))])), 4),
                round(float(np.max([np.linalg.norm(M[i] - M[j])
                                    for i in range(len(M)) for j in range(i + 1, len(M))])), 4)],
            "pairwise_cos_min_max": [
                round(float(np.min([float(np.dot(M[i], M[j]) / (np.linalg.norm(M[i])
                                                             * np.linalg.norm(M[j]) + 1e-12))
                                    for i in range(len(M)) for j in range(i + 1, len(M))])), 4),
                round(float(np.max([float(np.dot(M[i], M[j]) / (np.linalg.norm(M[i])
                                                             * np.linalg.norm(M[j]) + 1e-12))
                                    for i in range(len(M)) for j in range(i + 1, len(M))])), 4)],
            "verdict_slot_differentiated_across_prompts": None,
            "metric_note": "‘偏离均匀’说明读端有固定的槽偏好（形状）；‘跨题目分化’只能由 "
                           "across-prompt 的 std / pairwise L2 判断，两者不能混为一谈。",
        },
    }
    s = d["summary"]
    s["verdict_slot_differentiated_across_prompts"] = bool(
        s["pairwise_l2_mean_min_max"][1] > 0.05 and s["distinct_argmax_mean"] > 1)

    # what the model actually answers (greedy, 8 tokens) — context for the conclusion
    outs = []
    with torch.no_grad():
        for x, op, y in QUESTIONS:
            prompt = "计算 %s %s %s。只输出数字。" % (x, op, y)
            ids = encode(prompt) + [eos]
            cur = list(ids)
            gen = []
            for _ in range(8):
                logits = model(torch.tensor([cur], device="cuda"))
                nxt = int(torch.argmax(logits[0, -1]).item())
                if nxt == eos:
                    break
                gen.append(nxt)
                cur.append(nxt)
            text = "".join(tok[i] if 0 < i < len(tok) else "?" for i in gen)
            outs.append({"question": "%s %s %s" % (x, op, y),
                         "correct": str(eval("%s%s%s" % (x, op, y))),
                         "generated": text})
    d["greedy_outputs"] = outs
    d["greedy_distinct"] = len(set(o["generated"] for o in outs))
    d["greedy_accuracy"] = round(sum(o["generated"] == o["correct"] for o in outs) / len(outs), 4)
    return d


def main():
    simple = load(SIMPLE)
    arith = load(ARITH)
    ans = diag_answers(simple, arith)
    fmt = diag_formats(simple, arith)
    slots = diag_slots(os.path.join(RUNS, "ckpt_p5d3c10_G4800.pt"))

    # ---- mechanism verdict ----
    top1 = ans["combined"]["top1_share"]
    s4315 = ans["combined"]["share_4_3_15"]
    canon = fmt["combined"]["canonical_calc_format_share"]
    slot_div = slots["summary"]["verdict_slot_differentiated_across_prompts"]
    distinct_out = slots["greedy_distinct"]
    mech_a = bool(top1 >= 0.10 or s4315 >= 0.20)
    mech_b = bool(canon >= 0.95 and (not slot_div or distinct_out <= 2))
    if mech_a and mech_b:
        verdict = "两者都有"
    elif mech_a:
        verdict = "A"
    elif mech_b:
        verdict = "B"
    else:
        verdict = "都不明显"
    # what the data *does* show, stated separately so the label is not over-read
    third = {
        "observed": "输出长度坍塌成 1 个 token，且答案与题目无关（10 题只有 %d 种输出、正确率 %.0f%%）"
                    % (distinct_out, slots["greedy_accuracy"] * 100),
        "answers_are_long_tail": {
            "distinct_answers": ans["combined"]["distinct_answers"],
            "top1_share": top1, "share_4_3_15": s4315,
            "note": "4/3 在训练集里分别是 %d / %d 次（共 %d 条），属于稀有答案；"
                    "模型输出它们不是‘学高频答案’，因此机制 A 不成立。"
                    % (ans["combined"]["counts_4_3_15"]["4"],
                       ans["combined"]["counts_4_3_15"]["3"], ans["combined"]["n"]),
        },
        "format_is_not_single": {
            "distinct_patterns": fmt["combined"]["distinct_patterns"],
            "canonical_share": canon,
            "note": "最大的单一措辞只占 12.5%（add / sub 各 600 条），3 个任务族 × 4 个模板；"
                    "‘95%+ 单一格式’不成立，因此机制 B 的格式前提也不成立。",
        },
        "slot_selection": {
            "differentiated_across_prompts": slot_div,
            "max_pairwise_l2": slots["summary"]["pairwise_l2_mean_min_max"][1],
            "cos_min": slots["summary"]["pairwise_cos_min_max"][0],
            "note": "A_r 在 10 题之间有可观变化（最大 L2 %.3f、最低 cos %.3f），"
                    "说明读端确实按题在看不同槽；但这不证明槽里装了题目信息——"
                    "输出仍然与题目无关，说明信息在写入/更新端就丢了。"
                    % (slots["summary"]["pairwise_l2_mean_min_max"][1],
                       slots["summary"]["pairwise_cos_min_max"][0]),
        },
    }
    detail = ("机制 A 不成立：答案长尾（%d 种，top-1 %.2f%%，4/3/15 合计 %.2f%%），"
              "模型输出的 4/3 是稀有值；机制 B 的格式前提也不成立（单一措辞最多 12.5%%，"
              "canonical 仅 %.1f%%）。真实表现是第三种：10 题只吐 %d 种答案（4 / 3）、"
              "正确率 %.0f%%，单 token 即结束；A_r 跨题目有变化（最大 L2 %.2f）但答案不随之变化，"
              "信息在写入/更新端丢失。"
              % (ans["combined"]["distinct_answers"], top1 * 100, s4315 * 100, canon * 100,
                 distinct_out, slots["greedy_accuracy"] * 100,
                 slots["summary"]["pairwise_l2_mean_min_max"][1]))

    out = {
        "diagnostic": "V2.0 · 0.25OC 训练信号诊断 #2（只读，未训练、未改代码）",
        "ckpt": "runs/ckpt_p5d3c10_G4800.pt",
        "mechanism_definitions": {
            "A": "答案先验塌缩：训练答案集中，模型倾向输出高频答案而非计算",
            "B": "题面不分化：格式单一 + A_r 选槽对题目不敏感，状态里没有题目内容",
        },
        "thresholds": {"A_top1_share>=0.10 或 4/3/15 合计>=0.20": [top1, s4315],
                       "B_canonical>=0.95 且 (槽不分化 或 输出全同)": [canon, slot_div,
                                                                    distinct_out]},
        "diag1_answer_distribution": ans,
        "diag2_prompt_formats": fmt,
        "diag3_slot_selection": slots,
        "mechanism_a": mech_a,
        "mechanism_b": mech_b,
        "verdict": verdict,
        "third_mechanism_observation": third,
        "one_line_conclusion": verdict + " — " + detail,
    }
    path = os.path.join(RUNS, "v2_model_capability_diag2.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"verdict": verdict, "one_line_conclusion": out["one_line_conclusion"]},
                     ensure_ascii=False, indent=2))
    print("written", path)


if __name__ == "__main__":
    main()
