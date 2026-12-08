"""P3a baselines on dev (no test): token-CoT and direct-answer, original Qwen2.5-0.5B-Instruct.

Batched greedy via HF generate (do_sample=False). The CoT prompt asks for at most three
sentences of reasoning then a final line "答案：<answer>"; direct uses the original prompt.
Answer extraction: last "答案：" line, else the last number/list in the text (lenient).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")

COT_SUFFIX = " 请用不超过三句话写出关键推理，最后一行只写：答案："


def norm(s):
    s = s.strip().lower()
    s = re.sub(r"\s+", "", s)
    return s.rstrip("。.!?；;，,")


def extract_strict(text):
    cands = re.findall(r"答案[:：]\s*([^\n]+)", text)
    return cands[-1] if cands else None


def extract_lenient(text):
    s = extract_strict(text)
    if s:
        return s
    lists = re.findall(r"\[[^\[\]]*\]", text)
    if lists:
        return lists[-1]
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    if not nums:
        return text.strip().splitlines()[-1] if text.strip() else ""
    # state answers need three numbers; take the last three if there are >=3, else last one
    if len(nums) >= 3 and "," in text:
        return ",".join(nums[-3:])
    return nums[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cot", "direct"], required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--max-new", type=int, default=0)
    args = ap.parse_args()
    max_new = args.max_new or (192 if args.mode == "cot" else 24)

    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16,
                                                 local_files_only=True).to("cuda")
    model.eval()

    items = [json.loads(x) for x in open(os.path.join(DATA, args.split + ".jsonl"),
                                          encoding="utf-8")]
    correct = 0
    per_step, per_task = {}, {}
    lat, ntok = [], []
    samples = []
    total_t0 = time.time()

    for start in range(0, len(items), args.batch):
        chunk = items[start:start + args.batch]
        texts = []
        for it in chunk:
            content = it["prompt"] + (COT_SUFFIX if args.mode == "cot" else "")
            texts.append(tok.apply_chat_template([{"role": "user", "content": content}],
                                                 tokenize=False, add_generation_prompt=True))
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to("cuda") for k, v in enc.items()}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                 num_beams=1, pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000 / len(chunk)
        new = out[:, enc["input_ids"].shape[1]:]
        for j, it in enumerate(chunk):
            raw = tok.decode(new[j], skip_special_tokens=True)
            strict = extract_strict(raw)
            pred = strict if (args.mode == "cot" and strict) else (
                extract_lenient(raw) if args.mode == "cot" else raw)
            ok = norm(pred) == norm(it["answer"])
            correct += int(ok)
            per_step.setdefault(it["steps"], [0, 0])
            per_step[it["steps"]][0] += int(ok)
            per_step[it["steps"]][1] += 1
            per_task.setdefault(it["task"], [0, 0])
            per_task[it["task"]][0] += int(ok)
            per_task[it["task"]][1] += 1
            lat.append(dt)
            ntok.append(int((new[j] != tok.pad_token_id).sum()))
            samples.append({"id": it["id"], "steps": it["steps"], "task": it["task"],
                            "gold": it["answer"], "raw": raw,
                            "strict_found": strict is not None, "pred": pred, "ok": bool(ok)})

    rep = {
        "generated": "2026-11-29 (Asia/Shanghai) P3a",
        "run": "baseline_%s" % args.mode, "mode": args.mode, "split": args.split,
        "n": len(items), "max_new_tokens": max_new, "batch": args.batch,
        "prompt_style": "cot_suffix_3_sentences" if args.mode == "cot" else "original",
        "decoding": "greedy (do_sample=False, num_beams=1)",
        "accuracy": correct / len(items),
        "strict_answer_marker_rate": (sum(1 for s in samples if s["strict_found"]) / len(samples))
        if args.mode == "cot" else None,
        "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                     for k, v in sorted(per_step.items())},
        "by_task": {k: {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                    for k, v in sorted(per_task.items())},
        "latency_ms_mean": round(sum(lat) / len(lat), 2),
        "generated_tokens_mean": round(sum(ntok) / len(ntok), 2),
        "sea_steps": 0,
        "device": "cuda", "dtype": "bf16",
        "wall_s": round(time.time() - total_t0, 1),
        "samples": samples,
    }
    path = os.path.join(RUNS, "eval_p3a_%s_%s.json" % (args.mode, args.split))
    json.dump(rep, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: rep[k] for k in ("mode", "accuracy", "strict_answer_marker_rate",
                                          "by_steps", "latency_ms_mean",
                                          "generated_tokens_mean", "wall_s")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
