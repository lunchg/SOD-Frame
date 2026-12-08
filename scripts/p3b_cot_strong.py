"""P3b strong-format CoT baseline: 3 few-shot examples forcing a final '答案：X' line. Dev only."""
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

SHOTS = """示例1：
问：计算：12+7-3。只回答最终数字。
答：12+7=19；19-3=16。
答案：16

示例2：
问：列表 [3, 1, 2]。反转列表；在末尾加入5。最后列表是什么？只回答列表。
答：反转→[2, 1, 3]；加入5→[2, 1, 3, 5]。
答案：[2, 1, 3, 5]

示例3：
问：甲有4个，乙有2个，丙有1个。甲给乙2个。最后甲、乙、丙各有多少个？只回答三个数字，用逗号分隔。
答：甲给乙2个后：甲2，乙4，丙1。
答案：2,4,1

现在请回答：
问："""


def norm(s):
    s = s.strip().lower()
    s = re.sub(r"\s+", "", s)
    return s.rstrip("。.!?；;，,")


def extract_strict(text):
    m = re.findall(r"答案[:：]\s*([^\n]+)", text)
    return m[-1].strip() if m else None


def extract_lenient(text, task):
    s = extract_strict(text)
    if s:
        return s
    if task == "state":
        nums = re.findall(r"-?\d+", text)
        if len(nums) >= 3:
            return ",".join(nums[-3:])
    if task == "list":
        lists = re.findall(r"\[[^\[\]]*\]", text)
        if lists:
            return lists[-1]
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--max-new", type=int, default=192)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16,
                                                 local_files_only=True).to("cuda")
    model.eval()
    items = [json.loads(x) for x in open(os.path.join(DATA, args.split + ".jsonl"),
                                          encoding="utf-8")]

    samples, lat, ntok = [], [], []
    per_step, per_task = {}, {}
    correct = 0
    strict_n = 0
    t0 = time.time()
    for start in range(0, len(items), args.batch):
        chunk = items[start:start + args.batch]
        texts = []
        for it in chunk:
            content = SHOTS + it["prompt"] + "\n答："
            texts.append(tok.apply_chat_template([{"role": "user", "content": content}],
                                                 tokenize=False, add_generation_prompt=True))
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to("cuda") for k, v in enc.items()}
        torch.cuda.synchronize()
        tt = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                                 num_beams=1, pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - tt) * 1000 / len(chunk)
        new = out[:, enc["input_ids"].shape[1]:]
        for j, it in enumerate(chunk):
            raw = tok.decode(new[j], skip_special_tokens=True)
            strict = extract_strict(raw)
            pred = strict if strict is not None else extract_lenient(raw, it["task"])
            ok = norm(pred) == norm(it["answer"])
            correct += int(ok)
            strict_n += int(strict is not None)
            per_step.setdefault(it["steps"], [0, 0]); per_step[it["steps"]][0] += int(ok); per_step[it["steps"]][1] += 1
            per_task.setdefault(it["task"], [0, 0]); per_task[it["task"]][0] += int(ok); per_task[it["task"]][1] += 1
            lat.append(dt)
            ntok.append(int((new[j] != tok.pad_token_id).sum()))
            samples.append({"id": it["id"], "steps": it["steps"], "task": it["task"],
                            "gold": it["answer"], "raw": raw, "strict": strict is not None,
                            "pred": pred, "ok": bool(ok)})
    rep = {
        "generated": "2026-11-29 (Asia/Shanghai) P3b",
        "run": "baseline_cot_strong", "mode": "cot_strong", "split": args.split,
        "n": len(items), "shots": 3, "max_new_tokens": args.max_new,
        "decoding": "greedy (do_sample=False)",
        "accuracy_lenient": correct / len(items),
        "accuracy_strict": strict_n and (sum(1 for s in samples if s["strict"] and s["ok"]) / len(items)),
        "strict_answer_marker_rate": strict_n / len(items),
        "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                     for k, v in sorted(per_step.items())},
        "by_task": {k: {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                    for k, v in sorted(per_task.items())},
        "latency_ms_mean": round(sum(lat) / len(lat), 2),
        "generated_tokens_mean": round(sum(ntok) / len(ntok), 2),
        "wall_s": round(time.time() - t0, 1),
        "samples": samples,
    }
    json.dump(rep, open(os.path.join(RUNS, "eval_p3b_cot_strong_%s.json" % args.split),
                        "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: rep[k] for k in ("accuracy_lenient", "accuracy_strict",
                                          "strict_answer_marker_rate", "by_steps",
                                          "latency_ms_mean", "generated_tokens_mean",
                                          "wall_s")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
