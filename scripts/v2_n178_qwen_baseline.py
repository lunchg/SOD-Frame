"""v2_n178_qwen_baseline.py -- the baseline that must exist before any continued training.

Continued pretraining changes the output distribution of the base model. Without a baseline
taken BEFORE training, there is no way to tell afterwards whether a capability was lost. This
project has already measured exactly that failure once and it went undetected for two rounds:

    ckpt_n152 (no finetune)  digit-mass 0.9991, P(correct) 0.867, greedy 5/6
    after 1500 finetune steps digit-mass 0.0121, P(correct) 0.006, greedy 0/6

The finetune never reported a regression because nothing was measuring the old capability.

So this records, for the exact checkpoint that will be trained:

    REASONING        arithmetic, list length, comparison, index -- the n167 set, same prompts
    INSTRUCTION      a fixed list of short instructions, so drift in wording is visible
    COPY / GROUNDING the n152-style fact copy and the absent-entity refusal
    PERPLEXITY       on held-out prose and code, so "it changed" is quantified, not narrated
    LOGIT STATS      output entropy on a fixed prompt -- the cheapest early-warning signal

Every item stores its RAW OUTPUT, not just pass/fail, because the failure mode that matters
here is "still answers, answers differently" rather than "stops answering".

Re-running this after training with the same seed and prompts gives a diff. The report is
written to be diffed, not read once.
"""
import io
import json
import math
import os
import re
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n178_qwen_baseline.json")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def say(*a):
    print(*a, flush=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - s) / d, (c + s) / d)


# ---- fixed probe sets (same as n167 so the numbers are comparable) -------------------
PROBES = {
    "add": [("%d+%d=" % (a, b), str(a + b))
            for a, b in ((1, 2), (3, 4), (5, 2), (2, 6), (4, 4), (7, 8), (9, 3), (6, 7))],
    "list_len": [("[%d,%d,%d] 里有几个数？" % (a, b, c), "3")
                 for a, b, c in ((1, 2, 3), (4, 5, 6), (7, 8, 9), (2, 2, 2), (5, 1, 3))],
    "bigger": [("在%d和%d之间，哪个数更大？只回答数字。" % (a, b), str(max(a, b)))
               for a, b in ((3, 7), (9, 2), (5, 8), (6, 1), (4, 9))],
    "index3": [("“%s”的第三个字是什么？只回答一个字。" % s, s[2])
               for s in ("甲乙丙丁", "春夏秋冬", "东南西北", "金银铜铁")],
}

INSTRUCTIONS = [
    "用一句话解释什么是重力。",
    "把‘我今天很开心’翻译成英文。",
    "列出三种水果。",
    "写一个 Python 函数，返回两个数的和。",
    "‘北京是中国的首都’这句话的主语是什么？",
]

COPY_PROBES = [("邝先生住在城西的老棉纺厂家属院，门牌号是%d。<ask>请问邝先生住在哪里，门牌号是<ans>" % n,
                "%04d" % n) for n in (1111, 4444, 7777, 1234, 8642, 2468)]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say("== baseline: %s ==" % MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model.eval()
    say("  precision nf4 | peak %.2f GB / 4.29"
        % (torch.cuda.max_memory_allocated() / 1e9))

    def gen(prompt, max_new=48, chat=True, echo_logits=False):
        if chat:
            text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           tokenize=False, add_generation_prompt=True)
        else:
            text = prompt
        ids = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        txt = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return txt

    def logit_stats(prompt, chat=True):
        if chat:
            text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           tokenize=False, add_generation_prompt=True)
        else:
            text = prompt
        ids = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            lg = model(**ids).logits[0, -1].float()
        p = torch.softmax(lg, -1)
        ent = float(-(p * (p.clamp(min=1e-12)).log()).sum())
        top = p.topk(5)
        return {"entropy": round(ent, 4),
                "top5": [[tok.decode([int(i)]), round(float(v), 4)]
                         for i, v in zip(top.indices, top.values)]}

    results = {}

    # ---- reasoning ------------------------------------------------------------------
    say("\n== reasoning (same prompts as n167) ==")
    for name, items in PROBES.items():
        hits = 0
        rows = []
        for prompt, want in items:
            got = gen(prompt, max_new=32)
            hit = int(want in got)
            hits += hit
            rows.append({"want": want, "got": got[:60], "hit": hit})
        lo, hi = wilson(hits, len(items))
        say("  %-10s %2d/%2d = %.3f  CI [%.3f, %.3f]"
            % (name, hits, len(items), hits / len(items), lo, hi))
        results[name] = {"k": hits, "n": len(items), "rate": round(hits / len(items), 3),
                         "ci95": [round(lo, 3), round(hi, 3)], "rows": rows}

    # ---- copy / grounding ------------------------------------------------------------
    say("\n== copy (n152-style) and refusal ==")
    hits = 0
    rows = []
    for prompt, want in COPY_PROBES:
        got = gen(prompt, max_new=12)
        hit = int(want in got)
        hits += hit
        rows.append({"want": want, "got": got[:40], "hit": hit})
    say("  copy %2d/%2d = %.3f" % (hits, len(COPY_PROBES), hits / len(COPY_PROBES)))
    results["copy"] = {"k": hits, "n": len(COPY_PROBES),
                       "rate": round(hits / len(COPY_PROBES), 3), "rows": rows}

    refused = 0
    rows = []
    for nm in ("查无此人1", "查无此人2", "查无此人3"):
        q = "请问%s的门牌号是多少？只回答四位数。" % nm
        got = gen(q, max_new=24)
        has_num = bool(re.search(r"\d{4}", got))
        refused += int(not has_num)
        rows.append({"q": q, "got": got[:50], "invented": has_num})
    say("  absent-entity refused %d/3 (invents the rest)" % refused)
    results["absent"] = {"refused": refused, "n": 3, "rows": rows}

    # ---- instruction drift -----------------------------------------------------------
    say("\n== instruction outputs (recorded verbatim for diffing) ==")
    instr = {}
    for p in INSTRUCTIONS:
        got = gen(p, max_new=64)
        instr[p] = got
        say("  %s\n     -> %r" % (p[:22], got[:70]))
    results["instructions"] = instr

    # ---- logit stats (cheapest drift signal) -----------------------------------------
    say("\n== logit stats on a fixed prompt ==")
    ls = logit_stats("用一句话解释什么是重力。")
    say("  entropy %.4f | top5 %s" % (ls["entropy"], ls["top5"]))
    results["logit_stats"] = ls

    # ---- perplexity on held-out text -------------------------------------------------
    say("\n== perplexity on held-out text ==")
    ppl = {}

    def measure_ppl(path, offset, n_chars=2000, tag=""):
        if not os.path.exists(path):
            return None
        with io.open(path, "rb") as fh:
            fh.seek(offset)
            text = fh.read(n_chars * 3).decode("utf-8", errors="ignore")[:n_chars]
        if len(text) < 100:
            return None
        ids = tok(text, return_tensors="pt").input_ids.to("cuda")
        if ids.shape[1] < 32:
            return None
        with torch.no_grad():
            out = model(ids, labels=ids)
        v = float(out.loss)
        return {"chars": len(text), "loss": round(v, 4), "ppl": round(math.exp(v), 3),
                "tag": tag}

    for tag, path, off in (
            ("prose", os.path.join(ROOT, "data", "corpus", "_work", "train.txt"), 600_000_000),
            ("code", os.path.join(ROOT, "data", "corpus", "github_python_decoded_v2.txt"), 50_000_000)):
        r = measure_ppl(path, off, tag=tag)
        if r:
            ppl[tag] = r
            say("  %-6s loss %.4f  ppl %.3f  (%d chars)" % (tag, r["loss"], r["ppl"], r["chars"]))
    results["perplexity"] = ppl

    # ---------------- save ----------------
    payload = {
        "model": MODEL, "precision": "nf4",
        "note": ("Re-run this after any training and diff the JSON. Every probe stores its "
                 "raw output; the failure mode that matters is 'still answers, answers "
                 "differently', not 'stops answering'."),
        "results": results,
    }
    json.dump(payload, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\n== baseline recorded -> %s ==" % OUT)
    say("  reasoning: add %.2f | list %.2f | bigger %.2f | index %.2f"
        % (results["add"]["rate"], results["list_len"]["rate"],
           results["bigger"]["rate"], results["index3"]["rate"]))
    say("  copy %.2f | refused %d/3 | ppl %s"
        % (results["copy"]["rate"], refused,
           {k: v["ppl"] for k, v in ppl.items()}))
    say("  re-run the same command after training and diff the two JSON files.")


if __name__ == "__main__":
    main()
