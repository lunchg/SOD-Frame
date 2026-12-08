"""n167: does the actual layer-1 candidate have reasoning, and where does our chain attach?

Every reasoning measurement so far (n160, n161, n165) was on the project's own 15.5M
character-level model, which scored 0.000 on everything. That model is the architecture's
prototype, NOT the layer 1 the owner described. Layer 1 is "pretrained dialogue + code
capability", and Qwen2.5-1.5B-Instruct is already in the local HF cache.

This matters because the whole question "how do we get real reasoning, and where does our
chain attach" has a different answer depending on whether layer 1 can already reason:

  if Qwen scores well on reasoning, the chain's job is NOT to substitute for reasoning --
  it is to supply what the base cannot do (address a 1M context, fetch ground truth, refuse)

  if Qwen also fails on these, the chain is doing the reasoning work and needs a different
  design

Same five task families as n161, so the numbers are directly comparable to the 0.000 rows
already on record. 4-bit quantisation so it fits in 4.29 GB; the report states the precision,
because quantisation can cost accuracy and this is a measurement of the model as it will
actually be deployed.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n167_qwen_reasoning.json")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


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


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say("== loading %s in 4-bit ==" % MODEL)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model.eval()
    load_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    say("  loaded in %.1f s | peak VRAM %.2f GB of 4.29" % (load_s, peak))

    def ask(prompt, max_new=48):
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    # ---- the five families, same shape as n161 so the rows line up -------------------
    tests = {}
    tests["add"] = [("%d+%d=" % (a, b), str(a + b))
                    for a, b in ((1, 2), (3, 4), (5, 2), (2, 6), (4, 4),
                                 (7, 8), (9, 3), (6, 7), (8, 9), (2, 9))]
    tests["add_copy"] = [("%d+%d=%d，那么 %d+%d=" % (a, b, a + b, a, b), str(a + b))
                         for a, b in ((1, 2), (3, 4), (5, 2), (2, 6), (4, 4),
                                      (7, 8), (9, 3), (6, 7), (8, 9), (2, 9))]
    tests["list_len"] = [("[%d,%d,%d] 里有几个数？" % (a, b, c), "3")
                         for a, b, c in ((1, 2, 3), (4, 5, 6), (7, 8, 9), (2, 2, 2),
                                         (5, 1, 3), (9, 4, 7), (8, 8, 1), (3, 6, 2))]
    tests["bigger"] = [("在%d和%d之间，哪个数更大？只回答数字。" % (a, b), str(max(a, b)))
                       for a, b in ((3, 7), (9, 2), (5, 8), (6, 1), (4, 9),
                                    (2, 5), (8, 3), (1, 6))]
    tests["index3"] = [("“%s”的第三个字是什么？只回答一个字。" % s, s[2])
                       for s in ("甲乙丙丁", "春夏秋冬", "东南西北", "金银铜铁",
                                 "风雨雷电", "山川河流")]

    # ---- two-hop chain task, the one n165 built a chain for ---------------------------
    districts = {"甲区": "东街", "乙区": "西街", "丙区": "南街", "丁区": "北街"}
    people = {"张三": "甲区", "李四": "乙区", "王五": "丙区", "赵六": "丁区"}
    hop = []
    for person, d in people.items():
        hop.append(("事实：%s住在%s，%s的邮局在%s。\n问题：%s应该去哪个邮局的街？只回答街名。"
                    % (person, d, d, districts[d], person), districts[d]))
    tests["two_hop"] = hop
    # the same facts with the answer adjacent, to test the copy shortcut
    hop_adj = []
    for person, d in people.items():
        hop_adj.append(("事实：%s住在%s，%s的邮局在%s。\n问题：%s的邮局在哪条街？只回答街名。"
                        % (person, d, d, districts[d], person), districts[d]))
    tests["two_hop_adjacent"] = hop_adj

    # ---- long-context probe: the project's actual claim is 1M context ----------------
    say("\n  (also probing whether it uses a fact placed far from the question)")
    filler = "这是一段无关的说明文字。" * 200
    far = []
    for person, d in list(people.items())[:4]:
        prompt = ("有这样一个事实：%s住在%s，门牌号是7321。\n%s\n问题：%s的门牌号是多少？只回答数字。"
                  % (person, d, filler, person))
        far.append((prompt, "7321"))
    tests["long_ctx_lookup"] = far

    results = {}
    for name, items in tests.items():
        hits = 0
        samples = []
        for prompt, want in items:
            got = ask(prompt)
            hit = int(want in got)
            hits += hit
            if len(samples) < 3:
                samples.append({"want": want, "got": got[:40]})
        n = len(items)
        lo, hi = wilson(hits, n)
        say("  %-20s %2d/%2d = %.3f  CI [%.3f, %.3f]"
            % (name, hits, n, hits / n, lo, hi))
        for s in samples:
            say("        want %-10s got %r" % (s["want"], s["got"]))
        results[name] = {"k": hits, "n": n, "rate": round(hits / n, 3),
                         "ci95": [round(lo, 3), round(hi, 3)], "samples": samples}

    # ---------------- verdict ----------------
    say("\n== reading ==")
    say("  for comparison, the project's own 15.5M model scored 0.000 on every one of these")
    say("  (n160/n161). A large gap means layer 1 already reasons and the chain's job is")
    say("  different from what it looked like on the prototype.")
    easy = [k for k in ("add", "bigger", "list_len", "index3") if k in results]
    avg = sum(results[k]["rate"] for k in easy) / len(easy) if easy else 0.0
    hop_r = results.get("two_hop", {}).get("rate", 0)
    lc = results.get("long_ctx_lookup", {}).get("rate", 0)
    say("  basic reasoning mean over %s: %.3f" % (", ".join(easy), avg))
    say("  two-hop reasoning: %.3f | long-context lookup: %.3f" % (hop_r, lc))
    if avg > 0.6:
        verdict = ("LAYER 1 ALREADY REASONS (basic mean %.2f, two-hop %.2f). The chain is "
                   "therefore not a reasoning substitute -- it should supply what the base "
                   "cannot do: 1M addressing, ground truth, refusal. Long-context lookup "
                   "measured %.2f, which is the part to build on." % (avg, hop_r, lc))
    else:
        verdict = ("LAYER 1 DOES NOT REASON WELL EITHER (basic mean %.2f). The chain has to "
                   "carry the reasoning, and a bigger base or reasoning-distillation data is "
                   "the prerequisite." % avg)
    say("  -> %s" % verdict)

    json.dump({"model": MODEL, "precision": "nf4 4-bit", "load_s": round(load_s, 1),
               "peak_gb": round(peak, 2), "results": results, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
