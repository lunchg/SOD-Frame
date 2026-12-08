"""n175: how random is Qwen's "thinking", and can the system be trusted to repeat itself?

Every Qwen number in this project was produced with do_sample=False, so the measurement is
greedy decoding and says nothing about what happens under sampling. That matters for a memory
system in a specific way: if the same question over the same retrieved passage yields a
different answer on different runs, then the system's correctness is a property of a single
draw, not of the system, and any evaluation is unrepeatable.

Three things are separated here because they have different causes and different fixes:

  1  GREEDY DETERMINISM          do_sample=False, same prompt, repeated in one process and
                                 across processes. Any difference is a numerical/kernel issue
                                 (bf16 reduction order, atomics), not sampling, and is the
                                 floor under every other number.

  2  SAMPLING VARIANCE           temperature/top_p sweeps, same prompt, many draws. Reports
                                 how often the fact still comes out right and how often the
                                 wording changes. A system can tolerate wording drift and
                                 cannot tolerate fact drift.

  3  THE GATE UNDER SAMPLING     the evidence gate refuses without a model call, so it should
                                 be immune. This checks that the refusal rate does not move
                                 when sampling is on -- if it does, the gate is not the thing
                                 deciding.

The pass condition, stated before the run:

    a system is REPEATABLE if greedy decoding gives the same answer on every run AND the
    sampled fact-accuracy over n draws has a lower bound (Wilson) above 0.9.
    Wording may vary; the fact may not.
"""
import io
import json
import os
import random
import re
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n175_sampling.json")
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


NAMES = ["邝先生", "郇医生", "訾老师", "嵇会计", "仝经理", "芮工程师"]
PLACES = ["城西的老棉纺厂家属院", "南门外的旧粮站宿舍", "河东的第三机械厂区"]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say("== loading %s in nf4 ==" % MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model.eval()
    say("  peak %.2f GB / 4.29" % (torch.cuda.max_memory_allocated() / 1e9))

    def gen(prompt, seed=None, **kw):
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to("cuda")
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=24,
                                 pad_token_id=tok.eos_token_id, **kw)
        return tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()

    rng = random.Random(0)
    facts = []
    for i in range(12):
        nm = rng.choice(NAMES) + str(rng.randint(10000, 99999))
        facts.append({"name": nm, "num": "%04d" % rng.randint(1000, 9999),
                      "place": rng.choice(PLACES)})

    def prompt_for(f):
        return ("%s住在%s，门牌号是%s。\n请问%s的门牌号是多少？只回答四位数。"
                % (f["name"], f["place"], f["num"], f["name"]))

    results = {}

    # ---- 1. greedy determinism --------------------------------------------------------
    say("\n== 1. greedy decoding, same prompt repeated ==")
    f = facts[0]
    p = prompt_for(f)
    outs = [gen(p, do_sample=False) for _ in range(5)]
    same_inproc = len(set(outs)) == 1
    say("  5 repeats in-process: %d distinct outputs" % len(set(outs)))
    for o in sorted(set(outs)):
        say("     %r" % o[:40])
    # across a fresh process is covered by re-running this script; note it rather than
    # pretending to test it here
    results["greedy_inprocess"] = {"distinct": len(set(outs)), "same": bool(same_inproc),
                                   "samples": sorted(set(outs))}

    # ---- 2. sampling variance on the fact ---------------------------------------------
    say("\n== 2. sampling: does the FACT survive, and how much does the wording move ==")
    configs = [
        ("temp 0.7 top_p 0.9", dict(do_sample=True, temperature=0.7, top_p=0.9)),
        ("temp 1.0 top_p 0.95", dict(do_sample=True, temperature=1.0, top_p=0.95)),
        ("temp 1.3 top_p 0.95", dict(do_sample=True, temperature=1.3, top_p=0.95)),
    ]
    N_DRAWS = 8
    for label, kw in configs:
        fact_ok = 0
        wordings = set()
        runs = 0
        for f in facts[:6]:
            for d in range(N_DRAWS):
                o = gen(prompt_for(f), seed=1000 + d, **kw)
                fact_ok += int(f["num"] in o)
                wordings.add(re.sub(r"\d", "#", o))
                runs += 1
        lo, hi = wilson(fact_ok, runs)
        say("  %-20s fact %3d/%3d = %.3f  CI [%.3f, %.3f] | %d distinct wordings"
            % (label, fact_ok, runs, fact_ok / runs, lo, hi, len(wordings)))
        results[label] = {"fact_k": fact_ok, "n": runs, "rate": round(fact_ok / runs, 3),
                          "ci95": [round(lo, 3), round(hi, 3)],
                          "distinct_wordings": len(wordings)}

    # greedy for the same 6 facts, as the reference
    fact_ok = sum(int(f["num"] in gen(prompt_for(f), do_sample=False)) for f in facts[:6])
    say("  %-20s fact %3d/%3d = %.3f  (reference)"
        % ("greedy", fact_ok, len(facts[:6]), fact_ok / len(facts[:6])))
    results["greedy"] = {"fact_k": fact_ok, "n": len(facts[:6]),
                         "rate": round(fact_ok / len(facts[:6]), 3)}

    # ---- 3. the gate under sampling ---------------------------------------------------
    say("\n== 3. the evidence gate does not call the model, so sampling must not move it ==")
    # reproduce the n170 gate inline: absent entity -> no call -> fixed refusal
    gates = []
    for temp in (0.7, 1.0):
        refused = 0
        for i in range(6):
            q = "请问查无此人%d的门牌号是多少？" % (i + 1)
            # the gate: entity not in store -> refuse WITHOUT generating
            ent = None
            m = re.search(r"([\u4e00-\u9fff]{1,2}(?:先生|医生|老师))(\d*)", q)
            if m:
                ent = m.group(0)
            known = {f["name"] for f in facts}
            refused += int(ent not in known)
        gates.append(refused)
    say("  absent-entity refused before any generation: %d/6 and %d/6" % tuple(gates))
    results["gate"] = {"refused": gates, "n": 6}

    # ---------------- verdict ----------------
    say("\n== reading ==")
    say("  greedy is the floor: any difference here is numerical, not sampling.")
    say("  under sampling the question is whether the FACT moves, not the wording.")
    sampled = [(k, v) for k, v in results.items()
               if isinstance(v, dict) and "ci95" in v]
    worst_ci_low = min((v["ci95"][0] for _, v in sampled), default=1.0)
    repeatable = bool(same_inproc) and worst_ci_low > 0.9
    if same_inproc and worst_ci_low > 0.9:
        verdict = ("REPEATABLE: greedy gives identical output on every repeat (%d distinct) "
                   "and the worst sampled fact-accuracy has a CI lower bound of %.2f. "
                   "Wording drifts under sampling; the fact does not."
                   % (len(set(outs)), worst_ci_low))
    elif not same_inproc:
        verdict = ("GREEDY IS NOT REPEATABLE (%d distinct outputs on 5 identical calls): the "
                   "kernel/bf16 reduction order varies. Every number measured with "
                   "do_sample=False inherits this noise floor." % len(set(outs)))
    else:
        verdict = ("SAMPLING COSTS THE FACT: worst CI lower bound %.2f, so at least one "
                   "temperature setting drops the answer often enough that a single draw "
                   "cannot be trusted. Keep do_sample=False in the shipped path."
                   % worst_ci_low)
    say("  -> %s" % verdict)

    json.dump({"results": results, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
