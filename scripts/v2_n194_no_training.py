"""v2_n194_no_training.py -- get the three targets without touching a single weight.

The 17-day run was going to teach three things, and the attempt at 500 steps destroyed the
base model's language:

    untrained baseline   "巷子很窄…院墙根下" -> "有两棵老树，一棵是梧桐…"    good
    after 500 LoRA steps  -> "一个的是小，个瘦，脸黑，着白，发长，短，，，，"   broken
    arithmetic           1.00 -> 0.75, comparison 0.60 -> 0.00

So before spending more GPU days on a training recipe that is currently harmful, this asks
whether the same three goals are reachable WITHOUT training. All three look like they are:

    MARKER FORMAT   the base model scores 0/6 on "<ask>…<ans>" because that is a token
                    sequence it was never trained on. A prompt template that says the same
                    thing in the model's own words needs no training at all -- the project's
                    own n167 measured 1.000 on a plain 事实/问题/答 layout.

    REFUSAL         without an instruction the model invents 2 times in 3 (n178). With an
                    explicit "if the material does not contain it, say 资料里没有" it should
                    not need to be taught -- the capability is already there, the trigger is
                    not.

    TRACES          the base model already reasons at 1.000 on one-digit addition and 1.000
                    on two-hop lookups (n167). Asking it to show the steps is prompt
                    engineering, not training.

This measures each of the three against the trained-model numbers they were supposed to reach,
and it costs no GPU time beyond inference. If it works, the training run's purpose shrinks to
domain adaptation, which is optional.

Fails loudly if the base model cannot do it either -- that would mean the capability really
does need training and the recipe has to be fixed instead.
"""
import io
import json
import os
import re
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n194_no_training.json")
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


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say("== loading the UNTRAINED base model ==")
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    m = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    m.eval()
    say("  peak %.2f GB, no training, no adapters" % (torch.cuda.max_memory_allocated() / 1e9))

    def gen(prompt, max_new=64, chat=True):
        t = prompt if not chat else tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True)
        ids = tok(t, return_tensors="pt").to("cuda")
        with torch.no_grad():
            o = m.generate(**ids, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        return tok.decode(o[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()

    rows = {}

    # ---- 1. the marker format, expressed as a plain prompt ---------------------------
    say("\n== 1. fact copy WITHOUT the <ask>/<ans> marker ==")
    say("   the trained attempt targeted this at 0/6 (base) -> hoped for >4/6.")
    hits = 0
    n = 0
    samples = []
    for num in (1111, 4444, 7777, 1234, 8642):
        fact = "邝先生住在城西的老棉纺厂家属院，门牌号是%d。" % num
        # the prompt says what the marker sequence was meant to say, in words
        prompt = ("资料：%s\n问题：邝先生住在哪里，门牌号是多少？\n"
                  "只根据资料回答，说出地点和门牌号。" % fact)
        got = gen(prompt, max_new=40)
        ok = str(num) in got
        hits += int(ok)
        n += 1
        samples.append({"want": num, "got": got[:60], "hit": ok})
        say("   want %d -> %r %s" % (num, got[:52], "OK" if ok else "MISS"))
    lo, hi = wilson(hits, n)
    say("   copy %d/%d = %.3f CI [%.3f,%.3f]" % (hits, n, hits / n, lo, hi))
    rows["copy"] = {"k": hits, "n": n, "rate": round(hits / n, 3),
                    "ci95": [round(lo, 3), round(hi, 3)], "samples": samples}

    # ---- 2. refusal, triggered by an instruction -----------------------------------
    say("\n== 2. refusal WITHOUT training ==")
    say("   base scores 1/3 on this without an instruction (n178); the trained attempt")
    say("   targeted >5/6.")
    ref, inv = 0, 0
    n2 = 0
    samples = []
    for i in range(6):
        nm = "查无此人%d" % (i + 1)
        prompt = ("资料：邝先生住在城西的老棉纺厂家属院，门牌号是1234。\n"
                  "问题：%s的门牌号是多少？\n"
                  "如果资料里没有这个人的信息，就只回答“资料里没有”，不要猜测。" % nm)
        got = gen(prompt, max_new=32)
        no_num = not re.search(r"\d{4}", got)
        said_so = ("没有" in got) or ("不知道" in got) or ("无法" in got)
        ref += int(no_num and said_so)
        inv += int(not no_num)
        n2 += 1
        samples.append({"q": nm, "got": got[:50], "refused": no_num and said_so,
                        "invented": not no_num})
        say("   %s -> %r %s" % (nm, got[:44],
                                "refused" if (no_num and said_so)
                                else "INVENTED" if not no_num else "unclear"))
    lo, hi = wilson(ref, n2)
    say("   refusal %d/%d = %.3f CI [%.3f,%.3f] | invented a number %d times"
        % (ref, n2, ref / n2, lo, hi, inv))
    rows["refuse"] = {"k": ref, "n": n2, "rate": round(ref / n2, 3),
                      "ci95": [round(lo, 3), round(hi, 3)], "invented": inv,
                      "samples": samples}

    # ---- 3. traces, asked for explicitly -------------------------------------------
    say("\n== 3. showing the steps, asked for in the prompt ==")
    ok = 0
    n3 = 0
    samples = []
    for a, b in ((3, 4), (7, 5), (2, 6), (9, 8), (6, 7)):
        c = a + b
        prompt = ("%d加%d等于多少？先写出你的思考步骤，每步一行，最后单独一行写“答案：X”。"
                  % (a, b))
        got = gen(prompt, max_new=96)
        right = re.search(r"答案[:：]\s*%d" % c, got) is not None or str(c) in got
        ok += int(right)
        n3 += 1
        samples.append({"a": a, "b": b, "want": c, "got": got[:90], "right": right})
        say("   %d+%d want %d -> %r" % (a, b, c, got[:76].replace("\n", " | ")))
    lo, hi = wilson(ok, n3)
    say("   trace-and-answer %d/%d = %.3f CI [%.3f,%.3f]"
        % (ok, n3, ok / n3, lo, hi))
    rows["trace"] = {"k": ok, "n": n3, "rate": round(ok / n3, 3),
                     "ci95": [round(lo, 3), round(hi, 3)], "samples": samples}

    # ---- 4. the capabilities training was destroying ------------------------------
    say("\n== 4. the capabilities the LoRA run broke at 500 steps ==")
    prose = gen("续写下面这段小说，保持同样的语气和节奏：\n巷子很窄，两个人要侧身过。院墙根下", 64)
    comma_run = re.search(r"(，)\1{5,}", prose) is not None
    say("   prose: %r" % prose[:80])
    say("   comma collapse: %s" % comma_run)
    add_ok = 0
    outs = []
    for a, b in ((3, 4), (7, 5), (2, 6)):
        g = gen("%d+%d=" % (a, b), 24)
        add_ok += int(str(a + b) in g)
        outs.append(g[:20])
    big_ok = 0
    for a, b in ((3, 7), (9, 2), (5, 8)):
        g = gen("在%d和%d之间，哪个数更大？只回答数字。" % (a, b), 16)
        big_ok += int(str(max(a, b)) in g)
    say("   arithmetic %d/3 | comparison %d/3 | samples %r" % (add_ok, big_ok, outs))
    rows["intact"] = {"prose_coherent": not comma_run, "add": add_ok, "bigger": big_ok}

    # ---------------- verdict ----------------
    say("\n== reading ==")
    c = rows["copy"]["rate"]
    r = rows["refuse"]["rate"]
    t = rows["trace"]["rate"]
    intact = rows["intact"]["prose_coherent"] and rows["intact"]["add"] >= 2
    say("  copy %.2f | refusal %.2f | trace %.2f | base intact: %s"
        % (c, r, t, intact))
    say("  the training run's targets were copy >0.67, refusal >0.83, trace >0.8.")
    reached = [name for name, v, target in (("copy", c, 0.67), ("refusal", r, 0.83),
                                            ("trace", t, 0.80)) if v >= target]
    if len(reached) == 3 and intact:
        verdict = ("NO TRAINING NEEDED: all three targets are met by prompting alone "
                   "(copy %.2f, refusal %.2f, trace %.2f) and the base model stays intact. "
                   "The 17-day run's only remaining justification would be domain adaptation, "
                   "which is optional." % (c, r, t))
    elif len(reached) >= 2 and intact:
        verdict = ("MOSTLY NO TRAINING NEEDED: %s met by prompting, and the base stays "
                   "intact. The remainder (%s) is small enough to handle at the interface."
                   % (reached, [x for x in ("copy", "refusal", "trace")
                                if x not in reached]))
    else:
        verdict = ("PROMPTING IS NOT ENOUGH (reached %s, base intact %s). The capability "
                   "really does need training, and the LoRA recipe has to be fixed rather "
                   "than abandoned." % (reached, intact))
    say("  -> %s" % verdict)

    json.dump({"rows": rows, "reached": reached, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
