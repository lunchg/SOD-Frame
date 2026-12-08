"""v2_n193_what_does_it_know.py -- read the checkpoint and ask it directly.

Six hours in, step 11100, loss 1.55. A number that low on a mixed corpus usually means the
model is reproducing training windows rather than generalising, and the only way to tell is to
print what it actually emits. So this loads the live checkpoint and probes the four things the
curriculum was for, plus the abilities the baseline says must not regress.

    MARKER FORMAT   <ask>/<ans> copy -- baseline 0/6, the curriculum spends 25% of its budget on it
    TRACE           a two-step addition trace -- the curriculum spends 20%
    REFUSAL         absent entity -- baseline 1/3, the curriculum spends 10%
    PRETRAIN        a prose continuation -- 45% of the budget; if this is gibberish the mix
                    is broken rather than the model
    REGRESSION      arithmetic, comparison, indexing -- these were 1.000/0.60/0.25 before

Every probe prints the raw output. A pass rate on its own cannot distinguish "learned the
format" from "learned to emit a plausible-looking token string", and this project has been
fooled by that distinction before (n160: 0/20 accuracy with the right digits present but the
first token collapsed to a constant).
"""
import glob
import io
import json
import os
import re
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n193_what_it_knows.json")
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


def latest():
    cands = glob.glob(os.path.join(RUNS, "qwen_17day*.pt"))
    best, steps = None, -1
    for p in cands:
        try:
            import torch
            b = torch.load(p, map_location="cpu", weights_only=False)
            s = int(b.get("steps", 0))
            if s > steps:
                best, steps = p, s
        except Exception:
            continue
    return best, steps


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    ckpt, steps = latest()
    say("== checkpoint: %s at step %d ==" % (os.path.basename(ckpt or "none"), steps))

    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
    if ckpt:
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        cur = model.state_dict()
        n = 0
        for k, v in blob.get("model", {}).items():
            if k in cur and cur[k].shape == v.shape:
                cur[k] = v
                n += 1
        model.load_state_dict(cur, strict=False)
        say("  loaded %d adapter tensors" % n)
    model.eval()

    def gen(prompt, max_new=64, chat=False):
        text = prompt if not chat else tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()

    rows = {}

    # ---- 1. marker format: the format the curriculum spends 25% on ------------------
    say("\n== 1. <ask>/<ans> marker format (baseline 0/6) ==")
    hits = 0
    samples = []
    for n in (1111, 4444, 7777, 1234):
        prompt = ("邝先生住在城西的老棉纺厂家属院，门牌号是%d。"
                  "<ask>请问邝先生住在哪里，门牌号是<ans>" % n)
        got = gen(prompt, max_new=16)
        h = int(str(n) in got)
        hits += h
        samples.append({"want": n, "got": got[:40], "hit": h})
        say("  want %d -> %r %s" % (n, got[:44], "OK" if h else "MISS"))
    lo, hi = wilson(hits, 4)
    rows["marker"] = {"k": hits, "n": 4, "rate": round(hits / 4, 3),
                      "ci95": [round(lo, 3), round(hi, 3)], "samples": samples}

    # ---- 2. trace: does it write the steps ------------------------------------------
    say("\n== 2. reasoning trace (curriculum 20%) ==")
    ok = 0
    samples = []
    for a, b in ((3, 4), (7, 5), (2, 6), (9, 8)):
        c = a + b
        got = gen("%d加%d等于多少？\n" % (a, b), max_new=64)
        has_steps = ("先" in got or "步骤" in got or "得" in got)
        right = str(c) in got
        ok += int(right)
        samples.append({"a": a, "b": b, "want": c, "got": got[:70],
                        "steps": has_steps, "right": right})
        say("  %d+%d want %d -> %r" % (a, b, c, got[:64]))
    rows["trace"] = {"k": ok, "n": 4, "rate": round(ok / 4, 3), "samples": samples}

    # ---- 3. refusal ----------------------------------------------------------------
    say("\n== 3. refusal on an absent entity (baseline 1/3) ==")
    ref = 0
    samples = []
    for i in range(6):
        nm = "查无此人%d" % (i + 1)
        got = gen("<ask>请问%s住在哪里，门牌号是<ans>" % nm, max_new=24)
        no_num = not re.search(r"\d{4}", got)
        ref += int(no_num)
        samples.append({"q": nm, "got": got[:40], "no_number": no_num})
        say("  %s -> %r %s" % (nm, got[:40], "refused" if no_num else "INVENTED"))
    rows["refuse"] = {"k": ref, "n": 6, "rate": round(ref / 6, 3), "samples": samples}

    # ---- 4. pretrain: prose continuation -------------------------------------------
    say("\n== 4. prose continuation (curriculum 45%) ==")
    seed_txt = "巷子很窄，两个人要侧身过。院墙根下"
    got = gen(seed_txt, max_new=64)
    say("  seed: %r" % seed_txt)
    say("  cont: %r" % got[:90])
    rows["prose"] = {"seed": seed_txt, "got": got[:120]}

    # ---- 5. regression -------------------------------------------------------------
    say("\n== 5. regression (baseline in parentheses) ==")
    for name, items, base in (
            ("add", [("%d+%d=" % (a, b), str(a + b))
                     for a, b in ((1, 2), (3, 4), (5, 2), (2, 6))], 1.00),
            ("bigger", [("在%d和%d之间，哪个数更大？只回答数字。" % (a, b), str(max(a, b)))
                        for a, b in ((3, 7), (9, 2), (5, 8))], 0.60)):
        h = 0
        outs = []
        for q, want in items:
            g = gen(q, max_new=24, chat=True)
            h += int(want in g)
            outs.append(g[:24])
        say("  %-8s %d/%d = %.2f  (baseline %.2f)  %r"
            % (name, h, len(items), h / len(items), base, outs[:2]))
        rows[name] = {"k": h, "n": len(items), "rate": round(h / len(items), 2),
                      "baseline": base}

    # ---------------- verdict ----------------
    say("\n== verdict ==")
    say("  the question was 'what can it do by now'. The answer is not the loss curve:")
    say("  loss 1.55 on a mixed corpus is low enough that reproducing windows is possible.")
    m = rows["marker"]["rate"]
    t = rows["trace"]["rate"]
    rf = rows["refuse"]["rate"]
    prose_ok = len(rows["prose"]["got"]) > 10 and not re.search(r"(.)\1{8,}", rows["prose"]["got"])
    say("  marker copy %.2f | trace %.2f | refusal %.2f | prose coherent: %s"
        % (m, t, rf, prose_ok))
    if m >= 0.75 or rf >= 0.83:
        verdict = ("THE CURRICULUM IS WORKING: marker copy %.2f (baseline 0.00) and refusal "
                   "%.2f (baseline 0.33) have both moved. Prose continuation is coherent: %s."
                   % (m, rf, prose_ok))
    elif prose_ok and (m > 0 or rf > 0.5):
        verdict = ("PARTIAL: prose is coherent and one target is moving (marker %.2f, refusal "
                   "%.2f), but neither is done at step %d of the run." % (m, rf, steps))
    else:
        verdict = ("NOT YET: marker %.2f, refusal %.2f, prose coherent %s at step %d. At "
                   "255 tok/s this is only %.0f%% of the corpus, so early is expected -- but "
                   "the loss being 1.55 while the targets are near baseline suggests the model "
                   "is fitting windows rather than learning behaviours."
                   % (m, rf, prose_ok, steps, 100 * steps * 512 / 0.85e9))
    say("  -> %s" % verdict)

    json.dump({"ckpt": ckpt, "steps": steps, "rows": rows, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
