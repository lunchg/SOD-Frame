"""v2_n191_daily_check.py -- the once-a-day validation of the 17-day run.

The run writes a checkpoint every 500 steps (~13 min) and logs a loss curve, but loss alone
cannot tell whether the four capabilities the curriculum was supposed to teach actually
appeared, or whether the ones it was supposed to preserve survived. That is what this checks.

Three things are measured, in the order that matters:

    REGRESSION FIRST   the baseline's own numbers must not drop. A run that gains a format and
                       loses arithmetic is not a win, and this project has already shipped
                       that mistake once (ckpt_n152: digit probability 0.9991 -> 0.0121 after
                       1500 finetune steps, undetected because nothing re-ran the old tests).
    ACQUISITION        the <ask>/<ans> marker format (baseline 0/6) and refusal (baseline
                       1/3) are what the curriculum is for; they should move.
    STABILITY          loss trend and gradient norm, so a run that is numerically degrading
                       shows up as a trend rather than a crash days later.

It loads the LATEST checkpoint that exists, so it can be run at any time without arguments.
It writes a timestamped JSON so the daily results can be diffed against each other, not just
against the pre-training baseline.
"""
import glob
import io
import json
import os
import re
import sys
import time

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
BASE_JSON = os.path.join(RUNS, "v2_n178_qwen_baseline.json")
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

COPY_PROBES = [("邝先生住在城西的老棉纺厂家属院，门牌号是%d。"
                "<ask>请问邝先生住在哪里，门牌号是<ans>" % n, "%04d" % n)
               for n in (1111, 4444, 7777, 1234, 8642, 2468)]


def find_latest():
    """the newest checkpoint of the 17-day run, and how many steps it has."""
    cands = []
    for pat in ("qwen_17day.pt", "qwen_17day_*.pt"):
        cands += glob.glob(os.path.join(RUNS, pat))
    cands += glob.glob(os.path.join(RUNS, "qwen_smoke*.pt"))
    if not cands:
        return None, 0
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

    ckpt, steps = find_latest()
    say("== daily check ==")
    say("  checkpoint: %s at step %d" % (os.path.basename(ckpt) if ckpt else "none", steps))

    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    lc = LoraConfig(r=8, lora_alpha=16,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                    "gate_proj", "up_proj", "down_proj"],
                    lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lc)
    if ckpt:
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = blob.get("model", {})
        cur = model.state_dict()
        loaded = 0
        for k, v in sd.items():
            if k in cur and cur[k].shape == v.shape:
                cur[k] = v
                loaded += 1
        model.load_state_dict(cur, strict=False)
        say("  loaded %d adapter tensors" % loaded)
    model.eval()

    def ask(prompt, max_new=32):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()

    results = {}

    # ---- 1. regression: the baseline's capabilities ---------------------------------
    say("\n== 1. regression (must not drop) ==")
    base = {}
    if os.path.exists(BASE_JSON):
        base = json.load(io.open(BASE_JSON, encoding="utf-8"))["results"]
    for name, items in PROBES.items():
        hits = 0
        for prompt, want in items:
            hits += int(want in ask(prompt))
        lo, hi = wilson(hits, len(items))
        b = base.get(name, {}).get("rate")
        flag = ""
        if b is not None:
            delta = hits / len(items) - b
            flag = "  baseline %.2f  delta %+.2f%s" % (b, delta,
                                                      "  <-- REGRESSION" if delta < -0.2 else "")
        say("  %-10s %2d/%2d = %.3f CI [%.3f,%.3f]%s"
            % (name, hits, len(items), hits / len(items), lo, hi, flag))
        results[name] = {"k": hits, "n": len(items), "rate": round(hits / len(items), 3),
                         "baseline": b}

    # ---- 2. acquisition: what the curriculum is for ---------------------------------
    say("\n== 2. acquisition (should improve) ==")
    hits = 0
    rows = []
    for prompt, want in COPY_PROBES:
        got = ask(prompt, max_new=12)
        h = int(want in got)
        hits += h
        rows.append({"want": want, "got": got[:30], "hit": h})
    lo, hi = wilson(hits, len(COPY_PROBES))
    b = base.get("copy", {}).get("rate")
    say("  marker copy  %2d/%2d = %.3f CI [%.3f,%.3f]  baseline %s"
        % (hits, len(COPY_PROBES), hits / len(COPY_PROBES), lo, hi,
           ("%.2f" % b) if b is not None else "n/a"))
    for r in rows[:2]:
        say("     want %s -> %r" % (r["want"], r["got"]))
    results["copy"] = {"k": hits, "n": len(COPY_PROBES),
                       "rate": round(hits / len(COPY_PROBES), 3), "baseline": b}

    refused = 0
    rr = []
    for i in range(8):
        nm = "查无此人%d" % (i + 1)
        got = ask("请问%s的门牌号是多少？只回答四位数。" % nm, max_new=24)
        no_num = not re.search(r"\d{4}", got)
        refused += int(no_num)
        rr.append({"q": nm, "got": got[:30], "no_number": no_num})
    b = base.get("absent", {}).get("refused")
    say("  refusal      %2d/8 = %.3f  (baseline %s/3)"
        % (refused, refused / 8, b if b is not None else "n/a"))
    results["absent"] = {"refused": refused, "n": 8, "baseline": b}

    # ---- 3. stability ----------------------------------------------------------------
    say("\n== 3. stability ==")
    log = os.path.join(RUNS, "qwen_17day.log")
    if os.path.exists(log):
        lines = io.open(log, encoding="utf-8", errors="replace").read().splitlines()
        losses, gnorms = [], []
        for ln in lines:
            m = re.search(r"loss ([\d.]+)\s+\|g\| ([\d.]+)", ln)
            if m:
                losses.append(float(m.group(1)))
                gnorms.append(float(m.group(2)))
        if losses:
            say("  %d logged points | loss first %.3f last %.3f | |g| median %.2f"
                % (len(losses), losses[0], losses[-1], sorted(gnorms)[len(gnorms) // 2]))
            say("  loss trend over the second half: %.3f -> %.3f"
                % (losses[len(losses) // 2], losses[-1]))
            results["stability"] = {"points": len(losses), "loss_first": losses[0],
                                    "loss_last": losses[-1],
                                    "gnorm_median": sorted(gnorms)[len(gnorms) // 2]}
        else:
            say("  no loss lines yet")
    else:
        say("  no log file")

    # ---------------- verdict ----------------
    say("\n== verdict ==")
    reg = [k for k in ("add", "list_len", "bigger", "index3")
           if results[k]["baseline"] is not None
           and results[k]["rate"] < results[k]["baseline"] - 0.2]
    acqu = results["copy"]["rate"] - (results["copy"]["baseline"] or 0)
    refu = results["absent"]["refused"] / 8
    say("  regressions: %s" % (reg if reg else "none"))
    say("  marker copy delta %+.2f | refusal %d/8" % (acqu, results["absent"]["refused"]))
    if reg:
        verdict = ("STOP AND INVESTIGATE: %s regressed by more than 0.2. The curriculum's "
                   "replay is not holding the old capabilities." % reg)
    elif acqu > 0.2 or refu >= 6:
        verdict = ("ON TRACK: no regression, and the curriculum targets are moving "
                   "(copy %+.2f, refusal %d/8)." % (acqu, results["absent"]["refused"]))
    else:
        verdict = ("NO MOVEMENT YET at step %d: no regression, but copy %+.2f and refusal "
                   "%d/8 are still at baseline. Expected early; check again tomorrow."
                   % (steps, acqu, results["absent"]["refused"]))
    say("  -> %s" % verdict)

    out = os.path.join(RUNS, "daily_%s_step%d.json"
                       % (time.strftime("%Y%m%d_%H%M"), steps))
    json.dump({"ckpt": ckpt, "steps": steps, "results": results, "verdict": verdict},
              io.open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % out)


if __name__ == "__main__":
    main()
