"""v2_n189_throughput.py -- why 298 tok/s, and which lever actually fixes it.

The smoke run of train_qwen.py measured 100 steps in 172 s: T=512, B=1, nf4, gradient
checkpointing, LoRA rank 8, 3.08 GB peak. That is 298 tok/s, so one epoch of 0.85B tokens
would take about 33 days. Before committing days of GPU time the cause has to be attributed.

Levers, each measured in isolation, each in its OWN PROCESS:

    BATCH          B=1 leaves the 16-SM laptop GPU starved; B=2/B=4 may be worth it
    GRAD CKPT      recomputes the forward in backward; off means more memory, less time
    SEQ LENGTH     T=256 with B=4 keeps tokens per step equal but changes arithmetic intensity
    PRECISION      nf4 dequantises every layer; bf16 base does not fit beside activations

The per-process isolation is not tidiness: the first version of this benchmark loaded seven
models in one process on a 4 GB card and six of them "FAILED to build", which reads like a
property of the configurations and was actually the previous model's memory still resident.
A benchmark that cannot start its own subject measures nothing.

Success is stated before the run: ship only if some configuration exceeds 1000 tok/s, because
298 tok/s is 33 days and 1000+ brings it under 10.

Usage:
    python v2_n189_throughput.py            # sweeps, one subprocess each
    python v2_n189_throughput.py --one --label x --T 512 --B 1 --gc 1
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n189_throughput.json")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def say(*a):
    print(*a, flush=True)


def load_text(nbytes, off):
    with io.open(CORPUS, "rb") as fh:
        fh.seek(off)
        raw = fh.read(nbytes)
    return raw.decode("utf-8", errors="ignore")


def make_pool(tok, n=48, T=2048):
    pool = []
    for i in range(n):
        txt = load_text(16000, 200_000_000 + i * 37_000)
        ids = tok(txt, truncation=True, max_length=T)["input_ids"]
        if len(ids) >= T:
            pool.append(ids)
    return pool


def _bench_one(label, T, B, gc, steps=25, warmup=3):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        tok = AutoTokenizer.from_pretrained(MODEL)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        pool = make_pool(tok)
        if not pool:
            say("  no pool")
            return None
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                 bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        m = AutoModelForCausalLM.from_pretrained(
            MODEL, quantization_config=bnb, device_map={"": 0},
            attn_implementation="eager")
        m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=gc)
        lc = LoraConfig(r=8, lora_alpha=16,
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                        "gate_proj", "up_proj", "down_proj"],
                        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
        m = get_peft_model(m, lc)
        if gc:
            m.gradient_checkpointing_enable()
        else:
            m.gradient_checkpointing_disable()
        m.train()
        tr = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(tr, lr=3e-5, foreach=False)
        xs = [torch.tensor(pool[i % len(pool)][:T], dtype=torch.long) for i in range(B)]
        x = torch.stack(xs).cuda()
        y = x.clone()
        y[:, :-1] = x[:, 1:]
        y[:, -1] = -100
        for _ in range(warmup):
            out = m(input_ids=x, labels=y)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
        torch.cuda.synchronize()
        t0 = time.time()
        last = 0.0
        for _ in range(steps):
            out = m(input_ids=x, labels=y)
            last = float(out.loss.detach())
            out.loss.backward()
            opt.step()
            opt.zero_grad()
        torch.cuda.synchronize()
        dt = time.time() - t0
        tok_s = (T * B * steps) / dt
        peak = torch.cuda.max_memory_allocated() / 1e9
        say("  %-18s %6.0f tok/s | peak %.2f GB | loss %.3f" % (label, tok_s, peak, last))
        return {"tok_s": round(tok_s, 1), "peak_gb": round(peak, 2),
                "loss": round(last, 3), "T": T, "B": B, "gc": bool(gc)}
    except RuntimeError as e:
        say("  %-18s error: %s" % (label, str(e)[:60]))
        return None


def one():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", action="store_true")
    ap.add_argument("--label", default="x")
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--gc", type=int, default=1)
    a = ap.parse_args()
    row = _bench_one(a.label, a.T, a.B, bool(a.gc))
    print("@@RESULT@@" + json.dumps(row), flush=True)


def main():
    import subprocess

    configs = [("T512 B1 gc", 512, 1, True),
               ("T512 B2 gc", 512, 2, True),
               ("T512 B1 nogc", 512, 1, False),
               ("T256 B2 nogc", 256, 2, False),
               ("T256 B4 nogc", 256, 4, False),
               ("T1024 B1 nogc", 1024, 1, False)]
    results = {}
    say("== sweeping %d configurations, one process each ==" % len(configs))
    for label, T, B, gc in configs:
        cmd = [sys.executable, os.path.abspath(__file__), "--one", "--label", label,
               "--T", str(T), "--B", str(B), "--gc", "1" if gc else "0"]
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        row = None
        for ln in (p.stdout or "").splitlines():
            if ln.startswith("@@RESULT@@"):
                body = ln[len("@@RESULT@@"):]
                try:
                    row = json.loads(body)
                except Exception:
                    row = None
            elif "tok/s" in ln or "error:" in ln or "no pool" in ln:
                say("    " + ln.strip())
        results[label] = row
        if row is None:
            say("    %-18s no result (exit %d)" % (label, p.returncode))

    say("\n== reading ==")
    ok = {k: v for k, v in results.items() if v and v["peak_gb"] < 4.0}
    base = results.get("T512 B1 gc")
    if base:
        say("  baseline %.0f tok/s at %.2f GB" % (base["tok_s"], base["peak_gb"]))
    corpus_tok = 0.85e9
    if not ok:
        verdict = "every configuration failed or overflowed 4 GB"
    else:
        best = max(ok.items(), key=lambda kv: kv[1]["tok_s"])
        speed = best[1]["tok_s"] / max(base["tok_s"], 1e-9) if base else 0
        days = corpus_tok / best[1]["tok_s"] / 86400
        say("  best: %s at %.0f tok/s (%.2f GB), %.1fx baseline, one epoch = %.1f days"
            % (best[0], best[1]["tok_s"], best[1]["peak_gb"], speed, days))
        if best[1]["tok_s"] >= 1000:
            verdict = ("THROUGHPUT SOLVED: %s gives %.0f tok/s (%.1fx). One epoch = %.1f days."
                       % (best[0], best[1]["tok_s"], speed, days))
        else:
            verdict = ("STILL SLOW: best %s at %.0f tok/s (%.1fx), one epoch = %.1f days. "
                       "Accept a partial corpus (10-20%%) or change approach."
                       % (best[0], best[1]["tok_s"], speed, days))
    say("  -> %s" % verdict)
    json.dump({"results": results, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    if "--one" in sys.argv:
        one()
    else:
        main()
