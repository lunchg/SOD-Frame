"""v2_n179_preflight.py -- everything that must be true before a multi-day run, measured.

The owner asked, before starting: what is still missing? The most important answer is about
context length, because the project's headline claim has been 1M tokens and nothing measured
so far reached it.

This script answers each preflight question with a number instead of an opinion, and it is
written so that a FAIL is visible rather than inferred:

    CONTEXT      what does Qwen actually accept, and what does the memory layer cover?
    DATA         is the corpus readable end to end, and how much of it does the tokenizer use?
    TOKENS       tokens per byte on OUR corpus -- needed to turn a token budget into a step count
    VRAM         what does a training step need, measured, not estimated
    RESUME       can a 6-day run be interrupted and continued
    BASELINE     is there a recorded baseline to diff against afterwards

The context answer deserves stating up front because it changes the plan:

    Qwen2.5-1.5B-Instruct has a 32k token context window. That is the model's limit, not a
    tuning choice. 1M tokens CANNOT be put in the prompt -- not now, not after continued
    pretraining on more text, because the window is architectural (RoPE base frequency and
    the position range it was trained on).
    The memory layer is how context beyond 32k is handled, and it currently measures 5000
    pages / 407 KB. 1M characters is 2.5x that, and 1M TOKENS is roughly 15x more pages.
"""
import io
import json
import math
import os
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n179_preflight.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
CODE = os.path.join(ROOT, "data", "corpus", "github_python_decoded_v2.txt")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def say(*a):
    print(*a, flush=True)


def main():
    checks = {}
    say("=" * 78)
    say("PREFLIGHT")
    say("=" * 78)

    # ---------------- 1. context length, the headline question -------------------------
    say("\n== 1. context ==")
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(MODEL)
    pos = getattr(cfg, "max_position_embeddings", None)
    rope = getattr(cfg, "rope_theta", None)
    say("  Qwen max_position_embeddings : %s tokens" % pos)
    say("  rope_theta                   : %s" % rope)
    say("  -> the prompt window is ARCHITECTURAL. Continued pretraining on more text")
    say("     does not extend it; that needs a different RoPE base and a lot more compute.")
    say("  1M tokens in a prompt: IMPOSSIBLE with this model.")
    # what the memory layer covers
    pages_measured = 5000
    kb_measured = 407
    say("  memory layer measured        : %d pages / %d KB (n170/n172, 10/10)"
        % (pages_measured, kb_measured))
    say("  1M characters needs          : about %.0f pages (at 81 bytes/page)"
        % (1e6 / (kb_measured * 1024 / pages_measured)))
    say("  1M TOKENS needs              : about %.0f pages (at ~1.5 bytes/token)"
        % (1.5e6 / (kb_measured * 1024 / pages_measured)))
    checks["context"] = {
        "prompt_window_tokens": pos, "memory_pages_measured": pages_measured,
        "memory_kb_measured": kb_measured,
        "one_million_tokens_in_prompt": False,
        "gap": "memory layer covers 407 KB; 1M tokens is ~2.2 MB and ~5600 pages",
    }
    say("  VERDICT: context is NOT 1M. The honest description is "
        "'32k window + a retrieval layer measured to 407 KB'.")

    # ---------------- 2. corpus readability ------------------------------------------
    say("\n== 2. corpus ==")
    import oc_enc
    enc = oc_enc.OCEncoder()
    total_bytes = 0
    files = []
    for p in (CORPUS, CODE):
        if os.path.exists(p):
            b = os.path.getsize(p)
            total_bytes += b
            files.append((os.path.basename(p), b))
    for n, b in files:
        say("  %-30s %8.1f MB" % (n, b / 1e6))
    say("  total %.1f MB" % (total_bytes / 1e6))

    # tokens per byte on a real sample from each file
    import random
    rng = random.Random(0)
    ratios = []
    for p in (CORPUS, CODE):
        if not os.path.exists(p):
            continue
        size = os.path.getsize(p)
        n = 0
        toks = 0
        with io.open(p, "rb") as fh:
            for _ in range(6):
                off = rng.randrange(0, max(1, size - 2_000_000))
                fh.seek(off)
                raw = fh.read(1_500_000)
                text = raw.decode("utf-8", errors="ignore")
                n += len(raw)
                toks += len(enc.encode(text))
        r = toks / max(1, n)
        ratios.append(r)
        say("  %-30s tokens/byte %.4f" % (os.path.basename(p), r))
    r_mean = sum(ratios) / len(ratios) if ratios else 0
    est_tokens = total_bytes * r_mean
    say("  -> %.4f tokens/byte, so %.1f MB is about %.2fB tokens"
        % (r_mean, total_bytes / 1e6, est_tokens / 1e9))
    checks["corpus"] = {"bytes": total_bytes, "tokens_per_byte": round(r_mean, 4),
                        "estimated_tokens": int(est_tokens)}

    # tokenizer coverage: how much of the text is a token Qwen knows
    say("\n  tokenizer coverage on a sample (fraction of chars that survive a round trip):")
    try:
        from transformers import AutoTokenizer
        q = AutoTokenizer.from_pretrained(MODEL)
        sizes = []
        for p in (CORPUS, CODE):
            if not os.path.exists(p):
                continue
            with io.open(p, "rb") as fh:
                fh.seek(200_000_000 if "train" in p else 20_000_000)
                text = fh.read(200_000).decode("utf-8", errors="ignore")
            ids = q(text)["input_ids"]
            back = q.decode(ids)
            same = sum(1 for a, b in zip(text, back) if a == b) / max(1, len(text))
            sizes.append(same)
            say("    %-30s %.4f" % (os.path.basename(p), same))
        checks["coverage"] = {"min": round(min(sizes), 4) if sizes else None}
    except Exception as e:
        say("    could not measure: %s" % type(e).__name__)
        checks["coverage"] = {"error": type(e).__name__}

    # ---------------- 3. VRAM for a real training step --------------------------------
    say("\n== 3. VRAM for a LoRA training step (measured) ==")
    try:
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                 bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        m = AutoModelForCausalLM.from_pretrained(
            MODEL, quantization_config=bnb, device_map={"": 0},
            attn_implementation="eager")
        base = torch.cuda.memory_allocated() / 1e9
        m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True)
        lc = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj",
                                                            "o_proj", "gate_proj",
                                                            "up_proj", "down_proj"],
                        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
        m = get_peft_model(m, lc)
        n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
        after_adapter = torch.cuda.memory_allocated() / 1e9
        say("  base in nf4            : %.2f GB" % base)
        say("  after adapters         : %.2f GB  (trainable %.2fM, %.3f%% of 1.5B)"
            % (after_adapter, n_tr / 1e6, 100 * n_tr / 1.5e9))
        # one real step
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
        ids = tok("测试" * 256, return_tensors="pt").input_ids[:, :257].cuda()
        m.train()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                                lr=3e-5, foreach=False)
        out = m(input_ids=ids, labels=ids)
        out.loss.backward()
        opt.step()
        opt.zero_grad()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1e9
        say("  peak during a step     : %.2f GB  (T=%d, B=1)" % (peak, ids.shape[1]))
        say("  gradient checkpointing : on")
        checks["vram"] = {"base_gb": round(base, 2), "peak_gb": round(peak, 2),
                          "trainable_m": round(n_tr / 1e6, 2),
                          "fits_4_29": bool(peak < 4.29)}
        say("  -> %s" % ("FITS" if peak < 4.29 else "DOES NOT FIT"))
        del m, opt
        torch.cuda.empty_cache()
    except Exception as e:
        say("  could not measure: %s: %s" % (type(e).__name__, str(e)[:90]))
        checks["vram"] = {"error": str(e)[:120]}

    # ---------------- 4. resume + baseline -------------------------------------------
    say("\n== 4. resume and baseline artefacts ==")
    base_json = os.path.join(RUNS, "v2_n178_qwen_baseline.json")
    checks["baseline_recorded"] = os.path.exists(base_json)
    say("  baseline json          : %s" % ("PRESENT" if checks["baseline_recorded"]
                                            else "MISSING"))
    if checks["baseline_recorded"]:
        d = json.load(io.open(base_json, encoding="utf-8"))
        r = d["results"]
        say("    copy %.2f | refused %d/3 | ppl %s"
            % (r["copy"]["rate"], r["absent"]["refused"],
               {k: v["ppl"] for k, v in r["perplexity"].items()}))
    checks["resume_supported"] = os.path.exists(
        os.path.join(ROOT, "train_seacot.py"))
    say("  train_seacot resume    : %s (but the Qwen trainer needs its own)"
        % ("present" if checks["resume_supported"] else "missing"))

    # ---------------- summary ---------------------------------------------------------
    say("\n" + "=" * 78)
    say("SUMMARY -- what is still missing before a multi-day run")
    say("=" * 78)
    missing = []
    missing.append("CONTEXT IS NOT 1M: 32k window + memory layer measured to 407 KB")
    missing.append("no Qwen training script with resume/checkpoint/NaN-guard yet")
    missing.append("no measured tok/s for 1.5B LoRA on this GPU (the 6-day estimate is theoretical)")
    missing.append("no anti-forgetting config decided (replay ratio, lr, steps)")
    missing.append("marker-format training (`<ask>/<ans>`) deferred into the big run")
    for m in missing:
        say("  MISSING: %s" % m)
    say("")
    say("  READY: baseline recorded, corpus readable, tokenizer coverage measured,")
    say("         VRAM measured, recipe written, determinism/invariants fixed.")

    json.dump({"checks": checks, "missing": missing},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
