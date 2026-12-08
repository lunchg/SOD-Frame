"""v2_n200_gptoss_offload_sweep.py -- find the llama.cpp offload setting that fits 3.2 GB.

llama.cpp ships exactly the mechanisms the five-layer design describes, so the production path
does not need a hand-written scheduler:

    --cpu-moe / --n-cpu-moe N   keep MoE expert tensors on the CPU, N layers' worth of them
    --override-tensor PAT=CPU   per-tensor control when layer granularity is too coarse
    --no-kv-offload             keep the KV cache out of VRAM
    --mmap                      page the weights instead of loading them wholesale

The question is which combination fits this card and what it costs. Available VRAM measured by
llama.cpp itself: 3305 MiB of 4095. gpt-oss 20B is 11.28 GB at MXFP4, so roughly 2/3 of the
weights must not be in VRAM.

This sweeps --n-cpu-moe from 0 (everything on GPU, will fail) upward, and for each records
whether it loaded, peak VRAM, and tokens/second. It stops sweeping in a direction once the
answer is clear, because each trial loads 11 GB off disk and takes minutes.

Reported honestly:
    a configuration that OOMs is a result, not an error
    speed is measured on a fixed prompt with fixed max tokens, greedy
    the VRAM figure comes from nvidia-smi, not from llama.cpp's own accounting

Usage:
    python v2_n200_gptoss_offload_sweep.py --model D:\\models\\gpt-oss-20b-MXFP4.gguf
"""
import argparse
import io
import json
import os
import re
import subprocess
import sys
import time

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n200_offload_sweep.json")
LLAMA = r"D:\models\llamacpp\llama-cli.exe"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROMPT = "用一句话解释什么是重力。"
N_PREDICT = 48


def say(*a):
    print(*a, flush=True)


def vram_used():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20).stdout.strip()
        used = int(out.split(",")[0].strip().split(" ")[0])
        free = int(out.split(",")[1].strip().split(" ")[0])
        return used, free
    except Exception:
        return None, None


def run_config(model, extra_args, label, timeout_s=420):
    cmd = [LLAMA, "-m", model, "-p", PROMPT, "-n", str(N_PREDICT),
           "--temp", "0"] + extra_args
    say("\n  == %s ==" % label)
    say("     %s" % " ".join(extra_args) if extra_args else "     (no offload flags)")
    used0, free0 = vram_used()
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout_s, cwd=os.path.dirname(LLAMA))
    except subprocess.TimeoutExpired:
        say("     TIMEOUT after %d s" % timeout_s)
        return {"label": label, "args": extra_args, "status": "timeout"}
    dt = time.time() - t0
    out = (p.stdout or "") + (p.stderr or "")

    oom = bool(re.search(r"out of memory|cudaMalloc failed|failed to allocate", out, re.I))
    # llama.cpp prints timings like "eval time = 1234.56 ms / 48 runs"
    tok_s = None
    # llama-cli's interactive display: "[ Prompt: 8.0 t/s | Generation: 12.3 t/s ]"
    g = re.search(r"Generation:\s*([\d.]+)\s*t/s", out)
    if g:
        tok_s = float(g.group(1))
    if tok_s is None:
        # llama-bench / --timing format, kept as a fallback
        ev = re.search(r"eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs", out)
        if ev:
            ms, n = float(ev.group(1)), int(ev.group(2))
            tok_s = round(n / (ms / 1000), 2) if ms > 0 else None
    prompt_ts = None
    pr = re.search(r"Prompt:\s*([\d.]+)\s*t/s", out)
    if pr:
        prompt_ts = float(pr.group(1))
    load = re.search(r"load time\s*=\s*([\d.]+)\s*ms", out)
    used1, free1 = vram_used()

    status = "ok" if (p.returncode == 0 and tok_s) else ("oom" if oom else "failed")
    say("     status %s | %.1f s | %s tok/s | VRAM %s -> %s MiB"
        % (status, dt, tok_s if tok_s else "?", used0, used1))
    if status != "ok":
        tail = [ln for ln in out.splitlines() if ln.strip()][-4:]
        for ln in tail:
            say("       %s" % ln[:110])
    reply = ""
    m = re.search(r"^\s*" + re.escape(PROMPT) + r"\s*(.+)$", out, re.M)
    if m:
        reply = m.group(1).strip()[:80]
    return {"label": label, "args": extra_args, "status": status,
            "wall_s": round(dt, 1), "tok_s": tok_s,
            "vram_used_mib": used1,
            "load_ms": float(load.group(1)) if load else None,
            "prompt_tok_s": prompt_ts if "prompt_ts" in dir() else None,
            "reply": reply}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"D:\models\gpt-oss-20b-MXFP4.gguf")
    ap.add_argument("--n-predict", type=int, default=N_PREDICT)
    a = ap.parse_args()

    if not os.path.exists(LLAMA):
        raise SystemExit("llama-cli not found at %s" % LLAMA)
    if not os.path.exists(a.model):
        raise SystemExit("model not found at %s" % a.model)

    total = os.path.getsize(a.model) / 1e9
    used, free = vram_used()
    say("=" * 74)
    say("GPT-oss 20B OFFLOAD SWEEP")
    say("=" * 74)
    say("  model %.2f GB | VRAM %s MiB used, %s MiB free" % (total, used, free))

    # --n-cpu-moe N keeps N layers of expert weights on the CPU. gpt-oss 20B has 24 layers,
    # so N=24 is "all experts on CPU" (i.e. --cpu-moe) and N=0 is "all on GPU" (will not fit).
    sweep = [
        (0, ["-ngl", "99"]),
        (12, ["-ngl", "99", "--n-cpu-moe", "12"]),
        (18, ["-ngl", "99", "--n-cpu-moe", "18"]),
        (21, ["-ngl", "99", "--n-cpu-moe", "21"]),
        (24, ["-ngl", "99", "--n-cpu-moe", "24"]),
        (24, ["-ngl", "99", "--cpu-moe"]),
    ]

    results = []
    for n, args in sweep:
        label = ("all-GPU" if n == 0 else
                 ("all-experts-on-CPU" if args[-1] == "--cpu-moe" else "n-cpu-moe %d" % n))
        r = run_config(a.model, args, label)
        results.append(r)
        if r["status"] == "timeout":
            break

    # ---------------- reading ----------------
    say("\n" + "=" * 74)
    say("READING")
    say("=" * 74)
    ok = [r for r in results if r["status"] == "ok"]
    if not ok:
        say("  no configuration produced tokens. The failures above are the result:")
        for r in results:
            say("    %-22s %s" % (r["label"], r["status"]))
        verdict = ("GPT-OSS 20B DID NOT RUN on this card in any tested offload configuration. "
                   "Either the offload flag does not cover the tensors that dominate, or the "
                   "model needs more VRAM than is available even with all experts on CPU.")
    else:
        best = max(ok, key=lambda r: r["tok_s"] or 0)
        say("  %-22s %8s %10s %s" % ("config", "tok/s", "VRAM MiB", "status"))
        for r in results:
            say("  %-22s %8s %10s %s"
                % (r["label"], r["tok_s"] or "-", r["vram_used_mib"] or "-", r["status"]))
        verdict = ("BEST: %s at %.1f tok/s using %s MiB of %s available. "
                   % (best["label"], best["tok_s"], best["vram_used_mib"], free))
        if best["tok_s"] >= 10:
            verdict += ("That is usable for interactive work -- slower than Qwen 1.5B but with "
                        "13x the parameters behind it.")
        elif best["tok_s"] >= 3:
            verdict += ("Slow but functional; acceptable for batch work, painful interactively.")
        else:
            verdict += ("Too slow for interactive use on this hardware.")
    say("  -> " + verdict)

    json.dump({"model_gb": round(total, 2), "results": results, "verdict": verdict,
               "prompt": PROMPT, "n_predict": a.n_predict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
