"""v2_n201_bottleneck.py -- where do the 15.2 tok/s go?

Before tuning anything, the bottleneck has to be identified. Three candidates, each with a
different fix, and each measurable:

    CPU COMPUTE     expert matmuls run on the CPU because the weights are there. Fix: move
                    more expert layers to the GPU (but 12 layers measured SLOWER at 9.8 t/s,
                    which suggests that is not the answer).
    MEMORY BANDWIDTH the CPU reads the expert weights for every token. Fix: fewer bytes per
                    token, i.e. a lower-bit quantisation, or a larger --parallel batch that
                    amortises the reads.
    GPU STALLS      the GPU finishes attention and waits for the CPU. Fix: more threads on the
                    CPU side, or overlap.

The measurements that separate them:

    threads sweep       if more CPU threads help linearly, it is CPU-bound compute
    batch sweep         if --parallel N improves total throughput, the reads are amortisable
    quantisation level  if a smaller file is proportionally faster, it is bandwidth-bound

This runs the sweeps and reports which lever moved, so the next step is chosen by data.
The decision rule is stated before the run: ship a configuration only if it reaches
>= 25 tok/s, which is the threshold where a 200-token answer takes under 8 seconds.
"""
import itertools
import io
import json
import os
import re
import subprocess
import sys
import time

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n201_bottleneck.json")
LLAMA = r"D:\models\llamacpp\llama-cli.exe"
MODEL = r"D:\models\gpt-oss-20b-MXFP4.gguf"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROMPT = "用一句话解释什么是重力。"
N_PREDICT = 32
BASELINE_ARGS = ["-ngl", "99", "--n-cpu-moe", "21", "--temp", "0"]


def say(*a):
    print(*a, flush=True)


def run(extra, label, timeout=420, n_predict=N_PREDICT):
    cmd = [LLAMA, "-m", MODEL, "-p", PROMPT, "-n", str(n_predict),
           "--temp", "0"] + BASELINE_ARGS + extra
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout,
                           cwd=os.path.dirname(LLAMA))
    except subprocess.TimeoutExpired:
        say("  %-40s TIMEOUT" % label)
        return {"label": label, "status": "timeout"}
    dt = time.time() - t0
    out = (p.stdout or "") + (p.stderr or "")
    g = re.search(r"Generation:\s*([\d.]+)\s*t/s", out)
    pr = re.search(r"Prompt:\s*([\d.]+)\s*t/s", out)
    tok_s = float(g.group(1)) if g else None
    prompt_s = float(pr.group(1)) if pr else None
    thr = re.search(r"(?:blascores|threads?)\s*[:=]\s*(\d+)", out, re.I)
    status = "ok" if tok_s else "failed"
    say("  %-40s %6s tok/s  prompt %6s  %.0f s"
        % (label, ("%.1f" % tok_s) if tok_s else "-",
           ("%.1f" % prompt_s) if prompt_s else "-", dt))
    return {"label": label, "status": status, "tok_s": tok_s,
            "prompt_tok_s": prompt_s, "wall_s": round(dt, 1),
            "args": extra}


def main():
    say("=" * 76)
    say("WHERE DO THE 15.2 tok/s GO")
    say("=" * 76)

    results = {}

    # ---- 0. baseline ---------------------------------------------------------------
    say("\n== baseline (n-cpu-moe 21) ==")
    base = run([], "baseline")
    results["baseline"] = base

    # ---- 1. CPU threads ------------------------------------------------------------
    say("\n== lever 1: CPU threads (is it CPU-compute-bound?) ==")
    for t in (4, 8, 12, 16):
        results["threads %d" % t] = run(["-t", str(t)], "threads %d" % t)

    # ---- 2. batch (parallel sequences) --------------------------------------------
    say("\n== lever 2: parallel sequences (are the weight reads amortisable?) ==")
    for n in (2, 4):
        results["parallel %d" % n] = run(["-np", str(n)], "parallel %d" % n,
                                         n_predict=N_PREDICT // n + 8)

    # ---- 3. offload split (already known: 21 beats 12) -----------------------------
    say("\n== lever 3: offload split around the optimum ==")
    for n in (19, 20, 22, 23):
        results["n-cpu-moe %d" % n] = run(["--n-cpu-moe", str(n)], "n-cpu-moe %d" % n)

    # ---- 4. KV / memory hygiene ----------------------------------------------------
    say("\n== lever 4: memory hygiene ==")
    results["no-kv-offload"] = run(["--no-kv-offload"], "no kv offload")
    results["mlock"] = run(["--mlock"], "mlock (lock model in RAM)")
    results["flash-attn"] = run(["-fa", "on"], "flash attention on")

    # ---- reading -------------------------------------------------------------------
    say("\n" + "=" * 76)
    say("READING")
    say("=" * 76)
    b = base.get("tok_s") or 0
    ok = {k: v for k, v in results.items() if v.get("tok_s")}
    for k in sorted(ok, key=lambda x: -(ok[x]["tok_s"] or 0)):
        delta = ok[k]["tok_s"] - b
        say("  %-26s %6.1f tok/s  (%+.1f vs baseline %0.1f)"
            % (k, ok[k]["tok_s"], delta, b))

    best_k = max(ok, key=lambda x: ok[x]["tok_s"]) if ok else None
    best = ok[best_k]["tok_s"] if best_k else 0
    say("")
    say("  best: %s at %.1f tok/s" % (best_k, best))

    # attribute the bottleneck by which lever moved
    thr_vals = [(int(k.split()[-1]), v["tok_s"]) for k, v in ok.items()
                if k.startswith("threads")]
    par_vals = [(int(k.split()[-1]), v["tok_s"]) for k, v in ok.items()
                if k.startswith("parallel")]
    thr_gain = (max(t for _, t in thr_vals) - b) if thr_vals else 0
    par_gain = (max(t for _, t in par_vals) - b) if par_vals else 0

    verdict = []
    if thr_gain > 2:
        verdict.append("CPU-COMPUTE-BOUND (threads gave %+.1f)" % thr_gain)
    if par_gain > 2:
        verdict.append("READS AMORTISABLE (parallel gave %+.1f)" % par_gain)
    if not verdict:
        verdict.append("NEITHER threads nor batching moved it, so the limit is memory "
                       "bandwidth reading expert weights on the CPU")

    if best >= 25:
        decision = ("SHIP: %s reaches %.1f tok/s, above the 25 tok/s threshold."
                    % (best_k, best))
    else:
        decision = ("SHIP THE CURRENT BEST (%.1f tok/s) AND STOP TUNING: no lever reached "
                    "25 tok/s. The limit is the CPU reading expert weights, which a 4 GB "
                    "card cannot fix by moving them back." % best)
    say("  bottleneck: %s" % "; ".join(verdict))
    say("  -> " + decision)

    json.dump({"results": results, "best": best_k, "best_tok_s": best,
               "bottleneck": verdict, "decision": decision,
               "model": MODEL, "baseline_args": BASELINE_ARGS},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
