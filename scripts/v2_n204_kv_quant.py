"""v2_n204_kv_quant.py -- step 1 of the four-step plan: does KV quantisation buy context?

Measured before this run, at f16 KV, on this card (4.0 GB total, 3189 MiB already used by the
weights, ~0.88 GB free):

    ctx  8192  KV 0.40 GB  total 3.52 GB  fits
    ctx 16384  KV 0.81 GB  total 3.92 GB  fits, barely
    ctx 32768  KV 1.61 GB  total 4.72 GB  does not fit

The plan's step 1 is to quantise K and V to q4_0, which should cut KV bytes 4x and therefore move
that table right by about 2 bits' worth of ceiling. This measures whether it does, and what it
costs:

    for each ctx in {8192, 16384, 32768} x each KV type in {f16, q4_0, q8_0}:
        does the server start and answer?
        what is the generation speed?
        what is the peak VRAM?

Both of the plan's questions are answered directly: "can 32768 run" and "how much slower is
16384". A configuration that fails to load is recorded as such, and the failure is attributable
because the same binary and weights run at 8192 f16.

Speed is measured on a REAL generation of fixed length, not on prompt processing, because KV
quantisation affects attention on every decoded token -- a prefill-only benchmark would miss it.

Honest caveat this file prints: 393216 tokens is 3x the model's own n_ctx_train (131072), so
even if VRAM were free the model has never seen that context length. Step 1 can only tell us how
far the MEMORY ceiling extends, not whether the model remains coherent there.
"""
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n204_kv_quant.json")
LLAMA = r"D:\models\llamacpp\llama-server.exe"
MODEL = r"D:\models\gpt-oss-20b-MXFP4.gguf"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PORT_BASE = 8090
N_PREDICT = 96
PROMPT = "用三句话说明为什么天空是蓝色的。"


def say(*a):
    print(*a, flush=True)


def vram():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=10).stdout.strip()
        return (int(out.split(",")[0].strip().split(" ")[0]),
                int(out.split(",")[1].strip().split(" ")[0]))
    except Exception:
        return None, None


def wait_ready(port, timeout=240):
    url = "http://127.0.0.1:%d/health" % port
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(1.5)
    return None


def ask(port, prompt=PROMPT, max_tokens=N_PREDICT, timeout=300):
    body = json.dumps({"model": "gpt-oss-20b",
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port,
                                 data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode())
    dt = time.time() - t0
    u = d.get("usage", {})
    m = d["choices"][0].get("message", {})
    return {"dt": dt, "completion": u.get("completion_tokens"),
            "prompt": u.get("prompt_tokens"),
            "tok_s": round((u.get("completion_tokens") or 0) / max(dt, 1e-9), 2),
            "answer": (m.get("content") or "").strip()[:100],
            "finish": d["choices"][0].get("finish_reason")}


def trial(ctx, kv_type, port):
    args = [LLAMA, "-m", MODEL, "-ngl", "99", "--n-cpu-moe", "21", "-t", "8",
            "-c", str(ctx), "-np", "1", "--temp", "0", "--jinja",
            "--host", "127.0.0.1", "--port", str(port)]
    if kv_type != "f16":
        args += ["-ctk", kv_type, "-ctv", kv_type]

    label = "ctx %6d  kv %-5s" % (ctx, kv_type)
    v0, _ = vram()
    log = os.path.join(RUNS, "_kv_%d_%s.log" % (ctx, kv_type))
    lf = io.open(log, "w", encoding="utf-8")
    p = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT,
                         cwd=os.path.dirname(LLAMA))
    try:
        t = wait_ready(port)
        if t is None:
            lf.flush()
            txt = io.open(log, encoding="utf-8", errors="replace").read()
            oom = bool(re.search(r"out of memory|failed to allocate|cudaMalloc", txt, re.I))
            say("  %s  FAILED to become ready (%s)" % (label, "OOM" if oom else "timeout"))
            return {"ctx": ctx, "kv": kv_type, "status": "oom" if oom else "timeout"}
        peak = v0 or 0
        for _ in range(6):
            v, _ = vram()
            if v:
                peak = max(peak, v)
            time.sleep(0.4)
        a = ask(port)
        v1, _ = vram()
        peak = max(peak, v1 or 0)
        say("  %s  READY %3.0fs  %6.2f tok/s  VRAM %s MiB  %r"
            % (label, t, a["tok_s"], peak, a["answer"][:40]))
        return {"ctx": ctx, "kv": kv_type, "status": "ok",
                "ready_s": round(t, 1), "tok_s": a["tok_s"],
                "vram_mib": peak, "answer": a["answer"],
                "completion_tokens": a["completion"]}
    finally:
        try:
            p.terminate()
            p.wait(timeout=20)
        except Exception:
            subprocess.run(["taskkill", "/PID", str(p.pid), "/F"],
                           capture_output=True)
        lf.close()
        time.sleep(3)     # let the driver reclaim VRAM


def main():
    say("=" * 78)
    say("STEP 1: KV QUANTISATION, can it buy context on a 4 GB card")
    say("=" * 78)
    v, f = vram()
    say("  VRAM before: %s MiB used, %s MiB free" % (v, f))
    say("  f16 KV measured earlier: 8192 fits, 16384 barely, 32768 does not")
    say("")
    say("  %-26s %10s %8s %10s" % ("configuration", "ready", "tok/s", "VRAM MiB"))

    results = []
    port = PORT_BASE
    # 32768 with q4_0 is the plan's target; 16384 f16 is the reference to measure the cost against
    plan = [(8192, "f16"), (8192, "q8_0"), (8192, "q4_0"),
            (16384, "f16"), (16384, "q8_0"), (16384, "q4_0"),
            (32768, "q8_0"), (32768, "q4_0"),
            (65536, "q4_0")]
    for ctx, kv in plan:
        r = trial(ctx, kv, port)
        results.append(r)
        port += 1

    # ---------------- reading ----------------
    say("\n" + "=" * 78)
    say("READING")
    say("=" * 78)
    ok = [r for r in results if r["status"] == "ok"]

    def best_at(ctx, kv):
        for r in results:
            if r["ctx"] == ctx and r["kv"] == kv:
                return r
        return None

    base = best_at(8192, "f16")
    for ctx in sorted({r["ctx"] for r in results}):
        for kv in ("f16", "q8_0", "q4_0"):
            r = best_at(ctx, kv)
            if not r:
                continue
            if r["status"] != "ok":
                say("  ctx %6d %-5s  %s" % (ctx, kv, r["status"].upper()))
                continue
            delta = (r["tok_s"] - base["tok_s"]) if base else 0
            say("  ctx %6d %-5s  %.2f tok/s (%+.1f%%)  %s MiB"
                % (ctx, kv, r["tok_s"],
                   100 * (r["tok_s"] - base["tok_s"]) / base["tok_s"] if base else 0,
                   r["vram_mib"]))

    say("")
    q4_32 = best_at(32768, "q4_0")
    f16_16 = best_at(16384, "f16")
    f16_8 = best_at(8192, "f16")
    lines = []
    if q4_32 and q4_32["status"] == "ok":
        lines.append("32768 RUNS with q4_0 KV at %.1f tok/s using %s MiB -- step 1 works, "
                     "the memory ceiling moved by 2 bits' worth."
                     % (q4_32["tok_s"], q4_32["vram_mib"]))
    elif q4_32:
        lines.append("32768 still does NOT run with q4_0 KV (%s), so the KV cache is not the "
                     "binding constraint at that size." % q4_32["status"])
    if f16_16 and f16_8 and f16_16["status"] == "ok" and f16_8["status"] == "ok":
        drop = 100 * (f16_16["tok_s"] - f16_8["tok_s"]) / f16_8["tok_s"]
        lines.append("16384 vs 8192 at f16: %+.1f%% (%0.1f -> %0.1f tok/s)"
                     % (drop, f16_8["tok_s"], f16_16["tok_s"]))
    say("  -> " + " ".join(lines) if lines else "  -> nothing conclusive")

    say("")
    say("  the caveat that no configuration changes:")
    say("  gpt-oss-20b's own n_ctx_train is 131072. Memory can be made to fit more, but the")
    say("  model has never been trained beyond 128K, so 393216 would be extrapolation whether")
    say("  or not the KV cache fits.")

    json.dump({"results": results, "port_base": PORT_BASE,
               "prompt": PROMPT, "n_predict": N_PREDICT,
               "vram_before": [v, f]},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
