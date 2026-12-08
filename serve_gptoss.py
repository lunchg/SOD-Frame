"""serve_gptoss.py -- start gpt-oss 20B as an OpenAI-compatible endpoint.

The measured configuration, from n200/n201/n202 on this machine:

    --n-cpu-moe 21   best of the sweep (14.4 tok/s; 19,20,22,23,24 all slower)
    -t 8             the thread count where it plateaued; 16 threads was slower
    --n-cpu-moe 21   keeps 21 of 24 layers' expert tensors on the CPU, which is what makes a
                     12 GB model fit a 4 GB card at all
    peak RAM         11.43 GB working set
    peak VRAM        3189 MiB of 4095   (906 MiB left, enough for the 1M memory layer)

Correction carried into this file: an earlier run reported VRAM 202 MiB because it sampled
nvidia-smi before and after the process instead of during it. The real peak is 3189 MiB. Any
planning that assumed 3.4 GB of headroom was wrong.

The server exposes the OpenAI chat/completions API, so anything that speaks that protocol --
DeepSeek Harness, an OpenAI SDK client, curl -- can use it without a shim.

Usage:
    python serve_gptoss.py                 # start on 127.0.0.1:8080
    python serve_gptoss.py --port 8080     # explicit
    python serve_gptoss.py --foreground    # run in this console
"""
import argparse
import io
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
LLAMA_SERVER = r"D:\models\llamacpp\llama-server.exe"
MODEL = r"D:\models\gpt-oss-20b-MXFP4.gguf"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# measured best on this machine; see n200/n201
BASE_ARGS = ["-ngl", "99", "--n-cpu-moe", "21", "-t", "8",
             "-c", "8192", "-np", "1", "--temp", "0",
             "--jinja"]


def say(*a):
    print(*a, flush=True)


def wait_ready(port, timeout=180):
    url = "http://127.0.0.1:%d/health" % port
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(1.0)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--n-cpu-moe", type=int, default=21)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--foreground", action="store_true")
    a = ap.parse_args()

    if not os.path.exists(LLAMA_SERVER):
        raise SystemExit("llama-server not found at %s" % LLAMA_SERVER)
    if not os.path.exists(a.model):
        raise SystemExit("model not found at %s" % a.model)

    args = [LLAMA_SERVER, "-m", a.model,
            "-ngl", "99", "--n-cpu-moe", str(a.n_cpu_moe), "-t", str(a.threads),
            "-c", str(a.ctx), "-np", "1", "--temp", "0", "--jinja",
            "--host", a.host, "--port", str(a.port)]

    say("=" * 72)
    say("GPT-OSS 20B  OpenAI-compatible endpoint")
    say("=" * 72)
    say("  model   %s (%.2f GB)" % (os.path.basename(a.model),
                                   os.path.getsize(a.model) / 1e9))
    say("  config  n-cpu-moe %d, threads %d, ctx %d" % (a.n_cpu_moe, a.threads, a.ctx))
    say("  url     http://%s:%d/v1" % (a.host, a.port))
    say("  expect  ~14 tok/s, 11.4 GB RAM, 3.2 GB VRAM")
    say("")

    if a.foreground:
        os.chdir(os.path.dirname(LLAMA_SERVER))
        os.execv(LLAMA_SERVER, args)          # replace this process
        return

    log = os.path.join(RUNS, "gptoss_server.log")
    os.makedirs(RUNS, exist_ok=True)
    lf = io.open(log, "w", encoding="utf-8")
    p = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT,
                         cwd=os.path.dirname(LLAMA_SERVER))
    say("  pid %d, log %s" % (p.pid, log))
    say("  waiting for the model to load (about 30-60 s)...")
    t = wait_ready(a.port)
    if t is None:
        say("  DID NOT BECOME READY in 180 s; last log lines:")
        lf.flush()
        with io.open(log, encoding="utf-8", errors="replace") as fh:
            for ln in fh.read().splitlines()[-12:]:
                say("    " + ln)
        p.terminate()
        raise SystemExit(1)

    say("  READY in %.0f s" % t)
    say("")
    say("  try it:")
    say('    curl http://127.0.0.1:%d/v1/chat/completions \\' % a.port)
    say('      -H "Content-Type: application/json" \\')
    say('      -d \'{"model":"gpt-oss-20b","messages":'
        '[{"role":"user","content":"用一句话解释重力"}],"max_tokens":128}\'')

    # a real request, so "ready" is not the only evidence
    say("\n  smoke test:")
    import json as _json
    body = _json.dumps({"model": "gpt-oss-20b",
                        "messages": [{"role": "user",
                                      "content": "用一句话解释什么是重力。"}],
                        "max_tokens": 96, "temperature": 0}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % a.port,
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            d = _json.loads(r.read().decode())
        dt = time.time() - t0
        msg = d["choices"][0]["message"]
        text = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        usage = d.get("usage", {})
        say("    %.1f s | %s completion tokens | %.1f tok/s"
            % (dt, usage.get("completion_tokens", "?"),
               (usage.get("completion_tokens") or 0) / max(dt, 1e-9)))
        if reasoning:
            say("    reasoning: %s" % reasoning[:100].replace("\n", " "))
        say("    answer   : %s" % (text[:160].replace("\n", " ") or "(empty)"))
    except Exception as e:
        say("    smoke test failed: %s: %s" % (type(e).__name__, str(e)[:120]))

    info = {"pid": p.pid, "port": a.port, "host": a.host,
            "url": "http://%s:%d/v1" % (a.host, a.port),
            "model": a.model, "n_cpu_moe": a.n_cpu_moe, "threads": a.threads,
            "ctx": a.ctx, "log": log,
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(info, io.open(os.path.join(RUNS, "gptoss_server.json"), "w",
                            encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\n  server info -> %s" % os.path.join(RUNS, "gptoss_server.json"))
    say("  leave it running; kill with: taskkill /PID %d /F" % p.pid)


if __name__ == "__main__":
    main()
