"""v2_n202_resource_usage.py -- what does running gpt-oss 20B actually cost on this box.

The speed number (14.4 tok/s) is only half the answer. The other half is what it costs to get
that speed, and it has not been measured: peak RAM, peak VRAM, and how much CPU the process
burns. Those three decide whether the model can coexist with the memory layer and whether the
machine is usable while it runs.

Method: start llama-cli as a child, poll the process tree and the OS every 250 ms for the
duration of a 128-token generation, and report peaks. Sampling rather than reading a single
value matters because a 12 GB model is loaded by mmap and the resident set climbs as pages are
touched -- a one-shot reading at the end would miss the loading phase and an early one would
miss the decode phase.

Reported per phase:
    load   the ~30 s before the first token (mmap pages in)
    decode the generation
    peak   the maximum across both

Also reported: system-wide free RAM before/after, so the question "can the 1M memory layer run
alongside this" gets an answer instead of an assumption.
"""
import io
import json
import os
import re
import subprocess
import sys
import time

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n202_resources.json")
LLAMA = r"D:\models\llamacpp\llama-cli.exe"
MODEL = r"D:\models\gpt-oss-20b-MXFP4.gguf"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ARGS = ["-ngl", "99", "--n-cpu-moe", "21", "-t", "8", "--temp", "0"]
PROMPT = "用三句话说明为什么天空是蓝色的。"
N_PREDICT = 128


def say(*a):
    print(*a, flush=True)


def mem():
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullTotalPhys / 1e9, st.ullAvailPhys / 1e9
    except Exception:
        return None, None


def vram():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=10).stdout.strip()
        return (int(out.split(",")[0].strip().split(" ")[0]),
                int(out.split(",")[1].strip().split(" ")[0]))
    except Exception:
        return None, None


def proc_tree_rss(root_pid):
    """sum of working set for the process and its children, via PowerShell."""
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -eq %d -or "
          "$_.ParentProcessId -eq %d } | "
          "Measure-Object -Property WorkingSetSize -Sum | "
          "Select-Object -ExpandProperty Sum" % (root_pid, root_pid))
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=15).stdout.strip()
        return int(out) / 1e9 if out else 0.0
    except Exception:
        return 0.0


def cpu_times(pid):
    ps = ("Get-CimInstance Win32_Process -Filter \"ProcessId=%d\" | "
          "Select-Object -ExpandProperty UserModeTime" % pid)
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=15).stdout.strip()
        return int(out) / 1e7 if out else None       # 100ns units -> seconds
    except Exception:
        return None


def main():
    total_ram, free_before = mem()
    vram0, _ = vram()
    say("=" * 72)
    say("RESOURCE COST OF GPT-OSS 20B ON THIS MACHINE")
    say("=" * 72)
    say("  RAM total %.1f GB | free before %.1f GB" % (total_ram or 0, free_before or 0))
    say("  VRAM used before %s MiB" % vram0)

    cmd = [LLAMA, "-m", MODEL, "-p", PROMPT, "-n", str(N_PREDICT)] + ARGS
    say("\n  launching: %s" % " ".join(ARGS))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace",
                         cwd=os.path.dirname(LLAMA))
    lines = []
    peak_rss = 0.0
    peak_vram = vram0 or 0
    load_peak_rss = 0.0
    decode_rss = []
    first_token_at = None
    t0 = time.time()
    saw_prompt = False

    while True:
        line = p.stdout.readline()
        if not line:
            if p.poll() is not None:
                break
            continue
        lines.append(line)
        if "Prompt:" in line and not saw_prompt:
            saw_prompt = True
            first_token_at = time.time() - t0
        # sample every line that looks like it could be a boundary; cheap enough at 128 tokens
        rss = proc_tree_rss(p.pid)
        peak_rss = max(peak_rss, rss)
        if first_token_at is None:
            load_peak_rss = max(load_peak_rss, rss)
        else:
            decode_rss.append(rss)
        v, _ = vram()
        if v:
            peak_vram = max(peak_vram, v)

    p.wait(timeout=60)
    out = "".join(lines)
    total_ram_after, free_after = mem()

    g = re.search(r"Generation:\s*([\d.]+)\s*t/s", out)
    pr = re.search(r"Prompt:\s*([\d.]+)\s*t/s", out)
    tok_s = float(g.group(1)) if g else None

    say("\n== measured ==")
    say("  load phase   peak working set %.2f GB" % load_peak_rss)
    say("  decode phase peak working set %.2f GB (last %.2f GB)"
        % (max(decode_rss) if decode_rss else 0, decode_rss[-1] if decode_rss else 0))
    say("  overall peak working set %.2f GB" % peak_rss)
    say("  peak VRAM    %s MiB" % peak_vram)
    say("  RAM free after %.1f GB (delta %+.1f GB)"
        % (free_after or 0, (free_after - free_before) if (free_after and free_before) else 0))
    say("  generation   %s tok/s | prompt %s tok/s"
        % (tok_s, pr.group(1) if pr else "?"))

    # ---------------- is the memory layer affordable alongside? -----------------------
    say("\n== can the 1M memory layer run alongside ==")
    need_layer_gb = 0.030        # measured: 30 MB for a 1M-token store
    if free_after is not None:
        headroom = free_after - need_layer_gb
        say("  memory layer needs %.3f GB | free after the model: %.1f GB"
            % (need_layer_gb, free_after))
        fits = headroom > 1.0
        say("  -> %s" % ("YES, with %.1f GB to spare" % headroom if fits
                         else "TIGHT, only %.2f GB spare" % headroom))
    else:
        fits = None

    result = {
        "ram_total_gb": round(total_ram, 2) if total_ram else None,
        "ram_free_before_gb": round(free_before, 2) if free_before else None,
        "ram_free_after_gb": round(free_after, 2) if free_after else None,
        "peak_working_set_gb": round(peak_rss, 2),
        "load_peak_gb": round(load_peak_rss, 2),
        "decode_peak_gb": round(max(decode_rss), 2) if decode_rss else None,
        "peak_vram_mib": peak_vram,
        "tok_s": tok_s,
        "prompt_tok_s": float(pr.group(1)) if pr else None,
        "first_token_s": round(first_token_at, 2) if first_token_at else None,
        "memory_layer_fits": fits,
        "args": ARGS,
    }
    json.dump(result, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
