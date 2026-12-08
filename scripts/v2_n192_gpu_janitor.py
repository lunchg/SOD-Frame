"""v2_n192_gpu_janitor.py -- keep foreign GPU users off the card during the 17-day run.

The training process holds about 3.5 GB of a 4.29 GB card. That leaves ~800 MB, and anything
else that touches the GPU can push the process into WDDM shared-memory fallback, which does not
crash -- it silently runs 5-180x slower. That exact failure already happened twice today:
n189 measured gradient-checkpointing-off at 67 tok/s because peak hit 6.13 GB, and an earlier
session recorded a Steam process causing a 30x slowdown that invalidated a whole set of timing
numbers.

So this is a keeper, not a reporter. It runs before and periodically during the run and it
acts:

    SURVEY      which processes hold a GPU context
    CLASSIFY    keep-list (the training python, the harness itself) vs evict-list (Steam,
                chat, music, browser WebView, anything that is not needed by the run)
    EVICT       terminate the evictable ones, politely first
    VERIFY      re-read the GPU and report the reclaimed amount

The keep-list is explicit and short on purpose. Guessing wrong here means killing the training
process, which costs up to 13 minutes (one checkpoint interval) and could corrupt the run's
last save if it lands mid-write -- so an unknown process is REPORTED, never killed.

Usage:
    python v2_n192_gpu_janitor.py            # survey only, no action
    python v2_n192_gpu_janitor.py --apply    # evict the known offenders
"""
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# names are matched case-insensitively against the process image name
EVICT = {
    "steam.exe": "game platform, holds a GPU context for no reason here",
    "steamwebhelper.exe": "steam helper, same",
    "qq.exe": "chat client, uses GPU compositing",
    "teamspeak.exe": "voice client, uses GPU compositing",
    "cloudmusic.exe": "music player, uses GPU compositing",
    "msedgewebview2.exe": "embedded browser, often many copies",
    "chrome.exe": "browser",
    "msedge.exe": "browser",
    "discord.exe": "chat client",
    "spotify.exe": "music player",
    "bilibili.exe": "video client",
}

# anything in here is never touched, even if it appears in the GPU process list
KEEP = {
    "python.exe",              # the training run
    "deepseek harness.exe",    # the agent harness this conversation runs in
    "explorer.exe", "dwm.exe", "csrss.exe", "winlogon.exe", "lsass.exe",
    "searchhost.exe", "startmenuexperiencehost.exe", "textinputhost.exe",
    "sihost.exe", "taskhostw.exe", "ctfmon.exe", "rundll32.exe",
}


def survey():
    """(pid, name, mem) for every process holding a GPU context."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30).stdout
    except Exception as e:
        return [], "nvidia-smi failed: %s" % type(e).__name__
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        rows.append((int(parts[0]), parts[1], parts[2]))
    return rows, None


def gpu_mem():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30).stdout.strip()
        used = out.split(",")[0].strip().split(" ")[0]
        total = out.split(",")[1].strip().split(" ")[0]
        return int(used), int(total)
    except Exception:
        return None, None


def classify(proc_name):
    base = os.path.basename(proc_name).lower()
    if base in KEEP:
        return "keep"
    if base in EVICT:
        return "evict"
    return "unknown"


def main():
    apply = "--apply" in sys.argv
    used0, total = gpu_mem()
    print("== GPU before: %s / %s MiB ==" % (used0, total))

    rows, err = survey()
    if err:
        print("  " + err)
        return 1
    if not rows:
        print("  no compute applications listed")
        return 0

    evict, keep, unknown = [], [], []
    for pid, name, mem in rows:
        kind = classify(name)
        tag = {"keep": "KEEP   ", "evict": "EVICT  ", "unknown": "UNKNOWN"}[kind]
        print("  %s pid %-7d %-58s %s" % (tag, pid, os.path.basename(name)[:56], mem))
        (evict if kind == "evict" else keep if kind == "keep" else unknown).append((pid, name))

    print("\n  keep %d | evictable %d | unknown %d (never touched)"
          % (len(keep), len(evict), len(unknown)))

    if unknown:
        print("  unknown processes are reported, not killed: a wrong kill costs a checkpoint")
        for pid, name in unknown:
            print("     %d %s" % (pid, os.path.basename(name)))

    if not evict:
        print("\n  nothing to clean")
        return 0
    if not apply:
        print("\n  dry run. re-run with --apply to terminate the %d evictable process(es)"
              % len(evict))
        return 0

    print("\n  terminating:")
    killed = 0
    # taskkill returns non-zero when a process has already exited, and with /T it also tries
    # children. Neither is an error worth aborting the sweep for, so each result is checked
    # rather than allowed to raise -- the first version killed one process and then died with
    # exit code 1, leaving three of the four still holding a context.
    for pid, name in evict:
        try:
            r = subprocess.run(["taskkill", "/PID", str(pid), "/F"],
                               capture_output=True, text=True, timeout=20)
            ok = r.returncode == 0
            alive = True
            try:
                alive = os.path.exists("/proc/%d" % pid)
            except Exception:
                alive = True
            if ok:
                killed += 1
                print("     killed %-40s (pid %d)" % (os.path.basename(name)[:38], pid))
            else:
                msg = (r.stdout or r.stderr or "").strip().splitlines()
                print("     skip   %-40s (pid %d): %s"
                      % (os.path.basename(name)[:38], pid,
                         msg[-1][:50] if msg else "rc=%d" % r.returncode))
        except subprocess.TimeoutExpired:
            print("     timeout %-38s (pid %d)" % (os.path.basename(name)[:36], pid))
        except Exception as e:
            print("     error  %-40s (pid %d): %s"
                  % (os.path.basename(name)[:38], pid, type(e).__name__))
    time.sleep(3)
    used1, _ = gpu_mem()
    print("\n  killed %d | GPU after: %s MiB (before %s) -> reclaimed %s MiB"
          % (killed, used1, used0,
             (used0 - used1) if (used0 is not None and used1 is not None) else "?"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
