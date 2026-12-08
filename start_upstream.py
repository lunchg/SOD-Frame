"""start_upstream.py -- launch llama-server for gpt-oss 20B with the measured configuration.

The configuration is the one n200/n201/n204 measured as best on this machine:

    --n-cpu-moe 21   21 of 24 layers' expert tensors stay on the CPU (12 GB model, 4 GB card)
    -t 8             8 threads; 16 was slower
    -c 65536         64K context, which n206 measured as workable with quantised KV
    -ctk/-ctv q4_0   KV quantisation, without which 32K does not fit

Kept as a file because passing a multi-line Python program through PowerShell mangles the
quoting, which has cost several restarts this session.
"""
import os
import subprocess
import sys
import time
import urllib.request

LL = r"D:\models\llamacpp\llama-server.exe"
MODEL = r"D:\models\gpt-oss-20b-MXFP4.gguf"
LOG = r"D:\SeaCoT\runs\upstream.log"

ARGS = [LL, "-m", MODEL,
        "-ngl", "99", "--n-cpu-moe", "21", "-t", "8",
        "-c", "65536", "-np", "1", "--temp", "0", "--jinja",
        "-ctk", "q4_0", "-ctv", "q4_0",
        "--host", "127.0.0.1", "--port", "8080"]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    log = open(LOG, "w", encoding="utf-8")
    p = subprocess.Popen(ARGS, stdout=log, stderr=subprocess.STDOUT,
                         cwd=os.path.dirname(LL))
    print("pid %d" % p.pid, flush=True)
    for i in range(150):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=3) as r:
                if r.status == 200:
                    print("READY after %ds" % (i * 2), flush=True)
                    break
        except Exception:
            pass
        time.sleep(2)
    else:
        print("NOT READY", flush=True)
        sys.exit(1)
    p.wait()


if __name__ == "__main__":
    main()
