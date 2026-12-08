"""download GitHub-Python (902 MB, single zip) and verify it.

Same verified path as the Chinese corpora:
    listing  GET /datasets/api/v2/datasets/{name-with-comma}/r/main
    resolve  GET /datasets/resolve/{dataset_id}/main/{path}   -> 302 -> signed url
    single stream with resume, then an integrity check

dataset id 1833, path /raw/data_minimal.zip
The integrity check is a zip CRLF test, because the last time concurrency was used the gzip
CRC failed (n70) -- so the check is not optional.
"""
import json
import os
import sys
import time
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
DEST = os.path.join(ROOT, "data", "corpus")

JWT = json.load(open(os.path.join(RUNS, "openxlab_jwt.json"), encoding="utf-8"))
TOK = JWT["data"]["data"]["jwt"]
BARE = TOK.replace("Bearer ", "")
HOST = "https://openxlab.org.cn"
H = {"accept": "application/json", "Authorization": TOK}
C = {"opendatalab_session": BARE, "ssouid": "534100996"}

DS_ID = 1833
PATH = "/raw/data_minimal.zip"
OUT = os.path.join(DEST, "data_minimal.zip")


def resolve(ds_id, path):
    u = "%s/datasets/resolve/%s/main/%s" % (HOST, ds_id, path.lstrip("/"))
    r = requests.get(u, headers=H, cookies=C, timeout=40, allow_redirects=False)
    if r.status_code in (301, 302, 303, 307, 308):
        return r.headers.get("location")
    print("   resolve", r.status_code, r.text[:120])
    return None


def main():
    os.makedirs(DEST, exist_ok=True)
    print("=== GitHub-Python -> %s ===" % OUT)

    url = resolve(DS_ID, PATH)
    if not url:
        return
    total = int(requests.head(url, timeout=40, allow_redirects=True)
                .headers.get("content-length") or 0)
    print("   total %.2f MB" % (total / 1e6))

    for attempt in range(8):
        have = os.path.getsize(OUT) if os.path.exists(OUT) else 0
        if total and have >= total:
            break
        headers = {"Range": "bytes=%d-" % have} if have else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=180,
                              allow_redirects=True) as r:
                mode = "ab" if (have and r.status_code == 206) else "wb"
                if mode == "wb":
                    have = 0
                r.raise_for_status()
                t0, last = time.time(), have
                with open(OUT, mode) as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
                        have += len(chunk)
                        if total and (have - last) > (96 << 20):
                            last = have
                            print("      %5.1f%%  %.0f/%.0f MB  %.1f MB/s"
                                  % (100 * have / total, have / 1e6, total / 1e6,
                                     (have - last) / 1e6 / max(0.5, time.time() - t0)))
            break
        except Exception as e:
            print("   attempt %d: %s" % (attempt + 1, type(e).__name__))
            time.sleep(2 + 2 * attempt)

    size = os.path.getsize(OUT) if os.path.exists(OUT) else 0
    print("   wrote %.2f MB" % (size / 1e6))

    print("\n=== integrity ===")
    try:
        with zipfile.ZipFile(OUT) as z:
            names = z.namelist()
            bad = z.testzip()
            print("   entries: %d" % len(names))
            print("   first entry with a CRC error: %s" % (bad or "none"))
            total_size = sum(i.file_size for i in z.infolist())
            print("   uncompressed: %.2f MB" % (total_size / 1e6))
            for n in names[:8]:
                print("      %-56s %9.2f MB" % (n, z.getinfo(n).file_size / 1e6))
            # a sample of actual code
            sample = next((n for n in names if n.endswith(".py")), None)
            if sample:
                with z.open(sample) as fh:
                    head = fh.read(600).decode("utf-8", errors="replace")
                print("\n   sample from %s:" % sample)
                for line in head.split("\n")[:8]:
                    print("      " + line[:100])
    except Exception as e:
        print("   ZIP OPEN FAILED: %s %s" % (type(e).__name__, str(e)[:160]))


if __name__ == "__main__":
    main()
