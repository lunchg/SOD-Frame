"""re-download THUCNews with a SINGLE stream, and verify the CRC before accepting it.

The ranged concurrent version wrote a corrupt file: gzip reports
    CRC check failed 0xd6b5ff45 != 0x832d74b0
Because each worker opened the file with open(path, "r+b") on every retry, and a retry that
had already written part of a chunk rewrote the same offsets from a different starting
point -- so byte ranges were interleaved. Concurrency is only safe with an independent
file descriptor per chunk kept open for the whole chunk, and even then only if the server
honours Range for every request.

So: one stream, one writer, no shared offsets. Progress is derived from bytes on disk, and
each attempt resumes from the current on-disk length with a Range request. The file is only
accepted if gzip can read it to the end.
"""
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

JWT = json.load(open(r"D:\SeaCoT\runs\openxlab_jwt.json", encoding="utf-8"))
TOK = JWT["data"]["data"]["jwt"]
BARE = TOK.replace("Bearer ", "")
HOST = "https://openxlab.org.cn"
DEST = r"D:\SeaCoT\data\corpus"

H = {"accept": "application/json", "Authorization": TOK}
C = {"opendatalab_session": BARE, "ssouid": "534100996"}

REPO_FILE = ("/raw/THUCNews.tar.gz", 4120, "THUCNews.tar.gz")


def resolve(ds_id, path):
    u = "%s/datasets/resolve/%s/main/%s" % (HOST, ds_id, path.lstrip("/"))
    r = requests.get(u, headers=H, cookies=C, timeout=30, allow_redirects=False)
    if r.status_code in (301, 302, 303, 307, 308):
        return r.headers.get("location")
    print("   resolve %s" % r.status_code)
    return None


def total_size(url):
    r = requests.head(url, timeout=30, allow_redirects=True)
    return int(r.headers.get("content-length") or 0)


def fetch(url, out, total, attempts=8):
    """single-writer, resumable"""
    for a in range(attempts):
        have = os.path.getsize(out) if os.path.exists(out) else 0
        if total and have >= total:
            return have
        headers = {"Range": "bytes=%d-" % have} if have else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=120,
                              allow_redirects=True) as r:
                if have and r.status_code == 200:
                    # server ignored the range: restart cleanly rather than interleave
                    have = 0
                    mode = "wb"
                else:
                    mode = "ab" if have else "wb"
                r.raise_for_status()
                t0, last = time.time(), have
                with open(out, mode) as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
                        have += len(chunk)
                        if total and (have - last) > (128 << 20):
                            last = have
                            el = max(0.5, time.time() - t0)
                            print("      %5.1f%%  %.2f/%.2f GB  %.1f MB/s  (attempt %d)"
                                  % (100 * have / total, have / 1e9, total / 1e9,
                                     (have - last + (have - last)) / 1e6 / el, a + 1))
                return have
        except Exception as e:
            print("   attempt %d: %s %s" % (a + 1, type(e).__name__, str(e)[:80]))
            time.sleep(2 + 2 * a)
    return os.path.getsize(out) if os.path.exists(out) else 0


def gzip_ok(path):
    import gzip
    try:
        with gzip.open(path, "rb") as fh:
            n = 0
            while True:
                b = fh.read(1 << 24)
                if not b:
                    break
                n += len(b)
        return True, n
    except Exception as e:
        return False, str(e)[:120]


path, ds_id, fname = REPO_FILE
out = os.path.join(DEST, fname)
os.makedirs(DEST, exist_ok=True)
print("=== %s ===" % fname)

# remove the corrupt file from the concurrent attempt
if os.path.exists(out):
    os.remove(out)
    print("   removed the corrupt copy")

url = resolve(ds_id, path)
total = total_size(url)
print("   total %.3f GB" % (total / 1e9))
n = fetch(url, out, total)
print("   wrote %.3f GB" % (n / 1e9))

ok, info = gzip_ok(out)
print("   gzip integrity: %s (%s)" % (ok, info if not ok else "%.2f GB decompressed" % (info / 1e9)))
if not ok:
    print("   STILL CORRUPT -- will not be used")
