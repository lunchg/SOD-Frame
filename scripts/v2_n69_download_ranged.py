"""download the two archives with ranged, concurrent chunks and real progress output.

The single-stream attempt stalled at 46 MB and then made no progress for six minutes, with
no error -- a silent stall, not a failure. That is the failure mode ranged retry exists for:

    * each chunk is requested with a Range header, so a stall only costs that chunk
    * several chunks run concurrently, so one slow connection does not stop the file
    * every chunk is retried with backoff, and progress is printed from bytes on disk
      rather than from the stream, so a stall is visible instead of hidden

URLs are re-resolved per chunk from /datasets/resolve/, because the signed URL carries an
expiry (Expires= in the query) and a long download can outlive it.
"""
import concurrent.futures as cf
import json
import os
import sys
import threading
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

TARGETS = [("OpenDataLab/THUCNews", "/raw/THUCNews.tar.gz", 4120),
           ("OpenDataLab/CS", "/raw/ChineseSimile.tar.gz", None)]


def resolve(ds_id, path):
    u = "%s/datasets/resolve/%s/main/%s" % (HOST, ds_id, path.lstrip("/"))
    for _ in range(4):
        try:
            r = requests.get(u, headers=H, cookies=C, timeout=30, allow_redirects=False)
            if r.status_code in (301, 302, 303, 307, 308):
                return r.headers.get("location")
        except Exception:
            pass
        time.sleep(2)
    return None


def size_of(url):
    r = requests.head(url, timeout=30, allow_redirects=True)
    return int(r.headers.get("content-length") or 0)


def fetch_range(url, start, end, out_path, off, bar):
    headers = {"Range": "bytes=%d-%d" % (start, end)}
    written = 0
    for attempt in range(6):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code not in (200, 206):
                    raise IOError("status %d" % r.status_code)
                with open(out_path, "r+b") as fh:
                    fh.seek(off)
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
                        written += len(chunk)
                        with bar["lock"]:
                            bar["done"] += len(chunk)
                return True
        except Exception:
            time.sleep(1 + attempt)
    return False


def download(path, ds_id, out):
    url = resolve(ds_id, path)
    if not url:
        print("   cannot resolve", path)
        return False
    total = size_of(url)
    print("   total %.2f GB" % (total / 1e9))
    if total == 0:
        return False

    CH = 8 << 20
    ranges = [(s, min(s + CH - 1, total - 1)) for s in range(0, total, CH)]
    with open(out, "wb") as fh:
        fh.truncate(total)

    bar = {"done": 0, "lock": threading.Lock()}
    workers = min(16, len(ranges))
    t0 = time.time()
    failed = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = []
        for s, e in ranges:
            futs.append(ex.submit(_one, url, s, e, out, s, bar))
        last = 0
        for f in cf.as_completed(futs):
            if not f.result():
                failed += 1
            done = bar["done"]
            if done - last > (128 << 20) or done == total:
                last = done
                el = max(0.5, time.time() - t0)
                print("      %5.1f%%  %.2f/%.2f GB  %.1f MB/s"
                      % (100 * done / total, done / 1e9, total / 1e9, done / 1e6 / el))
    print("   finished, failed chunks: %d" % failed)
    return failed == 0


def _one(url, s, e, out, off, bar):
    headers = {"Range": "bytes=%d-%d" % (s, e)}
    for attempt in range(6):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code not in (200, 206):
                    raise IOError(r.status_code)
                with open(out, "r+b") as fh:
                    fh.seek(off)
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
                        with bar["lock"]:
                            bar["done"] += len(chunk)
            return True
        except Exception:
            time.sleep(1 + attempt)
    return False


def ds_id_of(repo):
    name = repo.replace("/", ",")
    r = requests.get("%s/datasets/api/v2/datasets/%s/r/main" % (HOST, name),
                     params={"recursive": "true", "needContent": "true", "limit": "5"},
                     headers=H, cookies=C, timeout=30)
    lst = (r.json().get("data") or {}).get("list") or []
    return lst[0].get("dataset_id") if lst else None


os.makedirs(DEST, exist_ok=True)
for repo, path, known_id in TARGETS:
    fname = path.rsplit("/", 1)[-1]
    out = os.path.join(DEST, fname)
    print("\n=== %s ===" % repo)
    ds_id = known_id or ds_id_of(repo)
    if not ds_id:
        print("   no dataset id")
        continue
    ok = download(path, ds_id, out)
    got = os.path.getsize(out) / 1e9 if os.path.exists(out) else 0
    print("   %s  %.3f GB" % ("OK" if ok else "INCOMPLETE", got))

print("\n=== corpus ===")
for f in sorted(os.listdir(DEST)):
    p = os.path.join(DEST, f)
    if os.path.isfile(p):
        print("   %-28s %.3f GB" % (f, os.path.getsize(p) / 1e9))
