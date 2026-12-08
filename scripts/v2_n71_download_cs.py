"""download CS (ChineseSimile) the same way, and verify it.

Same single-stream path as THUCNews, which measured clean:
    1.180 GB downloaded, gzip integrity True, 1.57 GB decompressed.

Only difference: this one needs its dataset_id looked up, since it was not passed in.
"""
import gzip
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

REPO = "OpenDataLab/CS"
PATH = "/raw/ChineseSimile.tar.gz"
OUT = os.path.join(DEST, "ChineseSimile.tar.gz")


def ds_id_of(repo):
    name = repo.replace("/", ",")
    r = requests.get("%s/datasets/api/v2/datasets/%s/r/main" % (HOST, name),
                     params={"recursive": "true", "needContent": "true", "limit": "5"},
                     headers=H, cookies=C, timeout=30)
    lst = (r.json().get("data") or {}).get("list") or []
    return lst[0].get("dataset_id") if lst else None


def resolve(ds_id, path):
    u = "%s/datasets/resolve/%s/main/%s" % (HOST, ds_id, path.lstrip("/"))
    r = requests.get(u, headers=H, cookies=C, timeout=30, allow_redirects=False)
    if r.status_code in (301, 302, 303, 307, 308):
        return r.headers.get("location")
    print("   resolve", r.status_code, r.text[:120])
    return None


ds_id = ds_id_of(REPO)
print("dataset_id:", ds_id)
url = resolve(ds_id, PATH)
total = int(requests.head(url, timeout=30, allow_redirects=True)
            .headers.get("content-length") or 0)
print("total %.3f GB" % (total / 1e9))

have = 0
for attempt in range(8):
    have = os.path.getsize(OUT) if os.path.exists(OUT) else 0
    if total and have >= total:
        break
    headers = {"Range": "bytes=%d-" % have} if have else {}
    try:
        with requests.get(url, headers=headers, stream=True, timeout=120,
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
                    if total and (have - last) > (128 << 20):
                        last = have
                        print("      %5.1f%%  %.2f/%.2f GB"
                              % (100 * have / total, have / 1e9, total / 1e9))
        break
    except Exception as e:
        print("   attempt %d: %s" % (attempt + 1, type(e).__name__))
        time.sleep(2 + 2 * attempt)

print("wrote %.3f GB" % (have / 1e9))
try:
    with gzip.open(OUT, "rb") as fh:
        n = 0
        while True:
            b = fh.read(1 << 24)
            if not b:
                break
            n += len(b)
    print("gzip integrity: True (%.2f GB decompressed)" % (n / 1e9))
except Exception as e:
    print("gzip integrity: FAILED", str(e)[:120])
