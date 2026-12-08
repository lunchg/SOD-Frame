"""download both archives, with the URL obtained the way the SDK actually does it.

The decisive detail, read from openxlab/dataset/client/api.py line 141:

    GET {host}/datasets/resolve/{dataset_id}/main/{path}     <- NO /api/v2 prefix
        allow_redirects=False -> 302 Location = signed OSS url

The listing endpoint DOES use /api/v2, so the two calls have different prefixes; using one
prefix for both was why resolve kept returning 404.

Files:
    dataset 4120 (THUCNews)  /raw/THUCNews.tar.gz        1180 MB
    dataset  CS              /raw/ChineseSimile.tar.gz    513 MB

Downloads with resume: if a partial file exists it is continued with a Range request, so a
dropped connection does not restart 1.2 GB.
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

TARGETS = [("OpenDataLab/THUCNews", "/raw/THUCNews.tar.gz"),
           ("OpenDataLab/CS", "/raw/ChineseSimile.tar.gz")]


def dataset_id(repo):
    name = repo.replace("/", ",")
    r = requests.get("%s/datasets/api/v2/datasets/%s/r/main" % (HOST, name),
                     params={"recursive": "true", "needContent": "true", "limit": "5"},
                     headers=H, cookies=C, timeout=30)
    lst = (r.json().get("data") or {}).get("list") or []
    return lst[0].get("dataset_id") if lst else None


def signed_url(ds_id, path):
    u = "%s/datasets/resolve/%s/main/%s" % (HOST, ds_id, path.lstrip("/"))
    r = requests.get(u, headers=H, cookies=C, timeout=30, allow_redirects=False)
    if r.status_code in (301, 302, 303, 307, 308):
        return r.headers.get("location")
    print("   resolve %s: %s" % (r.status_code, r.text[:120]))
    return None


def download(url, out):
    pos = os.path.getsize(out) if os.path.exists(out) else 0
    headers = {"Range": "bytes=%d-" % pos} if pos else {}
    with requests.get(url, headers=headers, stream=True, timeout=180,
                      allow_redirects=True) as r:
        if pos and r.status_code == 206:
            mode = "ab"
            total = pos + int(r.headers.get("content-length") or 0)
        else:
            mode = "wb"
            pos = 0
            total = int(r.headers.get("content-length") or 0)
        r.raise_for_status()
        done, t0, last = pos, time.time(), 0
        with open(out, mode) as fh:
            for chunk in r.iter_content(1 << 22):
                fh.write(chunk)
                done += len(chunk)
                if total and done - last > (96 << 20):
                    last = done
                    print("      %5.1f%%  %.2f/%.2f GB  %.1f MB/s"
                          % (100 * done / total, done / 1e9, total / 1e9,
                             (done - pos) / 1e6 / max(0.5, time.time() - t0)))
    return done


os.makedirs(DEST, exist_ok=True)
for repo, path in TARGETS:
    fname = path.rsplit("/", 1)[-1]
    out = os.path.join(DEST, fname)
    print("\n=== %s ===" % repo)
    if os.path.exists(out) and os.path.getsize(out) > 100 << 20:
        print("   already present: %.2f GB" % (os.path.getsize(out) / 1e9))
        continue
    ds_id = dataset_id(repo)
    print("   dataset_id:", ds_id)
    url = signed_url(ds_id, path)
    if not url:
        continue
    t0 = time.time()
    n = download(url, out)
    print("   done: %.2f GB in %.0fs" % (n / 1e9, time.time() - t0))

print("\n=== corpus ===")
for f in sorted(os.listdir(DEST)):
    p = os.path.join(DEST, f)
    if os.path.isfile(p):
        print("   %-28s %.3f GB" % (f, os.path.getsize(p) / 1e9))
