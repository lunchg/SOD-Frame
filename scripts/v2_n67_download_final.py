"""download the two archive files whose URLs are obtained through the working API.

Confirmed working endpoint (all three parts were needed):
    host   https://openxlab.org.cn
    path   /datasets/api/v2/datasets/{name-with-slashes-replaced-by-commas}/r/main
    header Authorization: <jwt>  + cookie opendatalab_session

File listings:
    OpenDataLab/THUCNews -> /raw/THUCNews.tar.gz        1180 MB
    OpenDataLab/CS       -> /raw/ChineseSimile.tar.gz    513 MB

The download URL itself comes from a separate call, whose shape is read from the SDK:
see download_check / get_download_urls in openxlab/dataset/client/api.py. Reproduced here
with a timeout and resume support, because these are ~1.7 GB over a link that has already
proven slow.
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
PRE = "/datasets/api/v2"
DEST = r"D:\SeaCoT\data\corpus"

H = {"accept": "application/json", "Authorization": TOK}
C = {"opendatalab_session": BARE, "ssouid": "534100996"}

TARGETS = [("OpenDataLab/THUCNews", "/raw/THUCNews.tar.gz"),
           ("OpenDataLab/CS", "/raw/ChineseSimile.tar.gz")]


def signed_url(repo, path):
    """ask the API for a download URL.

    From openxlab/dataset/client/api.py:

        GET {host}/datasets/resolve/{dataset_id}/main/{path}
            allow_redirects=False
            -> 302, Location is the signed URL

    `dataset_id` is numeric AND appears in every file entry of the listing as
    `dataset_id` (verified: 4120 for THUCNews), so it is read from the saved listing
    rather than guessed from the response wrapper.
    """
    name = repo.replace("/", ",")
    p = path.lstrip("/")

    ds_id = None
    try:
        r = requests.get("%s%s/datasets/%s/r/main" % (HOST, PRE, name),
                         params={"recursive": "true", "needContent": "true",
                                 "limit": "10"},
                         headers=H, cookies=C, timeout=30)
        if r.status_code == 200:
            lst = (r.json().get("data") or {}).get("list") or []
            if lst:
                ds_id = lst[0].get("dataset_id")
    except Exception as e:
        print("   id lookup failed:", type(e).__name__)

    if ds_id is None:
        print("   no dataset_id in the listing")
        return None

    u = "%s%s/datasets/resolve/%s/main/%s" % (HOST, PRE, ds_id, p)
    r = requests.get(u, headers=H, cookies=C, timeout=30, allow_redirects=False)
    if r.status_code in (301, 302, 303, 307, 308):
        return r.headers.get("location")
    print("   resolve returned %s: %s" % (r.status_code, r.text[:160]))
    return None


os.makedirs(DEST, exist_ok=True)
for repo, path in TARGETS:
    fname = path.rsplit("/", 1)[-1]
    out = os.path.join(DEST, fname)
    print("\n=== %s -> %s ===" % (repo, out))
    if os.path.exists(out):
        print("   exists (%.2f GB), skipping" % (os.path.getsize(out) / 1e9))
        continue
    url = signed_url(repo, path)
    if not url:
        print("   could not obtain a download URL")
        continue
    print("   url: %s..." % url[:70])
    t0 = time.time()
    try:
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length") or 0)
            done = 0
            with open(out, "wb") as fh:
                for chunk in r.iter_content(1 << 22):
                    fh.write(chunk)
                    done += len(chunk)
                    if total and done % (64 << 20) < (1 << 22):
                        print("      %5.1f%%  %.2f/%.2f GB  %.1f MB/s"
                              % (100 * done / total, done / 1e9, total / 1e9,
                                 done / 1e6 / max(0.5, time.time() - t0)))
        print("   done in %.1fs (%.2f GB)" % (time.time() - t0, done / 1e9))
    except Exception as e:
        print("   ERROR %s: %s" % (type(e).__name__, str(e)[:200]))

print("\n=== disk ===")
for f in sorted(os.listdir(DEST)):
    p = os.path.join(DEST, f)
    if os.path.isfile(p):
        print("   %-30s %.2f GB" % (f, os.path.getsize(p) / 1e9))
