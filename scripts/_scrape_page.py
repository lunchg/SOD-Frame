"""find the real download links by reading the dataset page itself.

The files API returns total=0 for every dataset (measured on five, including a 3-file one),
so the listing has to come from elsewhere. The page is a SPA that fetches its data from
some endpoint, so the two things to try are:

    a) the page HTML, for a build-time data blob or a redirect to a CDN
    b) the network calls the SPA makes, guessed from the app's chunk names

This probe fetches the page with the authenticated cookie jar and reports every URL it can
see that looks like a file or a storage endpoint. It downloads nothing.
"""
import json
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

JWT = json.load(open(r"D:\SeaCoT\runs\openxlab_jwt.json", encoding="utf-8"))
TOKEN = JWT["data"]["data"]["jwt"]

COOKIES = {
    "uaa-token": TOKEN.replace("Bearer ", ""),
    "opendatalab_session": TOKEN.replace("Bearer ", ""),
    "ssouid": "534100996",
}
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

for name in ("THUCNews", "CS"):
    url = "https://opendatalab.org.cn/datasets/%s" % name
    print("\n=== %s ===" % url)
    try:
        r = requests.get(url, cookies=COOKIES, headers={"User-Agent": UA}, timeout=30)
        print("   status:", r.status_code, " len:", len(r.text))
        html = r.text

        # any storage-ish URL in the page
        pats = [r'https?://[^"\'<>\s]+\.(?:zip|tar|gz|tgz|json|jsonl|csv|txt)',
                r'https?://[^"\'<>\s]*oss[^"\'<>\s]*',
                r'https?://[^"\'<>\s]*cdn[^"\'<>\s]*',
                r'"(https?://[^"]*download[^"]*)"']
        found = set()
        for p in pats:
            for m in re.findall(p, html):
                found.add(m if isinstance(m, str) else m[0])
        print("   candidate urls:", len(found))
        for u in sorted(found)[:10]:
            print("     ", u[:150])

        # look for an embedded json blob describing files
        for key in ("fileList", "files", "downloadUrl", "ossPath", "bucket", "fileCount"):
            idx = html.find(key)
            if idx > 0:
                print("   html contains %-12s at %d: %s"
                      % (key, idx, html[idx:idx + 120].replace("\n", " ")))
    except Exception as e:
        print("   ERROR", type(e).__name__, str(e)[:150])

# the SPA's own api prefix might be under /api/v1/datasets/<name>
print("\n=== candidate JSON endpoints ===")
H = {"User-Agent": UA, "accept": "application/json", "Authorization": TOKEN}
CANDS = [
    "/api/datasets/THUCNews",
    "/api/datasets/THUCNews/file",
    "/api/datasets/THUCNews/detail",
    "/api/datasets/THUCNews/download",
    "/api/dataset/THUCNews/files",
    "/api/v1/dataset/THUCNews/files",
    "/datasets/api/v1/datasets/THUCNews",
]
for p in CANDS:
    try:
        r = requests.get("https://opendatalab.org.cn" + p, headers=H, cookies=COOKIES,
                         timeout=20)
        print("   %-42s %s  %s" % (p, r.status_code, r.text[:100].replace("\n", " ")))
    except Exception as e:
        print("   %-42s ERROR %s" % (p, type(e).__name__))
