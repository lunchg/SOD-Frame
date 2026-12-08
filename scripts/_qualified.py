"""query the API with the QUALIFIED repo name OpenDataLab/THUCNews.

Every earlier attempt used the bare name THUCNews and got total=0. The page's own download
instructions use `--dataset-repo OpenDataLab/THUCNews`, i.e. owner/name. If the files
endpoint keys on that qualified name, the empty listing was simply a wrong key.

The SDK's login hangs (no timeout on its HTTP calls), so this uses the JWT already obtained
from the AK/SK handshake, with timeouts on every request.
"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

JWT = json.load(open(r"D:\SeaCoT\runs\openxlab_jwt.json", encoding="utf-8"))
TOK = JWT["data"]["data"]["jwt"]
UUID = "938875d14fd238698b8308464a5b7f58"
BASE = "https://opendatalab.org.cn"

H = {"User-Agent": UUID, "accept": "application/json", "Authorization": TOK}

NAMES = ["OpenDataLab/THUCNews", "opendatalab/THUCNews", "OpenDataLab/CS",
         "OpenDataLab/MedDialog"]

print("=== info by qualified name ===")
for n in NAMES:
    for path in ("/api/datasets/%s", "/api/v1/datasets/%s"):
        u = BASE + path % n
        try:
            r = requests.get(u, headers=H, timeout=20)
            ok = r.status_code == 200
            size = ""
            if ok:
                d = r.json().get("data") or {}
                a = d.get("attrs") or {}
                size = " %s %.2f GB %s files" % (
                    d.get("name"), (a.get("fileBytes") or 0) / 1e9, a.get("fileCount"))
            print("  %-28s %-34s %s%s" % (n, path, r.status_code, size))
        except Exception as e:
            print("  %-28s %-34s ERROR %s" % (n, path, type(e).__name__))

print("\n=== files by qualified name ===")
for n in NAMES:
    for pre in ({}, {"prefix": ""}):
        u = BASE + "/api/datasets/%s/files" % n
        params = {"recursive": "true", **pre}
        try:
            r = requests.get(u, headers=H, params=params, timeout=25)
            d = r.json().get("data", {}) if r.status_code == 200 else {}
            lst = d.get("list") or []
            print("  %-28s %s total=%-8s list=%d" % (n, r.status_code, d.get("total"),
                                                     len(lst)))
            for f in lst[:5]:
                print("     %-58s %10.2f MB  dir=%s"
                      % (f.get("path"), (f.get("size") or 0) / 1e6, f.get("isDir")))
            if lst:
                break
        except Exception as e:
            print("  %-28s ERROR %s" % (n, type(e).__name__))
