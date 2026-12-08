"""work out how the THUCNews file list is paginated, then fetch it.

The files endpoint returned total=0 for THUCNews even though the metadata says 836,120
files. That is contradictory, so one of three things is true:

    a) the endpoint needs pagination parameters it was not given
    b) it needs a different prefix (files live under a folder)
    c) it caps the listing and expects the caller to page

This probe tries a matrix of parameter names and reports which one returns non-zero,
printing the first few paths so the layout is visible. Nothing is downloaded yet.
"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

UUID = "938875d14fd238698b8308464a5b7f58"
HOST = "https://opendatalab.org.cn"

jwt = json.load(open(r"D:\SeaCoT\runs\openxlab_jwt.json", encoding="utf-8"))
tok = jwt["data"]["data"]["jwt"]
H = {"User-Agent": UUID, "accept": "application/json", "Authorization": tok}

NAME = "THUCNews"
URL = "%s/api/datasets/%s/files" % (HOST, NAME)

TRIES = [
    {"recursive": "true"},
    {"recursive": "true", "page": 1, "pageSize": 50},
    {"recursive": "true", "pageNum": 1, "pageSize": 50},
    {"recursive": "true", "offset": 0, "limit": 50},
    {"recursive": "true", "start": 0, "count": 50},
    {"recursive": "false"},
    {"prefix": "THUCNews_corpus", "recursive": "true"},
    {"prefix": "THUCNews", "recursive": "true"},
]

seen_any = False
for params in TRIES:
    try:
        r = requests.get(URL, headers=H, params=params, timeout=30)
        d = r.json().get("data", {}) if r.status_code == 200 else {}
        total = d.get("total")
        lst = d.get("list") or []
        print("%-56s %s total=%-8s list=%d"
              % (json.dumps(params, ensure_ascii=False), r.status_code, total, len(lst)))
        if lst and not seen_any:
            seen_any = True
            for f in lst[:6]:
                print("      %-64s %10.2f MB dir=%s"
                      % (f.get("path"), (f.get("size") or 0) / 1e6, f.get("isDir")))
    except Exception as e:
        print("%-56s ERROR %s" % (json.dumps(params), type(e).__name__))

if not seen_any:
    print("\nno parameter combination returned a listing")
    print("trying the dataset id instead of the name")
    url2 = "%s/api/datasets/4120/files" % HOST
    r = requests.get(url2, headers=H, params={"recursive": "true"}, timeout=30)
    print("   id-based:", r.status_code, r.text[:200].replace("\n", " "))

    print("\ntrying the newer /api/v1 shape")
    for path in ("/api/v1/datasets/%s/files" % NAME, "/api/datasets/%s/tree" % NAME):
        try:
            r = requests.get(HOST + path, headers=H, params={"recursive": "true"},
                             timeout=30)
            print("   %-46s %s %s" % (path, r.status_code,
                                      r.text[:120].replace("\n", " ")))
        except Exception as e:
            print("   %-46s ERROR %s" % (path, type(e).__name__))
