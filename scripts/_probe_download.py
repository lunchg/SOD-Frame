"""the /download endpoint exists (401, not 404) -- find which credential it accepts.

Every other guess returned 404, so this one is real. It rejects our JWT, which means the
credential has to go somewhere else. Probing the plausible placements, and also checking
whether an actual STS/OSS grant is issued by a sibling endpoint, since that is how a
dataset of 836,120 files would be delivered (not one HTTP request each).
"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

JWT = json.load(open(r"D:\SeaCoT\runs\openxlab_jwt.json", encoding="utf-8"))
TOK = JWT["data"]["data"]["jwt"]
BARE = TOK.replace("Bearer ", "")
UUID = "938875d14fd238698b8308464a5b7f58"
BASE = "https://opendatalab.org.cn"
URL = BASE + "/api/datasets/THUCNews/download"

VARIANTS = [
    ("Authorization: Bearer", {"Authorization": TOK}),
    ("Authorization: bare", {"Authorization": BARE}),
    ("X-OPENDATALAB-API-TOKEN", {"X-OPENDATALAB-API-TOKEN": TOK}),
    ("X-OPENDATALAB-API-TOKEN bare", {"X-OPENDATALAB-API-TOKEN": BARE}),
    ("Cookie: session", {}, {"opendatalab_session": BARE}),
    ("Cookie: uaa-token", {}, {"uaa-token": BARE}),
    ("both headers", {"Authorization": TOK, "X-OPENDATALAB-API-TOKEN": TOK}),
    ("token in query", {"_tok": TOK}),
]

print("=== GET", URL, "===")
for v in VARIANTS:
    label = v[0]
    headers = {"User-Agent": UUID, "accept": "application/json", **v[1]}
    cookies = v[2] if len(v) > 2 else None
    try:
        r = requests.get(URL, headers=headers, cookies=cookies, timeout=20)
        print("  %-30s %s  %s" % (label, r.status_code, r.text[:110].replace("\n", " ")))
    except Exception as e:
        print("  %-30s ERROR %s" % (label, type(e).__name__))

print("\n=== POST variants ===")
for label, h, c in (("Bearer POST", {"Authorization": TOK}, None),
                    ("cookie POST", {}, {"opendatalab_session": BARE})):
    try:
        r = requests.post(URL, headers={"User-Agent": UUID, "accept": "application/json", **h},
                          cookies=c, json={}, timeout=20)
        print("  %-30s %s  %s" % (label, r.status_code, r.text[:110].replace("\n", " ")))
    except Exception as e:
        print("  %-30s ERROR %s" % (label, type(e).__name__))

print("\n=== sibling endpoints that could grant OSS/STS access ===")
for p in ("/api/datasets/THUCNews/sts", "/api/datasets/THUCNews/oss",
          "/api/datasets/4120/sts", "/api/datasets/4120/download",
          "/api/datasets/THUCNews/downloadUrl", "/api/datasets/THUCNews/downloadRecord"):
    for label, h in (("Bearer", {"Authorization": TOK}),
                     ("api-token", {"X-OPENDATALAB-API-TOKEN": TOK})):
        try:
            r = requests.get(BASE + p, headers={"User-Agent": UUID,
                                                "accept": "application/json", **h},
                             timeout=15)
            if r.status_code != 404:
                print("  %-40s %-10s %s  %s"
                      % (p, label, r.status_code, r.text[:110].replace("\n", " ")))
        except Exception:
            pass
