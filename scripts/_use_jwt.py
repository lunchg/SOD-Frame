"""use the JWT from the AK/SK handshake against the odl download API."""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

UUID = "938875d14fd238698b8308464a5b7f58"
HOST = "https://opendatalab.org.cn"
DS_ID = 4120
DS_NAME = "THUCNews"

jwt = json.load(open(r"D:\SeaCoT\runs\openxlab_jwt.json", encoding="utf-8"))
inner = jwt.get("data", {}).get("data", {})
token = inner.get("jwt") or inner.get("JWT")
print("token prefix:", token[:24], "... len", len(token))

BASE_H = {"User-Agent": UUID, "accept": "application/json",
          "Content-Type": "application/json"}

CANDS = [
    # (label, headers, url)
    ("Bearer in Authorization", {**BASE_H, "Authorization": token},
     "%s/api/datasets/%d/downloadAuth" % (HOST, DS_ID)),
    ("token as X-API-TOKEN", {**BASE_H, "X-OPENDATALAB-API-TOKEN": token},
     "%s/api/datasets/%d/downloadAuth" % (HOST, DS_ID)),
    ("Bearer stripped", {**BASE_H, "Authorization": token.replace("Bearer ", "")},
     "%s/api/datasets/%d/downloadAuth" % (HOST, DS_ID)),
    ("wide jwt header", {**BASE_H, "x-sso-token": token},
     "%s/api/datasets/%d/downloadAuth" % (HOST, DS_ID)),
]
for label, h, u in CANDS:
    try:
        r = requests.get(u, headers=h, timeout=20)
        print("  %-24s %s  %s" % (label, r.status_code, r.text[:110].replace("\n", " ")))
    except Exception as e:
        print("  %-24s ERROR %s" % (label, type(e).__name__))

# and the file list endpoint, which is what the downloader actually needs
print("\n=== files endpoint ===")
for label, h in (("Bearer", {**BASE_H, "Authorization": token}),
                 ("x-api", {**BASE_H, "X-OPENDATALAB-API-TOKEN": token})):
    u = "%s/api/datasets/%s/files?recursive=true&prefix=" % (HOST, DS_NAME)
    try:
        r = requests.get(u, headers=h, timeout=25)
        print("  %-8s %s  %s" % (label, r.status_code, r.text[:130].replace("\n", " ")))
        if r.status_code == 200:
            d = r.json()
            data = d.get("data", d)
            print("     total:", data.get("total"))
            lst = data.get("list", [])
            for f in lst[:3]:
                print("     ", f.get("path"), f.get("size"), f.get("isDir"))
            break
    except Exception as e:
        print("  %-8s ERROR %s" % (label, type(e).__name__))
