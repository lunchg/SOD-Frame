"""retry on the host the SDK actually uses.

constants.py says:
    endpoint     = https://openxlab.org.cn          <- this host, not opendatalab.org.cn
    computed_url = /datasets/api/v2/

Every earlier request went to opendatalab.org.cn, which serves a different (legacy) API.
Combined with the endpoint shape from api.py:

    GET {endpoint}{computed_url}datasets/{owner}/{name}/r/main
        ?recursive=true&needContent=true&limit=500[&after=cursor]

the owner/name form is part of the PATH (two segments), which is why passing "Owner/Name"
as one quoted segment failed with 400/401.
"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

JWT = json.load(open(r"D:\SeaCoT\runs\openxlab_jwt.json", encoding="utf-8"))
TOK = JWT["data"]["data"]["jwt"]
BARE = TOK.replace("Bearer ", "")
HOST = "https://openxlab.org.cn"
PRE = "/datasets/api/v2"

H = {"accept": "application/json", "Authorization": TOK}
C = {"opendatalab_session": BARE, "ssouid": "534100996"}
P = {"recursive": "true", "needContent": "true", "limit": "100"}

CANDIDATES = [
    ("OpenDataLab", "THUCNews"),
    ("opendatalab", "THUCNews"),
    ("OpenDataLab", "CS"),
    ("opendatalab", "CS"),
    ("OpenDataLab", "MedDialog"),
]

for owner, name in CANDIDATES:
    url = "%s%s/datasets/%s/%s/r/main" % (HOST, PRE, owner, name)
    try:
        r = requests.get(url, params=P, headers=H, cookies=C, timeout=30)
        if r.status_code == 200:
            d = r.json().get("data", {})
            lst = d.get("list") or []
            print("%-12s %-12s 200  media=%s files=%d after=%s"
                  % (owner, name, d.get("hasMediaFile"), len(lst), d.get("after")))
            for f in lst[:8]:
                print("      %-58s %10.2f MB dir=%s"
                      % (f.get("path"), (f.get("size") or 0) / 1e6, f.get("isDir")))
            if lst:
                out = r"D:\SeaCoT\runs\filelist_%s.json" % name
                with open(out, "w", encoding="utf-8") as fh:
                    json.dump(d, fh, indent=1, ensure_ascii=False)
                print("      saved ->", out)
        else:
            print("%-12s %-12s %s  %s"
                  % (owner, name, r.status_code, r.text[:100].replace("\n", " ")))
    except Exception as e:
        print("%-12s %-12s ERROR %s" % (owner, name, type(e).__name__))
