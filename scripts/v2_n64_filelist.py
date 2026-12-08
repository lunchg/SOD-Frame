"""call the real dataset files endpoint, discovered in openxlab's own source:

    GET {host}/datasets/api/v2/datasets/{name}/r/main
        ?recursive=true&needContent=true&limit=500[&after=<cursor>]

Every earlier guess used /api/datasets/<name>/files, which returns an empty list; this is
the endpoint the SDK itself uses, with a cursor for pagination. Then the download URL comes
from a sibling call, so that is read from the source before use.
"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

JWT = json.load(open(r"D:\SeaCoT\runs\openxlab_jwt.json", encoding="utf-8"))
TOK = JWT["data"]["data"]["jwt"]
BARE = TOK.replace("Bearer ", "")
HOST = "https://opendatalab.org.cn"

# the SDK sends cookies plus an auth header; replicate both
COOKIES = {"opendatalab_session": BARE, "ssouid": "534100996"}
H = {"accept": "application/json", "Authorization": TOK}

for name in ("THUCNews", "CS"):
    print("\n=== %s ===" % name)
    url = "%s/datasets/api/v2/datasets/%s/r/main" % (HOST, name)
    params = {"recursive": "true", "needContent": "true", "limit": 500}
    try:
        r = requests.get(url, params=params, headers=H, cookies=COOKIES, timeout=30)
        print("   status:", r.status_code)
        if r.status_code != 200:
            print("   body:", r.text[:250].replace("\n", " "))
            continue
        d = r.json().get("data", {})
        print("   hasMediaFile:", d.get("hasMediaFile"))
        print("   toast       :", str(d.get("toast"))[:120])
        lst = d.get("list") or []
        print("   files       : %d   after=%s" % (len(lst), d.get("after")))
        for f in lst[:8]:
            print("      %-58s %10.2f MB dir=%s"
                  % (f.get("path"), (f.get("size") or 0) / 1e6, f.get("isDir")))
        if lst:
            with open(r"D:\SeaCoT\runs\filelist_%s.json" % name, "w",
                      encoding="utf-8") as fh:
                json.dump(d, fh, indent=1, ensure_ascii=False)
            print("   saved -> runs/filelist_%s.json" % name)
    except Exception as e:
        print("   ERROR", type(e).__name__, str(e)[:200])
