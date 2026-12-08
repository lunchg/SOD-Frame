"""call the real endpoint using the name transform the SDK itself performs.

From openxlab/dataset/operation.py:

    parsed_ds_name = dataset_repo.replace("/", ",")

so `OpenDataLab/THUCNews` must be sent as `OpenDataLab,THUCNews`. That single transform
explains every 404 so far: the API was being asked about a dataset name that does not
exist under any of the forms tried.

Full endpoint, from client/api.py:
    GET {endpoint}{computed_url}datasets/{parsed_name}/r/main
        ?recursive=true&needContent=true&limit=500[&after=<cursor>]
    endpoint     = https://openxlab.org.cn
    computed_url = /datasets/api/v2/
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


def fetch_all(repo):
    name = repo.replace("/", ",")
    url = "%s%s/datasets/%s/r/main" % (HOST, PRE, name)
    out, after, pages = [], None, 0
    while pages < 40:
        params = {"recursive": "true", "needContent": "true", "limit": 500}
        if after:
            params["after"] = after
        r = requests.get(url, params=params, headers=H, cookies=C, timeout=60)
        if r.status_code != 200:
            print("   %s  %s" % (r.status_code, r.text[:160].replace("\n", " ")))
            return out, r.status_code
        d = r.json().get("data", {})
        batch = d.get("list") or []
        out.extend(batch)
        pages += 1
        after = d.get("after")
        if not after or not batch:
            break
    return out, 200


for repo in ("OpenDataLab/THUCNews", "OpenDataLab/CS"):
    print("\n=== %s ===" % repo)
    files, code = fetch_all(repo)
    print("   status %s   files %d" % (code, len(files)))
    for f in files[:10]:
        print("      %-58s %10.2f MB dir=%s"
              % (f.get("path"), (f.get("size") or 0) / 1e6, f.get("isDir")))
    if files:
        p = r"D:\SeaCoT\runs\filelist_%s.json" % repo.split("/")[-1]
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(files, fh, indent=1, ensure_ascii=False)
        total = sum((f.get("size") or 0) for f in files if not f.get("isDir"))
        print("   saved -> %s   (%d entries, %.2f GB of files)"
              % (p, len(files), total / 1e9))
