"""check candidate code corpora: verified listing + size + file count, using the API path
that was proven in n60-n70 (ssouid -> auth code -> /datasets/api/v2 -> /datasets/resolve).

Candidates found via odl search:
    GitHub-Python                 3.4 GB   33 files
    APPS                        919.8 MB   35142 files
    ETH_Py150_Open               13.2 MB   3 files
    Lyra                          2.9 M    20 files (Chinese+Python)
    CS (already downloaded)      1.15 GB   3 files  -- ChineseSimile, not code

Only the listing is fetched here; nothing is downloaded.
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

ROOT = r"D:\SeaCoT"
JWT = json.load(open(os.path.join(ROOT, "runs", "openxlab_jwt.json"), encoding="utf-8"))
TOK = JWT["data"]["data"]["jwt"]
BARE = TOK.replace("Bearer ", "")
HOST = "https://openxlab.org.cn"
H = {"accept": "application/json", "Authorization": TOK}
C = {"opendatalab_session": BARE, "ssouid": "534100996"}

CANDIDATES = [
    "OpenDataLab/GitHub-Python",
    "OpenDataLab/APPS",
    "OpenDataLab/ETH_Py150_Open",
    "OpenDataLab/Lyra",
    "OpenDataLab/CoSQA",
]


def listing(repo):
    name = repo.replace("/", ",")
    r = requests.get("%s/datasets/api/v2/datasets/%s/r/main" % (HOST, name),
                     params={"recursive": "true", "needContent": "true", "limit": "200"},
                     headers=H, cookies=C, timeout=40)
    if r.status_code != 200:
        return r.status_code, None
    return 200, (r.json().get("data") or {})


print("=== candidate code corpora ===")
found = []
for repo in CANDIDATES:
    code, d = listing(repo)
    if code != 200 or not d:
        print("%-32s %s" % (repo, code))
        continue
    lst = d.get("list") or []
    files = [f for f in lst if not f.get("isDir") and (f.get("size") or 0) > 0]
    total = sum(f.get("size") or 0 for f in files)
    ds_id = files[0].get("dataset_id") if files else None
    print("%-32s id=%-6s files=%-4d total %9.2f GB"
          % (repo, ds_id, len(files), total / 1e9))
    for f in files[:6]:
        print("      %-58s %9.2f MB" % (f.get("path"), (f.get("size") or 0) / 1e6))
    found.append({"repo": repo, "id": ds_id, "files": len(files),
                  "total_gb": round(total / 1e9, 3),
                  "paths": [f.get("path") for f in files[:6]]})

json.dump(found, open(os.path.join(ROOT, "runs", "v2_n95_code_candidates.json"), "w",
                      encoding="utf-8"), indent=1, ensure_ascii=False)
print("\nsaved -> runs/v2_n95_code_candidates.json")
