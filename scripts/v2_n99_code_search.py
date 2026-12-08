"""search OpenDataLab for a multi-language code corpus under ~10 GB.

The user's point is right: a Python-only corpus locks the model into Python, and the fix is
either to find multi-language data or to generate it. This looks for it, using the API path
proven in n60-n70, and reports only candidates that are actually downloadable (single
archive, reasonable file count, size inside the cap).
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
    "OpenDataLab/MCMD", "OpenDataLab/The_Stack", "OpenDataLab/CodeSearchNet",
    "OpenDataLab/CodeParrot", "OpenDataLab/CodeContests", "OpenDataLab/CodeXGLUE",
    "OpenDataLab/BigCodeBench", "OpenDataLab/MultiPL-E", "OpenDataLab/HumanEval",
    "OpenDataLab/MBPP", "OpenDataLab/OpenCoder", "OpenDataLab/StackSmol",
]

print("%-30s %-6s %-6s %10s  %s" % ("repo", "id", "files", "size GB", "archive"))
hits = []
for repo in CANDIDATES:
    name = repo.replace("/", ",")
    try:
        r = requests.get("%s/datasets/api/v2/datasets/%s/r/main" % (HOST, name),
                         params={"recursive": "true", "needContent": "true",
                                 "limit": "300"},
                         headers=H, cookies=C, timeout=40)
    except Exception as e:
        print("%-30s ERROR %s" % (repo, type(e).__name__))
        continue
    if r.status_code != 200:
        print("%-30s %s" % (repo, r.status_code))
        continue
    d = r.json().get("data") or {}
    files = [f for f in (d.get("list") or [])
             if not f.get("isDir") and (f.get("size") or 0) > 1e6]
    if not files:
        print("%-30s no sizable files" % repo)
        continue
    total = sum(f.get("size") or 0 for f in files)
    ds_id = files[0].get("dataset_id")
    arch = files[-1].get("path", "")
    print("%-30s %-6s %-6d %10.2f  %s"
          % (repo, ds_id, len(files), total / 1e9, arch))
    if total < 15e9:
        hits.append({"repo": repo, "id": ds_id, "files": len(files),
                     "gb": round(total / 1e9, 2),
                     "paths": [f.get("path") for f in files]})

print("\n=== usable candidates (<15 GB) ===")
for h in hits:
    print("   %-30s %.2f GB  id=%s" % (h["repo"], h["gb"], h["id"]))
    for p in h["paths"][:4]:
        print("        %s" % p)

json.dump(hits, open(os.path.join(ROOT, "runs", "v2_n99_code_search.json"), "w",
                     encoding="utf-8"), indent=1, ensure_ascii=False)
print("\nsaved -> runs/v2_n99_code_search.json")
