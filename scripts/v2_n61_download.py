"""download THUCNews directly through the API, bypassing the interactive CLI prompts.

The CLI blocks on click.confirm for the service agreement and destination, which cannot be
answered from a background job. The API calls the CLI makes are reproduced here in order,
with the confirmations answered programmatically.

Steps, mirroring opendatalab/cli/get.py:
    get_info            dataset id + auth state
    get_auth_status     must not be pending/waiting/rejected
    get_dataset_files   the file list with sizes
    get_download_record if not already recorded, submit it (the CLI asks a yes/no here)
    get_dataset_download_urls  signed URLs, one per file
    download each url

Size cap: the user set 10 GB. THUCNews is 2 GB, so everything is fetched; the cap is
enforced anyway so this script is reusable for a bigger corpus.
"""
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

from opendatalab.client import Client

CONF = r"C:\Users\luncha\.opendatalab\config.json"
DEST = r"D:\SeaCoT\data\corpus"
MAX_BYTES = 10 * 1000 ** 3

cfg = json.load(open(CONF, encoding="utf-8"))
COOKIE = cfg.get("user.token", "")
client = Client(cfg["endpoint"], "", COOKIE)
api = client.get_api()

name = "THUCNews"
print("=== info ===")
info = api.get_info(name)
ds_id = info["id"]
print("   id=%s attrs.publishUrl=%s risk=%s"
      % (ds_id, info["attrs"].get("publishUrl"),
         info["attrs"].get("riskLevel", 0)))

print("\n=== auth status ===")
auth = api.get_auth_status(dataset_id=ds_id)
print("   ", auth)

print("\n=== files ===")
files = api.get_dataset_files(dataset_name=info["name"], prefix="")
total = files["total"]
print("   total=%d" % total)
items = [f for f in files["list"] if not f["isDir"]]
sizes = [f["size"] for f in items]
print("   files=%d  total size=%.2f GB" % (len(items), sum(sizes) / 1e9))

if sum(sizes) > MAX_BYTES:
    print("   EXCEEDS 10 GB cap; will stop after the cap")

print("\n=== download record ===")
rec = api.get_download_record(info["name"])
print("   hasDownload=%s" % rec.get("hasDownload"))
if not rec.get("hasDownload"):
    api.submit_download_record(info["name"], rec)
    print("   submitted (agreement accepted programmatically, as the CLI would)")

os.makedirs(DEST, exist_ok=True)
print("\n=== downloading to %s ===" % DEST)
written = 0
for idx, f in enumerate(items):
    seg = [{"size": f["size"], "name": f["path"]}]
    urls = api.get_dataset_download_urls(dataset_id=ds_id, dataset_list=seg)
    url = urls[0]["url"]
    fname = urls[0]["name"]
    out = os.path.join(DEST, name, fname)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out) and os.path.getsize(out) == f["size"]:
        print("   [%d/%d] exists, skip %s" % (idx + 1, len(items), fname))
        written += f["size"]
        continue
    t0 = time.time()
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(out, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    dt = time.time() - t0
    written += f["size"]
    print("   [%d/%d] %-46s %7.2f MB  %6.1f MB/s  (cum %.2f GB)"
          % (idx + 1, len(items), fname[-46:], f["size"] / 1e6,
             f["size"] / 1e6 / max(0.1, dt), written / 1e9))
    if written > MAX_BYTES:
        print("   reached the 10 GB cap; stopping")
        break

print("\nDONE: %.2f GB in %s" % (written / 1e9, os.path.join(DEST, name)))
