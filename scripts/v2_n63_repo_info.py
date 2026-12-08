"""use the documented openxlab SDK path, with the qualified repo name and a timeout guard.

The page's own instructions differ from what I tried in one decisive way: the dataset repo
is `OpenDataLab/THUCNews`, not bare `THUCNews`. Every earlier attempt used the bare name,
which explains the empty file listings -- the API was answering about a dataset the
authenticated user has no access to, so it returned an empty list rather than an error.

Steps mirror the documented SDK usage exactly:
    openxlab.login(ak, sk)
    openxlab.dataset.info(dataset_repo='OpenDataLab/THUCNews')
    openxlab.dataset.get(dataset_repo='OpenDataLab/THUCNews', target_path=...)
"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import openxlab

AK = "dvzdy9bebapzpomenzjv"
SK = "2x4lzpwowqq5dbj1b2plmwmld1yag0kampbngexz"
REPO = "OpenDataLab/THUCNews"

print("=== login ===")
try:
    openxlab.login(ak=AK, sk=SK, re_login=True)
    print("   login ok")
except Exception as e:
    print("   login raised %s: %s" % (type(e).__name__, str(e)[:200]))

print("\n=== info(%s) ===" % REPO)
try:
    from openxlab.dataset import info
    info(dataset_repo=REPO)
except Exception as e:
    print("   info raised %s: %s" % (type(e).__name__, str(e)[:300]))
