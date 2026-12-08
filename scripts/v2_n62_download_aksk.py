"""log in to OpenXLab with the AK/SK pair and download THUCNews via the openxlab SDK.

The odl package cannot use AK/SK (its uaa.py only knows account+password), but the
openxlab SDK can -- and it is already installed with `dataset.get(dataset_repo,
target_path)`. That is the correct entry point for these credentials.

Steps:
    openxlab.login(ak, sk)      writes credentials for the SDK session
    openxlab.dataset.get(...)   downloads the dataset

THUCNews is ~2 GB, inside the 10 GB cap the user set.
"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import openxlab

AK = "dvzdy9bebapzpomenzjv"
SK = "2x4lzpwowqq5dbj1b2plmwmld1yag0kampbngexz"

print("=== login ===")
import inspect
print("login signature:", inspect.signature(openxlab.login))
ret = openxlab.login(ak=AK, sk=SK, re_login=True)
print("login returned:", ret)

print("\n=== dataset.get signature ===")
from openxlab.dataset import get as ds_get
print(inspect.signature(ds_get))

TARGET = r"D:\SeaCoT\data\corpus"
os.makedirs(TARGET, exist_ok=True)
print("\n=== downloading THUCNews -> %s ===" % TARGET)
ds_get("opendatalab/THUCNews", target_path=TARGET)
print("\nDONE")
