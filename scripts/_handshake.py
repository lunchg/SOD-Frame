"""reproduce the OpenXLab AK/SK handshake with explicit timeouts, to find the hang.

The SDK's two steps are:
    POST {endpoint}/auth    {"ak": ...}            -> {"nonce":..., "algorithm":...}
    POST {endpoint}/getJwt  {"ak":..., "d": ...}   -> {jwt...}

d = base64(hmac(secret_key, nonce, algorithm))

The SDK sets no timeout, so a silent network block looks like an infinite hang. Doing the
two calls here with a timeout tells us which one fails, and the error message says why.
"""
import base64
import hashlib
import hmac
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

AK = "dvzdy9bebapzpomenzjv"
SK = "2x4lzpwowqq5dbj1b2plmwmld1yag0kampbngexz"

ENDPOINTS = [
    "https://openxlab.org.cn",
    "https://api.openxlab.org.cn",
    "https://openxlab.org.cn/api",
]

for base in ENDPOINTS:
    url = base.rstrip("/") + "/auth"
    print("\n=== POST %s ===" % url)
    try:
        r = requests.post(url, json={"ak": AK}, timeout=15)
        print("   status:", r.status_code)
        print("   body  :", r.text[:250].replace("\n", " "))
        if r.status_code == 200:
            data = r.json()
            print("   keys  :", list(data.keys())[:8])
    except requests.exceptions.Timeout:
        print("   TIMEOUT after 15s")
    except Exception as e:
        print("   ERROR %s: %s" % (type(e).__name__, str(e)[:160]))
