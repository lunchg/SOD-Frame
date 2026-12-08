"""try the odl Client / dataset API with the supplied cookies, using the real endpoints
found in the package source (https://opendatalab.org.cn, sso.openxlab.org.cn/gw/uaa-be)."""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

from opendatalab import Client
from opendatalab.client import client as cli_mod

print("=== Client attributes ===")
print([a for a in dir(Client) if not a.startswith("_")])
print("\n=== client module attrs ===")
print([a for a in dir(cli_mod) if not a.startswith("_")])

COOKIES = {
    "uaa-token": ("eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI1MzQxMDA5OTYiLCJyb2wiOiJST0xFX1JFR0lTVEVSIiwiaXNzIjoiT3BlblhMYWIiLCJpYXQiOjE3OTY1MDE0MDMsInBob25lIjoiMTcyMDE3OTc4ODMiLCJlbWFpbCI6bnVsbCwiZXhwIjoxNzk3NzExMDAzfQ.exHARDuVr3huVWyPqwi6y1FZa02a4J0lf5C9RLmEuMbuTWxzI8KcT8ghzecJ2kNneIO0rSACwS-wd3tTk6q_aA"),
    "opendatalab_session": ("eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI1MzQxMDA5OTYiLCJyb2wiOiJST0xFX1JFR0lTVEVSIiwiaXNzIjoiT3BlblhMYWIiLCJpYXQiOjE3OTY1MDE0MDMsInBob25lIjoiMTcyMDE3OTc4ODMiLCJlbWFpbCI6bnVsbCwiZXhwIjoxNzk3NzExMDAzfQ.exHARDuVr3huVWyPqwi6y1FZa02a4J0lf5C9RLmEuMbuTWxzI8KcT8ghzecJ2kNneIO0rSACwS-wd3tTk6q_aA"),
    "ssouid": "534100996",
}

print("\n=== probe real endpoints with cookies ===")
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
     "Accept": "application/json, text/plain, */*"}

URLS = [
    ("uaa_user", "https://sso.openxlab.org.cn/gw/uaa-be/v1/user/current"),
    ("uaa_user2", "https://sso.openxlab.org.cn/gw/uaa-be/user/current"),
    ("odl_meta", "https://opendatalab.org.cn/api/v1/datasets/THUCNews"),
    ("odl_meta2", "https://opendatalab.org.cn/api/v2/datasets/THUCNews"),
    ("odl_root", "https://opendatalab.org.cn/"),
]
for name, u in URLS:
    try:
        r = requests.get(u, cookies=COOKIES, headers=H, timeout=20)
        body = r.text[:160].replace("\n", " ")
        print("%-12s %s  %s" % (name, r.status_code, body))
    except Exception as e:
        print("%-12s ERROR %s: %s" % (name, type(e).__name__, e))
