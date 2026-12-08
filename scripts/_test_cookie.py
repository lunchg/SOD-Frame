"""test whether the supplied cookies authenticate against OpenDataLab."""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

COOKIES = {
    "acw_tc": "1805ab4917965013762746155e1f00f0448ac6887472594c493b38b539ebed",
    "_ga": "GA1.1.1110906252.1796501414",
    "uaa-token": ("eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI1MzQxMDA5OTYiLCJyb2wiOiJST0xFX1JFR0lTVEVSIiwiaXNzIjoiT3BlblhMYWIiLCJpYXQiOjE3OTY1MDE0MDMsInBob25lIjoiMTcyMDE3OTc4ODMiLCJlbWFpbCI6bnVsbCwiZXhwIjoxNzk3NzExMDAzfQ.exHARDuVr3huVWyPqwi6y1FZa02a4J0lf5C9RLmEuMbuTWxzI8KcT8ghzecJ2kNneIO0rSACwS-wd3tTk6q_aA"),
    "opendatalab_session": ("eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI1MzQxMDA5OTYiLCJyb2wiOiJST0xFX1JFR0lTVEVSIiwiaXNzIjoiT3BlblhMYWIiLCJpYXQiOjE3OTY1MDE0MDMsInBob25lIjoiMTcyMDE3OTc4ODMiLCJlbWFpbCI6bnVsbCwiZXhwIjoxNzk3NzExMDAzfQ.exHARDuVr3huVWyPqwi6y1FZa02a4J0lf5C9RLmEuMbuTWxzI8KcT8ghzecJ2kNneIO0rSACwS-wd3tTk6q_aA"),
    "ssouid": "534100996",
}

H = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

tries = [
    ("whoami", "https://openxlab.org.cn/usercenter/api/v1/users/current"),
    ("user_info", "https://openxlab.org.cn/usercenter/api/v1/user/info"),
    ("dataset_list", "https://openxlab.org.cn/datasets/api/v1/datasets?pageSize=5"),
    ("odl_api", "https://opendatalab.org.cn/api/v1/datasets"),
]

for name, url in tries:
    try:
        r = requests.get(url, cookies=COOKIES, headers=H, timeout=20)
        txt = r.text[:200].replace("\n", " ")
        print("%-14s %s  %s" % (name, r.status_code, txt))
    except Exception as e:
        print("%-14s ERROR %s" % (name, type(e).__name__))
