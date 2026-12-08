"""exchange the ssouid cookie for an odl auth code, then retry the download.

Reading opendatalab/client/uaa.py showed the missing step:

    get_auth_code(sso_uid)  POST {uaa}/api/v1/internal/auth
                            body {"clientId": ...}
                            header Cookie: ssouid=<uid>
                            -> data.code

That code is what the odl API expects. The supplied cookie contains ssouid=534100996, so
this step can be done without a password. Everything before it (RSA login) is skipped
because we already have a session.

If this works, the download proceeds with the auth code as the token.
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

from opendatalab.__version__ import odl_clientId, uaa_url_prefix

CONF = r"C:\Users\luncha\.opendatalab\config.json"
SSOUID = "534100996"
COOKIE = (
    "acw_tc=1805ab4917965013762746155e1f00f0448ac6887472594c493b38b539ebed; "
    "uaa-token=eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI1MzQxMDA5OTYiLCJyb2wiOiJST0xFX1JFR0lTVEVSIiwiaXNzIjoiT3BlblhMYWIiLCJpYXQiOjE3OTY1MDE0MDMsInBob25lIjoiMTcyMDE3OTc4ODMiLCJlbWFpbCI6bnVsbCwiZXhwIjoxNzk3NzExMDAzfQ.exHARDuVr3huVWyPqwi6y1FZa02a4J0lf5C9RLmEuMbuTWxzI8KcT8ghzecJ2kNneIO0rSACwS-wd3tTk6q_aA; "
    "opendatalab_session=eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI1MzQxMDA5OTYiLCJyb2wiOiJST0xFX1JFR0lTVEVSIiwiaXNzIjoiT3BlblhMYWIiLCJpYXQiOjE3OTY1MDE0MDMsInBob25lIjoiMTcyMDE3OTc4ODMiLCJlbWFpbCI6bnVsbCwiZXhwIjoxNzk3NzExMDAzfQ.exHARDuVr3huVWyPqwi6y1FZa02a4J0lf5C9RLmEuMbuTWxzI8KcT8ghzecJ2kNneIO0rSACwS-wd3tTk6q_aA; "
    "ssouid=%s" % SSOUID
)

print("uaa_url_prefix =", uaa_url_prefix)
print("odl_clientId   =", odl_clientId)

auth_url = uaa_url_prefix + "/api/v1/internal/auth"
print("\nPOST", auth_url)

# the library sends only the ssouid cookie, but sending the whole jar is harmless
r = requests.post(auth_url,
                  data=json.dumps({"clientId": odl_clientId}),
                  headers={"Content-Type": "application/json",
                           "Cookie": "ssouid=%s" % SSOUID},
                  timeout=30)
print("   status:", r.status_code)
print("   body  :", r.text[:300])

code = None
if r.status_code == 200:
    try:
        code = r.json()["data"]["code"]
        print("   CODE  :", code[:40] + "..." if len(code) > 40 else code)
    except Exception as e:
        print("   parse failed:", e)

if not code:
    print("\nssouid alone did not yield a code; trying the full cookie jar")
    r2 = requests.post(auth_url,
                       data=json.dumps({"clientId": odl_clientId}),
                       headers={"Content-Type": "application/json", "Cookie": COOKIE},
                       timeout=30)
    print("   status:", r2.status_code, "body:", r2.text[:300])
    if r2.status_code == 200:
        try:
            code = r2.json()["data"]["code"]
            print("   CODE  :", code[:40] + "...")
        except Exception:
            pass

if code:
    cfg = json.load(open(CONF, encoding="utf-8"))
    cfg["user.token"] = code          # the odl API wants the auth CODE, not the raw cookie
    json.dump(cfg, open(CONF, "w", encoding="utf-8"), indent=4, sort_keys=True,
              separators=(",", ":"))
    print("\nwrote auth code into", CONF, "as user.token")
    print("NOTE: the API token is the auth CODE, not the cookie string.")
else:
    print("\nFAILED to obtain an auth code from the supplied cookie")
