"""call the odl API with BOTH credentials in the places api.py actually reads them.

Reading client/api.py settled this -- the headers are:

    X-OPENDATALAB-API-TOKEN : self.token        (an API token, from the account page)
    Cookie                  : opendatalab_session=<self.odl_cookie>

So two separate values are required, and the earlier failures were each missing one:
    passing only the raw cookie as a header  -> no X-...-TOKEN   -> 401
    putting the auth code in user.token      -> wrong token      -> 401

This probes each combination against /api/datasets/4120/downloadAuth, which is a cheap
authenticated endpoint, and reports which combination authenticates. It does not download.
"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

UUID = "938875d14fd238698b8308464a5b7f58"
HOST = "https://opendatalab.org.cn"
DS_ID = 4120

COOKIE_JAR = (
    "acw_tc=1805ab4917965013762746155e1f00f0448ac6887472594c493b38b539ebed; "
    "uaa-token=eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI1MzQxMDA5OTYiLCJyb2wiOiJST0xFX1JFR0lTVEVSIiwiaXNzIjoiT3BlblhMYWIiLCJpYXQiOjE3OTY1MDE0MDMsInBob25lIjoiMTcyMDE3OTc4ODMiLCJlbWFpbCI6bnVsbCwiZXhwIjoxNzk3NzExMDAzfQ.exHARDuVr3huVWyPqwi6y1FZa02a4J0lf5C9RLmEuMbuTWxzI8KcT8ghzecJ2kNneIO0rSACwS-wd3tTk6q_aA; "
    "opendatalab_session=eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI1MzQxMDA5OTYiLCJyb2wiOiJST0xFX1JFR0lTVEVSIiwiaXNzIjoiT3BlblhMYWIiLCJpYXQiOjE3OTY1MDE0MDMsInBob25lIjoiMTcyMDE3OTc4ODMiLCJlbWFpbCI6bnVsbCwiZXhwIjoxNzk3NzExMDAzfQ.exHARDuVr3huVWyPqwi6y1FZa02a4J0lf5C9RLmEuMbuTWxzI8KcT8ghzecJ2kNneIO0rSACwS-wd3tTk6q_aA; "
    "ssouid=534100996"
)

# the session value alone, as api.py would send it after `Cookie: opendatalab_session=`
SESSION = COOKIE_JAR.split("opendatalab_session=")[1].split(";")[0]
AUTH_CODE = "uaa::code::bD3Y7vKWz"

URL = "%s/api/datasets/%d/downloadAuth" % (HOST, DS_ID)

COMBOS = [
    ("cookie-as-token, session-as-cookie", AUTH_CODE, SESSION),
    ("cookie-as-token, full-jar", COOKIE_JAR.split("opendatalab_session=")[1].split(";")[0],
     COOKIE_JAR),
    ("empty token, session cookie", "", SESSION),
    ("ssouid as token, session cookie", "534100996", SESSION),
    ("uaa-token as token, session cookie",
     COOKIE_JAR.split("uaa-token=")[1].split(";")[0], SESSION),
]

print("GET", URL)
for label, tok, cookie in COMBOS:
    h = {"X-OPENDATALAB-API-TOKEN": tok,
         "Cookie": "opendatalab_session=%s" % cookie if not cookie.startswith("acw_tc")
         else cookie,
         "User-Agent": UUID, "accept": "application/json"}
    try:
        r = requests.get(URL, headers=h, timeout=20)
        print("  %-38s %s  %s" % (label, r.status_code, r.text[:110].replace("\n", " ")))
    except Exception as e:
        print("  %-38s ERROR %s" % (label, type(e).__name__))

# also try the cookie as a cookie jar without the session= prefix trick
print("\ntrying a real cookie jar (requests parses the whole string):")
jar = {}
for part in COOKIE_JAR.split("; "):
    if "=" in part:
        k, v = part.split("=", 1)
        jar[k] = v
for label, tok in (("empty token", ""), ("auth code", AUTH_CODE)):
    r = requests.get(URL, headers={"X-OPENDATALAB-API-TOKEN": tok, "User-Agent": UUID,
                                   "accept": "application/json"},
                     cookies=jar, timeout=20)
    print("  %-38s %s  %s" % ("jar + " + label, r.status_code,
                              r.text[:110].replace("\n", " ")))
