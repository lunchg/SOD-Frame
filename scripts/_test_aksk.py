"""test whether the AK/SK pair authenticates, and against which endpoint.

OpenXLab uses Access Key / Secret Key for its SDK. The odl package's uaa.py only knows
account+password, so the AK/SK route must be probed separately. Candidate mechanisms:

    1  openxlab SDK login   (if installed)
    2  uaa /api/v1/login/byClientSdk with AK/SK
    3  the odl API accepting the AK as X-OPENDATALAB-API-TOKEN
    4  STS credentials for the OSS bucket, which is how dataset files are actually served

Reported without echoing the secret in full.
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

AK = "dvzdy9bebapzpomenzjv"
SK = "2x4lzpwowqq5dbj1b2plmwmld1yag0kampbngexz"


def masked(s):
    return s[:4] + "..." + s[-4:] if len(s) > 8 else "***"


print("AK =", masked(AK), " SK =", masked(SK))

print("\n=== is the openxlab package available? ===")
try:
    import openxlab
    print("   openxlab", getattr(openxlab, "__version__", "?"))
    from openxlab.authentication import login
    print("   has openxlab.authentication.login")
except ImportError as e:
    print("   not installed:", e)

print("\n=== try AK as the odl API token ===")
UUID = "938875d14fd238698b8308464a5b7f58"
for label, tok in (("AK alone", AK), ("AK:SK", "%s:%s" % (AK, SK))):
    r = requests.get("https://opendatalab.org.cn/api/datasets/4120/downloadAuth",
                     headers={"X-OPENDATALAB-API-TOKEN": tok, "User-Agent": UUID,
                              "accept": "application/json"}, timeout=20)
    print("   %-10s %s  %s" % (label, r.status_code, r.text[:120].replace("\n", " ")))

print("\n=== try the uaa client-SDK login with AK/SK ===")
from opendatalab.__version__ import uaa_url_prefix, odl_clientId
import json
for body in ({"accessKey": AK, "secretKey": SK, "clientId": odl_clientId},
             {"ak": AK, "sk": SK, "clientId": odl_clientId}):
    try:
        r = requests.post(uaa_url_prefix + "/api/v1/login/byClientSdk",
                          data=json.dumps(body),
                          headers={"Content-Type": "application/json"}, timeout=20)
        print("   keys=%-28s %s  %s"
              % (",".join(body.keys()), r.status_code, r.text[:160].replace("\n", " ")))
    except Exception as e:
        print("   ERROR", type(e).__name__, e)

print("\n=== try openxlab's own SDK if present ===")
try:
    from openxlab.dataset import get as ol_get
    print("   openxlab.dataset.get exists")
except Exception as e:
    print("   no openxlab.dataset.get:", type(e).__name__)
