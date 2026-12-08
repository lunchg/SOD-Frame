"""call the real OpenXLab SSO endpoint with a timeout, completing the AK/SK handshake."""
import base64
import hashlib
import hmac
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

from openxlab.xlab.handler.user_token import AUTH_CLIENT

AK = "dvzdy9bebapzpomenzjv"
SK = "2x4lzpwowqq5dbj1b2plmwmld1yag0kampbngexz"
EP = AUTH_CLIENT.endpoint
print("endpoint:", EP)

H = {"Content-Type": "application/json", "User-Agent": "openxlab"}


def post(path, payload, timeout=20):
    u = "%s%s" % (EP, path)
    print("\nPOST", u)
    print("   payload:", {k: (v[:8] + "...") if isinstance(v, str) and len(v) > 12 else v
                          for k, v in payload.items()})
    try:
        r = requests.post(u, json=payload, headers=H, timeout=timeout)
        print("   status:", r.status_code)
        print("   body  :", r.text[:300].replace("\n", " "))
        return r
    except requests.exceptions.Timeout:
        print("   TIMEOUT after %ds" % timeout)
    except Exception as e:
        print("   ERROR %s: %s" % (type(e).__name__, str(e)[:200]))
    return None


# step 1: ask for the nonce
r = post("auth", {"ak": AK})
if r is None or r.status_code != 200:
    print("\ncannot reach step 1; stopping")
    sys.exit(1)

data = r.json()
print("\n   parsed keys:", list(data.keys()))
# the response nests twice: {"data": {"data": {"nonce":..., "algorithm":...}}}
inner = data.get("data", {})
inner = inner.get("data", inner)
nonce = inner.get("nonce") or inner.get("Nonce")
algorithm = inner.get("algorithm") or inner.get("Algorithm")
print("   nonce:", nonce, " algorithm:", algorithm)
if not nonce or not algorithm:
    print("   no nonce/algorithm in the response; stopping")
    sys.exit(1)

# step 2: sign and ask for the jwt
algo = algorithm[4:] if algorithm.startswith("Hmac") else algorithm
d = base64.b64encode(hmac.new(SK.encode(), nonce.encode(), algo).digest()).decode()
r2 = post("getJwt", {"ak": AK, "d": d})
if r2 is not None and r2.status_code == 200:
    jwt = r2.json()
    print("\n   JWT obtained. keys:", list(jwt.keys()))
    # persist for the caller
    with open(r"D:\SeaCoT\runs\openxlab_jwt.json", "w", encoding="utf-8") as fh:
        json.dump(jwt, fh, indent=1)
    print("   saved -> runs/openxlab_jwt.json")
