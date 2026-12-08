"""write the supplied cookie into the odl config and test whether get_info authenticates."""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CONF = r"C:\Users\luncha\.opendatalab\config.json"
COOKIE = (
    "acw_tc=1805ab4917965013762746155e1f00f0448ac6887472594c493b38b539ebed; "
    "uaa-token=eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI1MzQxMDA5OTYiLCJyb2wiOiJST0xFX1JFR0lTVEVSIiwiaXNzIjoiT3BlblhMYWIiLCJpYXQiOjE3OTY1MDE0MDMsInBob25lIjoiMTcyMDE3OTc4ODMiLCJlbWFpbCI6bnVsbCwiZXhwIjoxNzk3NzExMDAzfQ.exHARDuVr3huVWyPqwi6y1FZa02a4J0lf5C9RLmEuMbuTWxzI8KcT8ghzecJ2kNneIO0rSACwS-wd3tTk6q_aA; "
    "opendatalab_session=eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI1MzQxMDA5OTYiLCJyb2wiOiJST0xFX1JFR0lTVEVSIiwiaXNzIjoiT3BlblhMYWIiLCJpYXQiOjE3OTY1MDE0MDMsInBob25lIjoiMTcyMDE3OTc4ODMiLCJlbWFpbCI6bnVsbCwiZXhwIjoxNzk3NzExMDAzfQ.exHARDuVr3huVWyPqwi6y1FZa02a4J0lf5C9RLmEuMbuTWxzI8KcT8ghzecJ2kNneIO0rSACwS-wd3tTk6q_aA; "
    "ssouid=534100996"
)

cfg = json.load(open(CONF, encoding="utf-8"))
cfg["user.token"] = COOKIE
json.dump(cfg, open(CONF, "w", encoding="utf-8"), indent=4, sort_keys=True,
          separators=(",", ":"))
print("wrote cookie into", CONF)
print("endpoint:", cfg["endpoint"])

from opendatalab.client import Client

c = Client(cfg["endpoint"], "", COOKIE)
api = c.get_api()
print("\ncaller attrs:", [a for a in dir(api) if not a.startswith("_")])

for ds in ("THUCNews",):
    print("\n=== get_info(%s) ===" % ds)
    try:
        info = api.get_info(ds)
        print("   OK:", json.dumps(info, ensure_ascii=False)[:400])
    except Exception as e:
        print("   ERROR %s: %s" % (type(e).__name__, str(e)[:300]))
        try:
            print("   status:", getattr(e, "STATUS_CODE", "?"))
        except Exception:
            pass
