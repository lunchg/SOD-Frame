"""try to download with the supplied cookies through the supported odl_cookie path."""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from opendatalab import Client

COOKIE = (
    "acw_tc=1805ab4917965013762746155e1f00f0448ac6887472594c493b38b539ebed; "
    "uaa-token=eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI1MzQxMDA5OTYiLCJyb2wiOiJST0xFX1JFR0lTVEVSIiwiaXNzIjoiT3BlblhMYWIiLCJpYXQiOjE3OTY1MDE0MDMsInBob25lIjoiMTcyMDE3OTc4ODMiLCJlbWFpbCI6bnVsbCwiZXhwIjoxNzk3NzExMDAzfQ.exHARDuVr3huVWyPqwi6y1FZa02a4J0lf5C9RLmEuMbuTWxzI8KcT8ghzecJ2kNneIO0rSACwS-wd3tTk6q_aA; "
    "opendatalab_session=eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI1MzQxMDA5OTYiLCJyb2wiOiJST0xFX1JFR0lTVEVSIiwiaXNzIjoiT3BlblhMYWIiLCJpYXQiOjE3OTY1MDE0MDMsInBob25lIjoiMTcyMDE3OTc4ODMiLCJlbWFpbCI6bnVsbCwiZXhwIjoxNzk3NzExMDAzfQ.exHARDuVr3huVWyPqwi6y1FZa02a4J0lf5C9RLmEuMbuTWxzI8KcT8ghzecJ2kNneIO0rSACwS-wd3tTk6q_aA; "
    "ssouid=534100996"
)

print("=== Client.get_dataset signature ===")
import inspect
print(inspect.signature(Client.get_dataset))
print(inspect.getsource(Client.get_dataset))

print("\n=== try with cookie ===")
try:
    c = Client()
    ds = c.get_dataset("THUCNews", odl_cookie=COOKIE) if "odl_cookie" in str(
        inspect.signature(Client.get_dataset)) else None
    print("dataset object:", ds)
except TypeError as e:
    print("TypeError:", e)
    try:
        ds = Client().get_dataset("THUCNews")
        print("without cookie:", ds)
    except Exception as e2:
        print("without cookie failed:", type(e2).__name__, str(e2)[:200])
except Exception as e:
    print("ERROR:", type(e).__name__, str(e)[:300])
