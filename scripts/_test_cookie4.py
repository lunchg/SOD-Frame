"""construct Dataset directly with odl_cookie, then try to list and fetch files."""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from opendatalab.dataset import Dataset

COOKIE = (
    "acw_tc=1805ab4917965013762746155e1f00f0448ac6887472594c493b38b539ebed; "
    "uaa-token=eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI1MzQxMDA5OTYiLCJyb2wiOiJST0xFX1JFR0lTVEVSIiwiaXNzIjoiT3BlblhMYWIiLCJpYXQiOjE3OTY1MDE0MDMsInBob25lIjoiMTcyMDE3OTc4ODMiLCJlbWFpbCI6bnVsbCwiZXhwIjoxNzk3NzExMDAzfQ.exHARDuVr3huVWyPqwi6y1FZa02a4J0lf5C9RLmEuMbuTWxzI8KcT8ghzecJ2kNneIO0rSACwS-wd3tTk6q_aA; "
    "opendatalab_session=eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI1MzQxMDA5OTYiLCJyb2wiOiJST0xFX1JFR0lTVEVSIiwiaXNzIjoiT3BlblhMYWIiLCJpYXQiOjE3OTY1MDE0MDMsInBob25lIjoiMTcyMDE3OTc4ODMiLCJlbWFpbCI6bnVsbCwiZXhwIjoxNzk3NzExMDAzfQ.exHARDuVr3huVWyPqwi6y1FZa02a4J0lf5C9RLmEuMbuTWxzI8KcT8ghzecJ2kNneIO0rSACwS-wd3tTk6q_aA; "
    "ssouid=534100996"
)

for name in ("THUCNews", "Wiki2019zh", "wikipedia"):
    try:
        ds = Dataset("https://opendatalab.org.cn/datasets/%s" % name, odl_cookie=COOKIE)
        print("=== %s ===" % name)
        print("   dataset_name:", ds.dataset_name)
        print("   oss_bucket:", ds.oss_bucket, " bucket:", ds.bucket_name,
              " prefix:", ds.oss_path_prefix)
        # try to trigger metadata load
        for attr in ("get_meta", "meta", "list_files", "files", "__len__"):
            if hasattr(ds, attr):
                print("   has", attr)
    except Exception as e:
        print("=== %s ERROR %s: %s" % (name, type(e).__name__, str(e)[:200]))
