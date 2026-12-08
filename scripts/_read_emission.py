import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
R = r"D:\SeaCoT\runs"
for f in ("v2_n31_real_model_integration.json", "v2_n14_tokens_vs_oc.json",
          "v2_n10_two_track.json", "v2_n11_head_to_head.json"):
    p = os.path.join(R, f)
    print("===", f)
    if not os.path.exists(p):
        print("   missing")
        continue
    d = json.load(open(p, encoding="utf-8"))
    print(json.dumps(d, ensure_ascii=False)[:800])
    print()
