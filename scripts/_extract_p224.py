"""Extract the exact P2.24 script from the previous session transcript.

Why: I must run N1 on the SAME protocol as P2.24. Re-deriving the script from
memory is exactly error mode E5 (comparing numbers produced by different code).
So: pull the literal text that was written, and reuse it verbatim.
"""
import json
import sys

import zstandard as zstd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PATH = sys.argv[1] if len(sys.argv) > 1 else None
NEEDLE = "v2_p2_24_combo_split.json"

dctx = zstd.ZstdDecompressor()
hits = []
with open(PATH, "rb") as fh:
    with dctx.stream_reader(fh) as rd:
        buf = b""
        while True:
            chunk = rd.read(1 << 20)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line.decode("utf-8", "replace"))
                except Exception:
                    continue
                text = json.dumps(obj, ensure_ascii=False)
                if NEEDLE not in text:
                    continue
                # walk for the largest string payload containing the needle
                stack = [obj]
                while stack:
                    cur = stack.pop()
                    if isinstance(cur, dict):
                        stack.extend(cur.values())
                    elif isinstance(cur, list):
                        stack.extend(cur)
                    elif isinstance(cur, str) and NEEDLE in cur and len(cur) > 800:
                        hits.append(cur)

print("[candidates %d]" % len(hits), flush=True)
# print the longest one: that is the script body
hits.sort(key=len, reverse=True)
for i, h in enumerate(hits[:3]):
    print("\n===== candidate %d  len=%d =====" % (i, len(h)), flush=True)
    print(h[:200].replace("\n", "\\n"), flush=True)

if hits:
    out = "D:\\SeaCoT\\runs\\_p224_extracted.txt"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(hits[0])
    print("\n[written %s  len=%d]" % (out, len(hits[0])), flush=True)
