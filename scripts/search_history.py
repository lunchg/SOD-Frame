"""search_history.py -- grep my own conversation history.

Usage:
  python search_history.py "keyword" [--n 5] [--ctx 3] [--session PATH]

Reads the compressed session log (zstd jsonl), decompresses streaming, finds
messages whose text contains the keyword, prints surrounding context lines.

Why: DANGER_LIST.md is a summary (can be wrong/biased). This is the raw record.
Use it to VERIFY a number I am confident about -- if the number is not here,
my confidence is wrong.
"""
import argparse
import json
import os
import sys

import zstandard as zstd

# Windows consoles default to GBK and blow up on emoji / box-drawing chars found
# in the transcript. Force UTF-8 with replacement so a hit never crashes the run.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DEFAULT_ROOT = os.path.expanduser(r"~\.dsh\sessions")


def iter_lines(path):
    dctx = zstd.ZstdDecompressor()
    with open(path, "rb") as fh:
        with dctx.stream_reader(fh) as reader:
            buf = b""
            while True:
                chunk = reader.read(1 << 20)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        yield line.decode("utf-8", "replace")
            if buf.strip():
                yield buf.decode("utf-8", "replace")


def text_of(obj):
    """flatten a record into searchable text.

    Records are wrapped as {type, seq, time, data}; the payload lives in `data`,
    so serialise the WHOLE record instead of guessing field names (guessing was
    the first bug -- it reported 0 hits for strings that certainly exist).
    """
    return json.dumps(obj, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keyword")
    ap.add_argument("--n", type=int, default=5, help="max hits")
    ap.add_argument("--ctx", type=int, default=200, help="chars of context")
    ap.add_argument("--session", default=None)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list or not a.session:
        cands = []
        for dirpath, _, files in os.walk(a.root):
            for f in files:
                if f.endswith(".jsonl.zstd"):
                    p = os.path.join(dirpath, f)
                    cands.append((os.path.getmtime(p), p))
        cands.sort(reverse=True)
        if a.list:
            for mt, p in cands[:20]:
                print("%.1f MB  %s" % (os.path.getsize(p) / 1e6, p))
            return
        if a.session is None:
            a.session = cands[0][1]
            print("[using most recent: %s]" % a.session, flush=True)

    kw = a.keyword
    hits = 0
    nlines = 0
    for line in iter_lines(a.session):
        nlines += 1
        try:
            obj = json.loads(line)
        except Exception:
            continue
        t = text_of(obj)
        if kw.lower() in t.lower():
            i = t.lower().index(kw.lower())
            lo = max(0, i - a.ctx)
            hi = min(len(t), i + len(kw) + a.ctx)
            role = obj.get("role") or obj.get("type") or obj.get("kind") or "?"
            print("\n--- hit %d | line %d | role=%s ---" % (hits + 1, nlines, role),
                  flush=True)
            print(t[lo:hi].replace("\n", " "), flush=True)
            hits += 1
            if hits >= a.n:
                break
    print("\n[scanned %d lines, %d hits]" % (nlines, hits), flush=True)
    if hits == 0:
        print("[NOT FOUND]  ->  if you were confident this existed, that confidence was wrong")


if __name__ == "__main__":
    main()
