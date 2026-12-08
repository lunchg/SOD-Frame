"""inspect what GitHub-Python actually contains before deciding to use it.

The zip holds entries named orig.N.good / orig.N.id -- that naming suggests a program-repair
dataset (good code / buggy id pairs), not a raw GitHub dump. If so, 3.69 GB of it is
mostly DUPLICATED text (each file appears once as good and once as id), and using it as
pretraining code would teach repair pairs rather than code.

Measured: the file list, the actual text of one sample from each kind, and how much is
duplicated.
"""
import io
import json
import os
import sys
import zipfile
from collections import Counter

ROOT = r"D:\SeaCoT"
ZIP = os.path.join(ROOT, "data", "corpus", "data_minimal.zip")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
print("=== GitHub-Python: what is inside ===")

with zipfile.ZipFile(ZIP) as z:
    infos = z.infolist()
    files = [i for i in infos if i.file_size > 0]
    print("entries with content: %d" % len(files))

    by_ext = Counter(os.path.splitext(i.filename)[1] for i in files)
    print("\nextensions:")
    for ext, n in by_ext.most_common():
        total = sum(i.file_size for i in files if os.path.splitext(i.filename)[1] == ext)
        print("   %-12s %3d files  %8.2f MB" % (ext or "(none)", n, total / 1e6))

    print("\nall entries:")
    for i in files:
        print("   %-52s %9.2f MB" % (i.filename, i.file_size / 1e6))

    # sample the two kinds
    for kind in (".good", ".id"):
        cand = next((i for i in files if i.filename.endswith(kind)), None)
        if not cand:
            continue
        print("\n=== sample from %s ===" % cand.filename)
        with z.open(cand) as fh:
            raw = fh.read(1200)
        for enc in ("utf-8", "gb18030"):
            try:
                txt = raw.decode(enc)
                break
            except Exception:
                txt = None
        if txt is None:
            print("   (decode failed) raw:", raw[:80])
            continue
        for line in txt.split("\n")[:10]:
            print("   " + line[:100])

    # duplication check: same content hashed
    import hashlib
    digests = {}
    for i in files:
        with z.open(i) as fh:
            h = hashlib.sha256()
            while True:
                b = fh.read(1 << 22)
                if not b:
                    break
                h.update(b)
        digests.setdefault(h.hexdigest(), []).append(i.filename)
    dup = {k: v for k, v in digests.items() if len(v) > 1}
    print("\n=== duplication ===")
    print("   distinct contents: %d of %d files" % (len(digests), len(files)))
    for k, v in list(dup.items())[:6]:
        print("   identical: %s" % (", ".join(os.path.basename(x) for x in v)))
