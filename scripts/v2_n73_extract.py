"""extract both archives and identify the real text encoding by measurement.

Findings from the inspection pass:

    THUCNews.tar.gz  contains  THUCNews/THUCNews.zip  (1560 MB)  -- a ZIP inside the tar
    ChineseSimile    contains  train.txt (1145 MB) that is NOT utf-8, gb18030 or utf-16

So two extra steps are needed before any of this can be used:

    1. THUCNews needs its inner zip extracted.
    2. ChineseSimile's encoding must be identified by trying the candidate family and
       scoring on how many characters land in the CJK range -- guessing by eye produced
       mojibake, so the check is numeric.

The encoding test is the important part: a wrong decode silently destroys the corpus, and
it would show up much later as a bad tokenizer, not as an obvious error.
"""
import os
import sys
import tarfile
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEST = r"D:\SeaCoT\data\corpus"
WORK = r"D:\SeaCoT\data\corpus\_work"
os.makedirs(WORK, exist_ok=True)


def cjk_score(txt):
    """fraction of characters that are CJK, plus a penalty for replacement chars"""
    if not txt:
        return 0.0
    cjk = sum(1 for c in txt if "\u4e00" <= c <= "\u9fff")
    bad = sum(1 for c in txt if c == "\ufffd")
    return (cjk - 3 * bad) / len(txt)


print("=== step 1: extract the tar members ===")
for name in ("THUCNews.tar.gz", "ChineseSimile.tar.gz"):
    path = os.path.join(DEST, name)
    print("\n%s" % name)
    with tarfile.open(path, "r:gz") as t:
        for m in t.getmembers():
            if not m.isfile():
                continue
            out = os.path.join(WORK, os.path.basename(m.name))
            if os.path.exists(out) and os.path.getsize(out) == m.size:
                print("   %-46s already extracted" % os.path.basename(m.name))
                continue
            print("   extracting %-30s %.1f MB" % (os.path.basename(m.name), m.size / 1e6))
            with t.extractfile(m) as src, open(out, "wb") as dst:
                while True:
                    b = src.read(1 << 24)
                    if not b:
                        break
                    dst.write(b)

print("\n=== step 2: identify the ChineseSimile encoding by score ===")
train = os.path.join(WORK, "train.txt")
if os.path.exists(train):
    raw = open(train, "rb").read(200000)
    best = []
    for enc in ("utf-8", "gb18030", "gbk", "big5", "utf-16-le", "utf-16-be", "utf-16"):
        try:
            txt = raw.decode(enc, errors="replace")
        except Exception:
            continue
        s = cjk_score(txt)
        best.append((s, enc, txt[:60].replace("\n", " ")))
    best.sort(reverse=True)
    print("   encodings ranked by CJK fraction:")
    for s, enc, sample in best:
        print("      %-10s score %+.3f   %r" % (enc, s, sample))
    win = best[0][1] if best else "?"
    print("   -> best: %s" % win)
    with open(os.path.join(WORK, "encoding.txt"), "w", encoding="utf-8") as fh:
        fh.write(win)

print("\n=== step 3: extract the inner zip (THUCNews) ===")
inner = os.path.join(WORK, "THUCNews.zip")
if os.path.exists(inner):
    with zipfile.ZipFile(inner) as z:
        names = z.namelist()
        print("   entries: %d" % len(names))
        for n in names[:8]:
            print("      %-58s %10.1f MB" % (n, z.getinfo(n).file_size / 1e6))
else:
    print("   no inner zip found")

print("\n=== work dir ===")
for f in sorted(os.listdir(WORK)):
    p = os.path.join(WORK, f)
    if os.path.isfile(p):
        print("   %-36s %.3f GB" % (f, os.path.getsize(p) / 1e9))
