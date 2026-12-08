"""verify the THUCNews inner zip actually contains readable Chinese, by measurement.

The zip has 1,672,196 entries, and the directory names print as mojibake in the listing
(`Σ╜ôΦé▓` instead of 体育) because zip stores names in the original encoding, which is not
utf-8 and has no utf-8 flag. That is only a FILENAME issue: the file CONTENT is separate and
must be checked on its own.

So this reads the first bytes of a few real .txt members and scores utf-8/gb18030, exactly
as the ChineseSimile check did. Nothing is extracted.
"""
import io
import sys
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ZIP = r"D:\SeaCoT\data\corpus\_work\THUCNews.zip"


def cjk_score(txt):
    if not txt:
        return 0.0
    cjk = sum(1 for c in txt if "\u4e00" <= c <= "\u9fff")
    bad = sum(1 for c in txt if c == "\ufffd")
    return (cjk - 3 * bad) / len(txt)


with zipfile.ZipFile(ZIP) as z:
    names = z.namelist()
    real = [n for n in names
            if n.endswith(".txt") and not n.startswith("__MACOSX") and "._" not in n]
    print("entries: %d   text files: %d" % (len(names), len(real)))

    # fix the member name encoding for display: cp437 -> gbk is the usual pairing
    print("\nsample names, decoded cp437->gbk:")
    for n in real[:6]:
        try:
            fixed = n.encode("cp437").decode("gbk")
        except Exception:
            fixed = n + "  (cannot re-decode)"
        print("   %s" % fixed)

    print("\ncontent encoding test on 3 files:")
    for n in real[:3]:
        raw = z.read(n)[:4000]
        best = []
        for enc in ("utf-8", "gb18030", "utf-16"):
            try:
                txt = raw.decode(enc, errors="replace")
            except Exception:
                continue
            best.append((cjk_score(txt), enc, txt[:70].replace("\n", " ")))
        best.sort(reverse=True)
        for s, enc, sample in best:
            print("   %-10s %+.3f  %r" % (enc, s, sample))
        print("   -> %s\n" % (best[0][1] if best else "?"))

    # how many non-macosx real files and their total size
    real_all = [n for n in names
                if not n.startswith("__MACOSX") and "._" not in n and not n.endswith("/")]
    total = sum(z.getinfo(n).file_size for n in real_all)
    print("real files: %d   uncompressed %.2f GB" % (len(real_all), total / 1e9))
