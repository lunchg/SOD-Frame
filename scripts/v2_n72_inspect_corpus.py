"""inspect both downloaded archives: what is inside, how much text, what encoding.

Verification before any of it is used for training. For each archive:
    member count, total uncompressed size, sample member names
    the first few bytes of a large text member, decoded, to confirm it is Chinese prose
    a rough character count so the corpus size is known in the unit that matters

Nothing is extracted; each tar is streamed and only the first text member is read.
"""
import io
import os
import sys
import tarfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEST = r"D:\SeaCoT\data\corpus"


def look(path):
    print("\n=== %s (%.3f GB) ===" % (os.path.basename(path), os.path.getsize(path) / 1e9))
    try:
        with tarfile.open(path, "r:gz") as t:
            members = t.getmembers()
            files = [m for m in members if m.isfile()]
            total = sum(m.size for m in files)
            print("   members %d (files %d)  uncompressed %.2f GB"
                  % (len(members), len(files), total / 1e9))
            print("   sample names:")
            for m in files[:6]:
                print("      %-64s %10.1f MB" % (m.name, m.size / 1e6))

            # read the first sizeable text member
            target = max(files, key=lambda m: m.size)
            print("   largest member: %s (%.1f MB)" % (target.name, target.size / 1e6))
            fh = t.extractfile(target)
            raw = fh.read(4000)
            for enc in ("utf-8", "gb18030", "utf-16"):
                try:
                    txt = raw.decode(enc, errors="strict")
                    print("   decodes as %-8s -> %r" % (enc, txt[:120].replace("\n", " ")))
                    break
                except Exception:
                    continue
            else:
                print("   cannot decode the first 4000 bytes as utf-8/gb18030/utf-16")
                print("   raw head:", raw[:60])
    except Exception as e:
        print("   FAILED: %s %s" % (type(e).__name__, str(e)[:160]))


for f in sorted(os.listdir(DEST)):
    if f.endswith((".tar.gz", ".tgz")):
        look(os.path.join(DEST, f))
