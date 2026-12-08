"""check what text data actually exists, before planning any pretraining."""
import glob
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\SeaCoT"
print("=== data files > 10 KB ===")
for root in (os.path.join(ROOT, "data"), os.path.join(ROOT, "runs")):
    for f in glob.glob(os.path.join(root, "*")):
        if os.path.isfile(f) and os.path.getsize(f) > 10000:
            rel = os.path.relpath(f, ROOT)
            print("  %8.1f MB  %s" % (os.path.getsize(f) / 1e6, rel))

print("\n=== train.jsonl shape ===")
p = os.path.join(ROOT, "data", "train.jsonl")
with open(p, encoding="utf-8") as fh:
    for i, line in enumerate(fh):
        if i >= 3:
            break
        d = json.loads(line)
        print("  item:", {k: str(v)[:70] for k, v in d.items()})
n = sum(1 for _ in open(p, encoding="utf-8"))
print("  lines:", n)

print("\n=== is there any raw chinese prose to measure corpus relevance on? ===")
candidates = []
for root in (os.path.join(ROOT, "data"), os.path.join(ROOT, "runs"),
             os.path.join(ROOT, "_hf_cache")):
    if not os.path.isdir(root):
        continue
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            fp = os.path.join(dirpath, fn)
            try:
                sz = os.path.getsize(fp)
            except OSError:
                continue
            if sz < 100000:
                continue
            if not fn.endswith((".txt", ".jsonl", ".json", ".md")):
                continue
            candidates.append((sz, fp))
candidates.sort(reverse=True)
for sz, fp in candidates[:10]:
    print("  %8.1f MB  %s" % (sz / 1e6, os.path.relpath(fp, ROOT)))

print("\n=== the vocab file: is it text or vectors? ===")
vp = os.path.join(ROOT, "data", "zh", "zh.wiki.bpe.vs10000.d300.w2v.txt")
with open(vp, encoding="utf-8") as fh:
    header = fh.readline().split()
    print("  header:", header)
    for i in range(3):
        line = fh.readline()
        parts = line.split(" ")
        print("  entry %d: token=%r  rest_len=%d  sample=%s"
              % (i, parts[0], len(parts) - 1, parts[1:4]))
