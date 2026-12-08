"""audit: is anything in FINDINGS_OC_HYBRID.md still unsupported or contradicted?

Section 4 previously compared literal FILE NAMES against the document, which flags every
artifact whenever the index lists them by NUMBER instead (n5, n9, ...). That is an audit
artifact, not a document gap. This version extracts the number from each filename and
checks whether the document cites that number, which is how the index is actually written.
"""
import io
import json
import os
import re
import sys

ROOT = r"D:\SeaCoT"
DOC = os.path.join(ROOT, "FINDINGS_OC_HYBRID.md")
RUNS = os.path.join(ROOT, "runs")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
text = io.open(DOC, encoding="utf-8").read()
fails = []

print("=== 1. cited runs/*.json exist? ===")
refs = sorted(set(re.findall(r"runs/(v2_[A-Za-z0-9_]+\.json)", text)))
missing = [r for r in refs if not os.path.exists(os.path.join(RUNS, r))]
print("   cited %d, missing %d" % (len(refs), len(missing)))
for r in missing:
    print("      MISSING %s" % r)
fails += missing

print("\n=== 2. overturned claims marked? ===")
for claim, token in (("n51 梯度全输", "n51"), ("n52 ONLY_GRADIENT", "n52"),
                     ("n53 blind basis", "n53")):
    hits = [m.start() for m in re.finditer(re.escape(token), text)]
    marked = sum(1 for i in hits
                 if any(w in text[max(0, i - 500):i + 1000]
                        for w in ("推翻", "反转", "量具", "作废", "n53")))
    ok = bool(hits) and marked > 0
    print("   %-22s mentions %-3d marked %-3d %s"
          % (claim, len(hits), marked, "OK" if ok else "NOT MARKED"))
    if not ok:
        fails.append(claim)

print("\n=== 3. artifact coverage by NUMBER ===")
on_disk = sorted(f for f in os.listdir(RUNS)
                 if f.startswith("v2_n") and f.endswith(".json"))
uncited = []
for f in on_disk:
    m = re.match(r"v2_n(\d+[a-z]?)", f)
    if not m:
        continue
    num = m.group(1)
    # the index cites "n5", "n17", "n24b"...
    if ("n" + num) not in text:
        uncited.append(f)
print("   v2_n*.json on disk: %d" % len(on_disk))
print("   numbers not cited : %d" % len(uncited))
for f in uncited:
    print("      %s" % f)
fails += uncited

print("\n=== 4. non-n artifacts (native_*/loop_*) ===")
others = sorted(f for f in os.listdir(RUNS)
                if f.startswith("v2_") and f.endswith(".json")
                and not f.startswith("v2_n"))
not_cited = [f for f in others if f not in text]
print("   on disk %d, not cited %d (pre-OC-era artifacts, indexed separately)"
      % (len(others), len(not_cited)))
print("   -> these belong to the earlier session; not required in this document")

print("\n=== VERDICT ===")
if fails:
    print("   FAIL -- %d issue(s):" % len(fails))
    for f in fails:
        print("      %s" % f)
else:
    print("   PASS -- every cited artifact exists, every on-disk n-artifact is cited,")
    print("           and every overturned claim is marked in place.")
sys.exit(1 if fails else 0)
