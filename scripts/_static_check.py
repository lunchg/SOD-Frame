# -*- coding: utf-8 -*-
"""static sanity check: compile, and verify every table key that is READ is also SET,
and that no stale identifier from the earlier draft survived."""
import io
import os
import py_compile
import re
import sys

ROOT = r"D:\SeaCoT"
ok = True
for p in ("scripts/measure_util.py", "scripts/v2_n151_marker_channel.py",
          "scripts/v2_n153_context_compression.py", "scripts/v2_n155_compression_grounded.py"):
    path = os.path.join(ROOT, p)
    try:
        py_compile.compile(path, doraise=True)
        print("compile OK   %s" % p)
    except Exception as e:
        ok = False
        print("compile FAIL %s -> %s" % (p, e))

src = io.open(os.path.join(ROOT, "scripts", "v2_n153_context_compression.py"),
              encoding="utf-8").read()
set_keys = set(re.findall(r'table\["([^"]+)"\]\s*=', src))
used = set(re.findall(r'table\["([^"]+)"\]', src))
literal_used = {k for k in used if not k.startswith(("2 blind", "3 codebook"))}
print("\ntable keys SET :", sorted(set_keys))
print("table keys READ:", sorted(used))
missing = literal_used - set_keys - {"0 verbatim", "1 query-aware truncate", "4 zlib lossless"}
# keys built with % formatting are looked up dynamically, which is fine
for k in sorted(literal_used):
    if (k % 14 if "%d" in k else k) not in set_keys and k not in set_keys:
        print("  STALE literal read:", k)
        ok = False

for ident in ("k_med(", 'rate("2 blind %d-char budget" % 14)',
              'rate("3 codebook 8-bit")', '_place_of'):
    if ident in src:
        print("  stale identifier in n153:", ident)
        ok = False

src2 = io.open(os.path.join(ROOT, "scripts", "v2_n155_compression_grounded.py"),
               encoding="utf-8").read()
for ident in ('BUDGET,', 'a3, f3, s3 = run(', 'kept_answer, len(cases),\n'):
    if ident in src2:
        print("  stale identifier in n155:", repr(ident))
        ok = False
print("\n%s" % ("STATIC CHECKS PASS" if ok else "STATIC CHECKS FAILED"))
sys.exit(0 if ok else 1)
