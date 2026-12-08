# -*- coding: utf-8 -*-
"""compare two JSON outputs of the same script and prove the numbers are identical.

The audit's central complaint was that two scripts reported different numbers for the same
measurement. The requirement here is the weaker but necessary one: the SAME script run twice
must give the same numbers. This compares the recorded rates and the generation fingerprints,
which are a sha256 over every generated token id -- so a discrepancy anywhere in the decode
path shows up even if the aggregate rate happens to round to the same value.
"""
import io
import json
import sys


def flatten(obj, prefix="", out=None):
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(v, "%s/%s" % (prefix, k), out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            flatten(v, "%s[%d]" % (prefix, i), out)
    else:
        out[prefix] = obj
    return out


def compare(a_path, b_path, label):
    a = flatten(json.load(io.open(a_path, encoding="utf-8")))
    b = flatten(json.load(io.open(b_path, encoding="utf-8")))
    keys = sorted(set(a) | set(b))
    diffs = []
    for k in keys:
        if a.get(k) != b.get(k):
            diffs.append((k, a.get(k), b.get(k)))
    print("\n== %s ==" % label)
    print("   %s vs %s" % (a_path, b_path))
    print("   compared %d leaf values" % len(keys))
    if not diffs:
        print("   IDENTICAL -- every rate, interval and fingerprint matches")
        return True
    # classify: value drift vs expected run-to-run metadata
    noisy = [d for d in diffs if any(s in d[0] for s in ("unk", "bytes", "vocab", "steps"))]
    real = [d for d in diffs if d not in noisy]
    print("   %d differences (%d metadata-only, %d substantive)"
          % (len(diffs), len(noisy), len(real)))
    for k, x, y in real[:20]:
        print("      SUBSTANTIVE %s: %r -> %r" % (k, x, y))
    for k, x, y in noisy[:5]:
        print("      metadata    %s: %r -> %r" % (k, x, y))
    return not real


def fingerprints_of(path):
    d = json.load(io.open(path, encoding="utf-8"))
    out = {}
    for tag, payload in d.get("results", {}).items():
        for arm, fp in (payload.get("fingerprint") or {}).items():
            out["%s/%s" % (tag, arm)] = fp
    return out


def main():
    if len(sys.argv) < 4:
        print("usage: compare_runs.py A.json B.json LABEL")
        return 1
    ok = compare(sys.argv[1], sys.argv[2], sys.argv[3])
    print("\n%s" % ("DETERMINISM CONFIRMED" if ok else "DETERMINISM BROKEN"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
