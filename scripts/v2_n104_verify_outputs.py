"""n104: verify both agent outputs against the claims, not against their summaries.

Two files were produced:
    generated_code_big.jsonl        1425 records
    github_python_decoded_v2.txt    4,658,153 lines  (v1 had 596,804 -- 7.8x more)

The line count jump in v2 is suspicious: if <DEDENT> now emits a newline plus indentation,
each dedent splits a logical line into two. That would INFLATE the count while looking like
a fix. So this checks:

    v2: ast.parse() success rate vs v1, and whether line counts per program are sane
    jsonl: record count, UNK, per-language coverage, and actual indentation correctness

Nothing is taken on trust from the producing script's own printout.
"""
import ast
import io
import json
import os
import random
import sys
from collections import Counter

ROOT = r"D:\SeaCoT"
V1 = os.path.join(ROOT, "data", "corpus", "github_python_decoded.txt")
V2 = os.path.join(ROOT, "data", "corpus", "github_python_decoded_v2.txt")
JSONL = os.path.join(ROOT, "data", "corpus", "generated_code_big.jsonl")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import oc_enc

enc = oc_enc.OCEncoder()


def parse_rate(path, n_programs=300):
    """v1/v2 put one program per line, so each LINE is a program. a line that parses is a
    valid program."""
    total = ok = 0
    samples = []
    with io.open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i > 200000:
                break
            src = line.rstrip("\n")
            if not src.strip():
                continue
            total += 1
            if total > n_programs:
                break
            try:
                ast.parse(src)
                ok += 1
                if len(samples) < 2 and len(src) > 60:
                    samples.append(src)
            except SyntaxError:
                pass
    return ok, total, samples


print("== n104: verify both outputs ==")

print("\n-- github_python_decoded (v1 vs v2) --")
for label, path in (("v1", V1), ("v2", V2)):
    if not os.path.exists(path):
        print("   %s missing" % label)
        continue
    ok, total, samples = parse_rate(path)
    print("   %-4s parse %3d/%3d = %.3f   size %.1f MB"
          % (label, ok, total, ok / max(1, total), os.path.getsize(path) / 1e6))
    if label == "v2" and samples:
        print("      v2 sample:")
        for line in samples[0].split("\n")[:6]:
            print("        " + line[:92])

print("\n-- generated_code_big.jsonl --")
recs = [json.loads(l) for l in io.open(JSONL, encoding="utf-8")]
print("   records: %d" % len(recs))
langs = Counter(r.get("language") for r in recs)
print("   by language: %s" % dict(langs))
tasks = Counter(r.get("task") for r in recs)
print("   distinct tasks: %d" % len(tasks))

unk = 0
for r in recs:
    for f in ("desc_zh", "desc_en", "code"):
        unk += sum(1 for i in enc.encode(str(r.get(f, ""))) if i == enc.unk)
print("   total UNK: %d" % unk)

# does the python code actually parse?
py = [r for r in recs if r.get("language") == "python"]
ok = 0
for r in py:
    try:
        ast.parse(r["code"])
        ok += 1
    except SyntaxError:
        pass
print("   python records that parse: %d/%d = %.3f" % (ok, len(py), ok / max(1, len(py))))

print("\n   sample of one task in three languages:")
seen = {}
for r in recs:
    t = r.get("task")
    if r["language"] in ("python", "c", "cpp") and t not in seen.setdefault("_", {}):
        pass
by_task = {}
for r in recs:
    by_task.setdefault(r["task"], {})[r["language"]] = r["code"]
for t, langs_map in list(by_task.items())[:1]:
    print("   task: %s" % t)
    for lang in ("python", "c", "cpp"):
        if lang in langs_map:
            print("      --- %s ---" % lang)
            for line in langs_map[lang].split("\n")[:5]:
                print("        " + line[:88])
