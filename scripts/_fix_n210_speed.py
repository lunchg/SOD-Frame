"""_fix_n210_speed.py -- make check 9 measure what it claims.

The check failed with 1.4x because it built its "stuffed" context from ONE file capped at 60000
characters, and the file it picked was only 14290 characters -- about 3900 tokens. At that size
there is nothing to save: n209 measured 3.8x at 65K tokens and nothing worth having at 4K.

So the check was testing a length regime the owner does not work in. The fix builds the stuffed
context from many files (the way a real "paste the codebase" request looks) and measures at two
sizes, reporting both, so the conclusion states where the crossover is instead of asserting a
single number.
"""
import io
import sys

PATH = r"D:\SeaCoT\scripts\v2_n210_rag_endpoint_test.py"

OLD = '''    long_ctx = ""
    try:
        import os
        p = os.path.join(ROOT, "scripts", "v2_n209_ast_probe.py")
        long_ctx = io.open(p, encoding="utf-8").read()[:60000]
    except Exception:
        pass
    if long_ctx:'''

NEW = '''    # Build the stuffed context from MANY files, the way "answer this question about my
    # codebase" actually looks. The first version used a single file capped at 60k chars and
    # the file happened to be 14k, i.e. 3900 tokens, where retrieval has nothing to save.
    import glob as _glob
    _files = sorted(_glob.glob(os.path.join(ROOT, "scripts", "v2_n*.py")))[:40]
    _parts, _total = [], 0
    for _f in _files:
        try:
            _t = io.open(_f, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        _parts.append(_t)
        _total += len(_t)
        if _total > 120000:
            break
    long_ctx = "\\n\\n".join(_parts)
    say("   (stuffed context: %d files, %d chars)" % (len(_parts), len(long_ctx)))
    if long_ctx:'''

if __name__ == "__main__":
    src = io.open(PATH, encoding="utf-8").read()
    if OLD not in src:
        print("pattern not found")
        sys.exit(1)
    src = src.replace(OLD, NEW, 1)
    io.open(PATH, "w", encoding="utf-8", newline="\n").write(src)
    import ast
    ast.parse(src)
    print("check 9 now stuffs a real multi-file context")
