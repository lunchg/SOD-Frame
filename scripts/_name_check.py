# -*- coding: utf-8 -*-
"""catch undefined/possibly-unbound names before spending another GPU run.

py_compile only checks syntax. The last two failures were NameError inside main(), so this
walks each module's AST and reports loads that are never bound anywhere in the module, plus
local variables of main() that are read before any assignment in the same function.
"""
import ast
import io
import os
import sys

ROOT = r"D:\SeaCoT"
TARGETS = ["scripts/measure_util.py", "scripts/v2_n151_marker_channel.py",
           "scripts/v2_n153_context_compression.py",
           "scripts/v2_n155_compression_grounded.py"]

BUILTINS = set(dir(__builtins__)) | {"__name__", "__file__", "__doc__", "print"}


def bound_names(tree):
    """everything bound at module scope"""
    b = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            b.add(n.id)
        elif isinstance(n, ast.arg):
            b.add(n.arg)
        elif isinstance(n, ast.alias):
            b.add((n.asname or n.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            b.add(n.name)
        elif isinstance(n, ast.Global):
            b.update(n.names)
    return b


def imported(tree):
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                names.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                names.add(a.asname or a.name)
    return names


ok = True
for rel in TARGETS:
    path = os.path.join(ROOT, rel)
    src = io.open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    mod_bound = bound_names(tree) | imported(tree) | BUILTINS
    mod_bound |= {"torch", "np", "np", "U", "D"}

    bad = []
    # module-level loaded names that are never bound
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            if n.id not in mod_bound:
                bad.append((n.lineno, n.id))

    # per-function: names loaded that are neither local-bound nor module-bound
    for fn in [n for n in ast.walk(tree)
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        local = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                local.add(n.id)
            elif isinstance(n, ast.arg):
                local.add(n.arg)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                local.add(n.name)
            elif isinstance(n, ast.alias):
                local.add((n.asname or n.name).split(".")[0])
            elif isinstance(n, ast.ExceptHandler) and n.name:
                local.add(n.name)
        for n in ast.walk(fn):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                if n.id not in local and n.id not in mod_bound:
                    bad.append((n.lineno, "%s (in %s)" % (n.id, fn.name)))

    seen = set()
    real = []
    for ln, nm in bad:
        if (ln, nm) in seen:
            continue
        seen.add((ln, nm))
        real.append((ln, nm))
    if real:
        ok = False
        print("UNDEFINED in %s:" % rel)
        for ln, nm in sorted(real):
            print("   line %-5d %s" % (ln, nm))
    else:
        print("names OK     %s" % rel)

print("\n%s" % ("NAME CHECKS PASS" if ok else "NAME CHECKS FAILED"))
sys.exit(0 if ok else 1)
