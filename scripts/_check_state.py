"""check corpus state, pretrain artifacts, and where DSH keeps its MCP config."""
import glob
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"D:\SeaCoT"

print("=== corpus ===")
for f in glob.glob(os.path.join(ROOT, "data", "corpus", "**", "*"), recursive=True):
    if os.path.isfile(f):
        rel = os.path.relpath(f, ROOT)
        print("  %9.3f GB  %s" % (os.path.getsize(f) / 1e9, rel))

print("\n=== pretrain artifacts ===")
found = False
for pat in ("runs/*pretrain*", "runs/*token*", "data/*.bin", "data/*.npy", "*.pt"):
    for h in glob.glob(os.path.join(ROOT, pat)):
        print("  ", os.path.relpath(h, ROOT))
        found = True
if not found:
    print("   none -- pretraining has not started")

print("\n=== DSH config locations ===")
cands = [
    os.path.expanduser(r"~\.dsh\config.json"),
    os.path.expanduser(r"~\.dsh\settings.json"),
    os.path.expanduser(r"~\.dsh\dsh.json"),
    os.path.expanduser(r"~\.config\dsh\config.json"),
]
for p in cands:
    if os.path.exists(p):
        print("  FOUND", p)
        try:
            d = json.load(open(p, encoding="utf-8"))
            print("     top keys:", list(d.keys())[:15])
            for k in ("mcpServers", "mcp", "plugins", "profile"):
                if k in d:
                    print("     %s: %s" % (k, json.dumps(d[k], ensure_ascii=False)[:300]))
        except Exception as e:
            print("     parse error:", e)
    else:
        print("  absent", p)

print("\n=== any .dsh dir at all ===")
dsh = os.path.expanduser("~/.dsh")
if os.path.isdir(dsh):
    for dp, dirs, files in os.walk(dsh):
        depth = dp[len(dsh):].count(os.sep)
        if depth > 2:
            dirs[:] = []
            continue
        for f in files[:8]:
            print("   ", os.path.relpath(os.path.join(dp, f), dsh))
else:
    print("   no ~/.dsh")
