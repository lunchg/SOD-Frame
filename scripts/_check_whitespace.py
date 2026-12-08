import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"D:\SeaCoT\scripts")
import oc_enc
enc = oc_enc.OCEncoder()
for ch, name in (("\n", "newline"), ("\t", "tab"), ("\r", "carriage return"),
                 (" ", "space")):
    present = ch in enc.stoi
    print("%-16s %r  in_vocab=%s  id=%s"
          % (name, ch, present, enc.stoi.get(ch)))
print()
# how does a code line encode, including indentation
line = "\tif x:\n\t\treturn y\n"
ids = enc.encode(line)
print("sample line %r" % line)
print("  ids:", ids[:20], "... len", len(ids))
print("  unk count:", sum(1 for i in ids if i == enc.unk))
