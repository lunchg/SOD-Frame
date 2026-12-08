"""Check which characters are still UNK under the connected 8,528 vocab, printed to a
file as UTF-8 so the console's GBK codepage cannot garble the answer."""
import io
import sys

sys.path.insert(0, r"D:\SeaCoT\scripts")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from oc_enc import OCEncoder  # noqa: E402

enc = OCEncoder()
lines = []
lines.append("final vocab size: %d" % len(enc))
for k, v in enc.meta.items():
    lines.append("  %-20s %s" % (k, v))

probes = [
    "键 55 的值。只输出数字。",
    "键 1847 的值。只输出数字。",
    "计算 7 + 8。只输出数字。",
    "排名 2 对应哪一项。只输出数字。",
    "键 %d 的值。只输出数字。" % 55,
    "k %d = ?" % 55,
]
lines.append("")
lines.append("== per-prompt UNK detail ==")
all_unk = {}
for p in probes:
    ids = enc.encode(p)
    bad = [ch for ch in p if ch not in enc.stoi]
    for ch in bad:
        all_unk[ch] = all_unk.get(ch, 0) + 1
    lines.append("  %-30s %2d tokens  UNK %d  missing=%r"
                 % (p, len(ids), len(bad), bad))

lines.append("")
lines.append("== all missing chars across the probes ==")
for ch, n in sorted(all_unk.items(), key=lambda kv: -kv[1]):
    lines.append("  %r  U+%04X  count %d" % (ch, ord(ch), n))

# Which punctuation / symbols does the BPEmb file actually carry?
lines.append("")
lines.append("== are the punctuation marks in the vocab? ==")
for ch in "。，；？！、：+-=?.·0123456789 ":
    lines.append("  %r  %s" % (ch, "YES" if ch in enc.stoi else "NO"))

# the digits must be present as single chars
lines.append("")
lines.append("== digit ids ==")
lines.append("  " + str({d: enc.stoi.get(d) for d in "0123456789"}))

out = r"D:\SeaCoT\runs\oc_enc_check.txt"
io.open(out, "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
print("\nwritten ->", out)
