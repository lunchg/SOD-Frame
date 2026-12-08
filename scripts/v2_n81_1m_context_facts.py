"""n81: 1M tokens of context expressed in FACTS, under each carrier.

The question is concrete: a 1M-token window, how many facts is that? The answer depends on
how a fact is written, so three fact formats are measured (not guessed), plus the same
accounting for the state and for an expert.

A "fact" here is a (key, value) pair such as "第 3 项的值是 8173". Its token count is
measured with this project's own encoder, because that is the tokeniser the model actually
sees -- a generic estimate would not apply to a character-level vocabulary.
"""
import io
import json
import os
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n81_1m_context_facts.json")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import oc_enc

enc = oc_enc.OCEncoder()

# the three ways a fact can appear in a conversation
FORMATS = {
    "terse":    "第{k}项={v}",
    "normal":   "第 {k} 项的值是 {v}",
    "verbose":  "请记住，数据列表中的第 {k} 项，它的值是 {v}。",
}

WINDOW = 1_000_000

print("== n81: 1M tokens = how many facts? ==")
print("encoder: %d tokens, character level\n" % len(enc))

rows = {}
print("%-10s %-46s %8s %8s" % ("format", "example (k=3, v=8173)", "tokens", "facts/1M"))
for name, tpl in FORMATS.items():
    s = tpl.format(k=3, v=8173)
    ids = enc.encode(s)
    n_tok = len(ids)
    facts = WINDOW // n_tok
    rows[name] = {"example": s, "tokens": n_tok, "facts_per_1M": facts}
    print("%-10s %-46s %8d %8d" % (name, s, n_tok, facts))

# the state, for the same window, on the same accounting
STATE_ITEMS = 1536
STATE_BYTES = 384 * 1024
print("\nfor comparison, the model's persistent state:")
print("   %d bytes = %d fact-slots  (%.2f bytes per fact)"
      % (STATE_BYTES, STATE_ITEMS, STATE_BYTES / STATE_ITEMS))
print("   so a 1M-token window holds %d..%d facts as TEXT,"
      % (rows["verbose"]["facts_per_1M"], rows["terse"]["facts_per_1M"]))
print("   while the state holds %d facts at %.0f bytes each."
      % (STATE_ITEMS, STATE_BYTES / STATE_ITEMS))

print("\n   to hold as many facts in the state as fit in 1M tokens:")
for name in ("terse", "normal", "verbose"):
    f = rows[name]["facts_per_1M"]
    need_bytes = f * (STATE_BYTES / STATE_ITEMS)
    need_experts = (f + 63) // 64
    print("      %-8s %7d facts -> %6.2f MB of state  or  %5d experts"
          % (name, f, need_bytes / 1e6, need_experts))

out = {"window": WINDOW, "formats": rows,
       "state": {"bytes": STATE_BYTES, "slots": STATE_ITEMS,
                 "bytes_per_fact": round(STATE_BYTES / STATE_ITEMS, 2)},
       "facts_in_1M": {k: v["facts_per_1M"] for k, v in rows.items()}}
json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("\nDONE -> %s" % OUT)
