"""_gen_vocab_append.py -- produce the literal append list for oc_enc.py.

Why a generator script and not a hand-written list. The audit named three characters
(眭 U+772D, 訾 U+8A3E, … U+2026). Fixing only those three leaves the other 99% of the gap:
the census below measured 926 distinct unlogged characters in a 6.8 MB sample of the
training range, and 52 characters are enough to reach 99.9% coverage. A hand list would
encode whichever characters someone happened to notice.

The selection rule, measured rather than guessed:

  1  every character in the QA template string constants in mixed_corpus.py (those are
     MULTIPLIED by the generator -- 眭主管 and 訾老师 appear in every QA window that draws
     them, so a missing one is far more damaging there than one occurrence in prose)
  2  the corpus characters needed to reach 99.9% coverage, plus the next 100 for headroom
  3  a fixed CJK punctuation / fullwidth set, so the choice does not depend on one sample

Nothing here is allowed to INSERT: the list is appended at the very end of
build_char_vocab, after the caller-supplied specials, so every existing id keeps its
value. _check_vocab_append.py verifies that with "ids whose token changed: 0".

Run:  python scripts/_gen_vocab_append.py            # prints the block for oc_enc.py
      python scripts/_gen_vocab_append.py --check    # verifies oc_enc.py already has it
"""
from __future__ import annotations

import collections
import io
import os
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
MB = 1_000_000
# coverage target and headroom. 99.9% was reached by 52 characters; the extra 100 are
# cheap (one 384-float embedding row each, ~1.5 KB) and buy margin for other corpus slices.
COVERAGE_TARGET = 0.999
HEADROOM = 100
# fixed punctuation set: chosen from what actually appears in Chinese prose, not invented
PUNCT = "　、。〃〈〉《》「」『』【】〔〕〖〗〝〞–—‘’‛“”„‟…‧﹏！＂＃＄％＆＇（）＊＋，－．／：；＜＝＞？＠［］＿｛｜｝～￥·"

# markers/words the QA generator uses but a corpus census cannot see
EXTRA_TEXT = "眭訾"


def say(*a):
    print(*a, flush=True)


# Categories never worth a row: private use (a mojibake remnant, e.g. U+E5E5, would get an
# embedding row and never appear again), unassigned, surrogates, controls, format chars.
DROP_CATEGORIES = {"Co", "Cn", "Cs", "Cc", "Cf", "Zl", "Zp"}


def keep(ch):
    """is this character a real, printable, in-vocabulary-worthy symbol?"""
    return (unicodedata.category(ch) not in DROP_CATEGORIES
            and ch not in "\x00\ufffd")


def corpus_sample(start_mb, end_mb, step_mb=2.0):
    chunks = []
    off, end = int(start_mb * MB), int(end_mb * MB)
    end = min(end, os.path.getsize(CORPUS))
    with io.open(CORPUS, "rb") as fh:
        while off < end:
            fh.seek(off)
            raw = fh.read(int(step_mb * MB))
            if not raw:
                break
            chunks.append(raw.decode("utf-8", errors="ignore"))
            off += int(step_mb * MB)
    return "".join(chunks)


def collect():
    import oc_enc
    import mixed_corpus as MC

    tokens, stoi, _meta = oc_enc.build_char_vocab(
        oc_enc.VOCAB_PATH, extra_specials=oc_enc.OCEncoder.INSTRUCTION_SPECIALS)
    known = set(stoi)

    # 1. QA template constants: every non-special character in the generators
    qa_chars = []
    blobs = [MC.REFUSE, MC.ASK_MARK, MC.ANS_MARK]
    blobs += MC.NAMES + MC.PLACES + MC.ASK_TEMPLATES + MC.FIELD_TEMPLATES
    blobs += list(MC.CONT_TAIL)
    for b in blobs:
        for ch in b:
            if ch not in qa_chars:
                qa_chars.append(ch)
    qa_missing = [ch for ch in qa_chars if ch not in known]

    # 2. corpus census over the whole training region, weighted by frequency
    say("reading corpus 0..300 MB for the census ...")
    text = corpus_sample(0, 300)
    say("   %d chars" % len(text))
    unk = collections.Counter(ch for ch in text if ch not in known)
    total = len(text)
    total_unk = sum(unk.values())
    say("   coverage now %.4f | distinct unknown %d | unknown occurrences %d"
        % (1.0 - total_unk / total, len(unk), total_unk))

    chosen, cum = [], 0
    needed = 0
    for ch, n in unk.most_common():
        if 1.0 - (total_unk - cum) / total >= COVERAGE_TARGET:
            break
        needed += 1
        if not keep(ch):
            continue
        chosen.append(ch)
        cum += n
    say("   characters needed for %.3f coverage: %d (screenable ones skipped)"
        % (COVERAGE_TARGET, needed))
    extra = [ch for ch, _ in unk.most_common()[needed:needed + HEADROOM] if keep(ch)]
    say("   headroom of %d more: +%d characters" % (HEADROOM, len(extra)))

    # 3. fixed punctuation and the named text
    out = []
    for ch in qa_missing + chosen + extra + list(PUNCT) + list(EXTRA_TEXT):
        if ch not in known and ch not in out and keep(ch):
            out.append(ch)
    kept = set(out) | known
    cov_after = 1.0 - sum(n for ch, n in unk.items() if ch not in kept) / total
    say("\nQA-template missing characters: %d %r" % (len(qa_missing), "".join(qa_missing)))
    say("total to append: %d" % len(out))
    say("coverage after append (same sample): %.5f" % cov_after)
    say("眭 %s | 訾 %s | … %s"
        % ("眭" in out, "訾" in out, "…" in out))
    return out, cov_after


def main():
    if "--check" in sys.argv:
        import oc_enc
        enc = oc_enc.OCEncoder()
        want, _ = collect()
        missing = [c for c in want if c not in enc.stoi]
        say("\noc_enc.py VERDICT: %s" % ("PASS" if not missing else "MISSING %d" % len(missing)))
        return 0 if not missing else 1
    out, _ = collect()
    say("\n---- paste into oc_enc.py (CORPUS_APPEND) ----")
    line = "    CORPUS_APPEND = ("
    body = "".join(out)
    for i in range(0, len(body), 100):
        line += "\n        %r" % body[i:i + 100]
    line += "\n    )"
    say(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
