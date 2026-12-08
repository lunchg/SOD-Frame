"""_probe_pretrain_facts.py -- measure the facts the train_seacot / mixed_corpus fixes
are claimed to fix, BEFORE changing anything. Prints numbers only; edits nothing.

Measured here:
  1  are 眭 (U+772D), 訾 (U+8A3E), … (U+2026) in the vocabulary, and what does encode() do
  2  coverage of a 20 MB sample of the training range (the 99.55% / 921-unk claim)
  3  the top unknown characters, by frequency (this is what the append list is built from)
  4  CONT_TAIL repetition per QA window (the 6.36 claim)
  5  numpy PCG64 jump() support, which the step-deterministic sampler uses
"""
import io
import os
import sys
import collections

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
MB = 1_000_000


def say(*a):
    print(*a, flush=True)


def load_sample(path, start_mb, end_mb, step_mb=2.0):
    """spread reads across the range so the sample is not one contiguous page"""
    chunks = []
    off = int(start_mb * MB)
    end = int(end_mb * MB)
    size = os.path.getsize(path)
    end = min(end, size)
    with io.open(path, "rb") as fh:
        while off < end:
            fh.seek(off)
            raw = fh.read(int(step_mb * MB))
            if not raw:
                break
            chunks.append(raw.decode("utf-8", errors="ignore"))
            off += int(step_mb * MB)
    return "".join(chunks)


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab size %d" % len(enc))

    # ---- 1. the named characters
    say("\n-- 1. named characters --")
    for ch in ("眭", "訾", "…", "嵇", "郇"):
        say("   %r U+%04X in vocab: %-5s id %s"
            % (ch, ord(ch), ch in enc.stoi, enc.stoi.get(ch)))
    for s in ("眭主管", "訾老师"):
        ids = enc.encode(s)
        say("   encode(%r) -> %s" % (s, ids))

    # ---- 2/3. coverage and the unknown-character census
    say("\n-- 2. coverage of a sample of the training range --")
    text = load_sample(CORPUS, 0, 20)
    say("   sampled %d chars" % len(text))
    cov = enc.coverage([text])
    say("   coverage %.4f  unk %d / %d chars" % (cov["coverage"], cov["unk"], cov["chars"]))
    unk_chars = collections.Counter(ch for ch in text if ch not in enc.stoi)
    total_unk = sum(unk_chars.values())
    say("   distinct unknown characters: %d  (total unk occurrences %d)"
        % (len(unk_chars), total_unk))
    say("   top 20 unknown characters:")
    for ch, n in unk_chars.most_common(20):
        say("      U+%04X %r  %d" % (ord(ch), ch, n))
    # how many chars must be appended to reach 99.9% / 99.99%
    cum = 0
    hits = {}
    for i, (ch, n) in enumerate(unk_chars.most_common(), 1):
        cum += n
        for target in (0.999, 0.9999):
            if target not in hits and 1.0 - (total_unk - cum) / cov["chars"] >= target:
                hits[target] = i
    say("   chars needed for 99.9%% coverage: %s | for 99.99%%: %s"
        % (hits.get(0.999), hits.get(0.9999)))

    # ---- 4. CONT_TAIL repetition, exactly as the audit describes it
    say("\n-- 4. CONT_TAIL repetition per QA window (current data) --")
    import mixed_corpus as MC
    say("   CONT_TAIL has %d sentences, %d chars"
        % (len(MC.CONT_TAIL), sum(len(s) for s in MC.CONT_TAIL)))

    class FakeProse:
        def sample(self, n):
            return enc.encode("他抬起头，看着远处的山影。" * 40)[:n]

    for n_chars in (96, 128, 160):
        src = MC.MixedQASource(enc, FakeProse(), qa_ratio=1.0, seed=0)
        counts, lens = [], []
        for _ in range(300):
            ids = src.sample(n_chars)
            txt = enc.decode(ids)
            lens.append(len(txt))
            c = collections.Counter()
            for s in MC.CONT_TAIL:
                c[s] = txt.count(s)
            counts.append(max(c.values()))
            counts.append(sum(c.values()))
        maxes = counts[0::2]
        totals = counts[1::2]
        say("   n_chars=%-4d text len %.1f | worst-sentence occurrences per window: "
            "mean %.2f max %d | tail sentences per window %.2f"
            % (n_chars, sum(lens) / len(lens), sum(maxes) / len(maxes), max(maxes),
               sum(totals) / len(totals)))

    # ---- 5. numpy jump support
    say("\n-- 5. numpy PRNG jump support --")
    try:
        import numpy as np
        say("   numpy %s" % np.__version__)
        g = np.random.Generator(np.random.PCG64(1234))
        a = np.random.Generator(np.random.PCG64(1234).jumped(7)).random(3)
        b = np.random.Generator(np.random.PCG64(1234)).jumped(7).random(3)
        g2 = np.random.Generator(np.random.PCG64(1234))
        g2.advance(3)
        say("   jumped(7) reproducible: %s" % bool((a == b).all()))
        say("   advance() on a Generator: yes (%s)" % (g2.random() is not None))
        say("   pick from jumped stream: %r" % (np.random.Generator(
            np.random.PCG64(1234).jumped(7)).random(2),))
    except Exception as e:
        say("   numpy jump NOT usable: %s: %s" % (type(e).__name__, e))


if __name__ == "__main__":
    main()
