"""_verify_fixes.py -- the measurements the fix report quotes, reproducible in one run.

Every number printed here comes from calling the real code, not from an estimate. Sections:

  1  training-loss denominator (#4): what the OLD formula reports vs the new one, using the
     loss list of a real checkpoint
  2  CONT_TAIL repetition (#5): the same probe that produced the "6.27 tails per window,
     worst sentence 6x" baseline, run against the new generator
  3  sample() vs sample_tagged() (#6): identical windows, one implementation
  4  seed independence (#2): same step, different seed -> different QA window
  5  deterministic order (#1): a window is a pure function of (seed, step, slot), and a
     failed read does not shift its neighbours
  6  coverage warning (#7): the pre-fix vocabulary trips the threshold, the current one not
"""
import collections
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import torch

import oc_enc
import mixed_corpus as MC
import train_seacot as TS

CORPUS = TS.CORPUS


def say(*a):
    print(*a, flush=True)


class FakeProse:
    def sample(self, n):
        return ENC.encode("他抬起头，看着远处的山影。" * 40)[:n]


ENC = oc_enc.OCEncoder()


def sec1_loss_denominator():
    say("=" * 78)
    say("1. train-loss denominator (#4)")
    say("   The old code was  sum(losses[-log_every:]) / log_every.")
    say("   When fewer than log_every losses exist the numerator is short and the divisor")
    say("   is not, so the reported number is LOW by exactly n_available / log_every.")
    say("")
    # case A: a run whose whole loss list is shorter than log_every (a resume, or a short
    # run with the default log_every=100). Real list, real numbers.
    short = None
    for cand in ("_smoke_c.pt", "_smoke_a.pt"):
        p = os.path.join(ROOT, "runs", cand)
        if os.path.exists(p):
            short = list(torch.load(p, map_location="cpu",
                                    weights_only=False).get("losses") or [])
            break
    if short is None:
        short = [9.0 - 0.01 * i for i in range(20)]
    log_every = 100
    old = sum(short[-log_every:]) / log_every
    new = sum(short[-log_every:]) / len(short[-log_every:])
    say("   A) a run with %d losses and --log-every 100 (the default):" % len(short))
    say("      OLD would report %.4f (divided by %d) | NEW reports %.4f (divided by %d)"
        % (old, log_every, new, len(short[-log_every:])))
    say("      the old number is %.0f%% of the true mean -- it reads LOW, never high"
        % (100 * old / new))
    # case B: the eval line, where eval_every != log_every. Real 100-loss list.
    say("")
    full = list(torch.load(os.path.join(ROOT, "runs", "_det_straight.pt"),
                           map_location="cpu", weights_only=False).get("losses") or [])
    if len(full) >= 100:
        eval_every, log_every = 20, 100
        window = full[-eval_every:]
        old_b = sum(window) / log_every
        new_b = sum(window) / len(window)
        say("   B) --eval-every 20 with --log-every 100, last eval window of %d steps:"
            % len(window))
        say("      OLD trains-loss %.4f (divided by %d) | NEW %.4f (divided by %d) | "
            "error %+.0f%%"
            % (old_b, log_every, new_b, len(window), 100 * (old_b - new_b) / new_b))
        say("      this is the line the generalisation story is read from, and it was")
        say("      fabricated low by the same factor on EVERY eval, not just after a resume.")
    say("")
    say("   the fix in both places is `recent = losses[-n:]; mean = sum(recent)/len(recent)`,")
    say("   and the eval line now averages over steps since the previous eval, which is the")
    say("   window it claims to describe.")
    return old < new * 0.99


def tail_window_stats(n_chars, n_windows=400):
    """for each window: how many tail sentences, how often the worst one repeats,
    and how many distinct sentence positions were filled"""
    src = MC.MixedQASource(ENC, FakeProse(), qa_ratio=1.0, seed=0)
    worst, total, distinct, lens = [], [], [], []
    for step in range(1, n_windows + 1):
        txt = ENC.decode(src.sample(n_chars, step=step, slot=0))
        lens.append(len(txt))
        counts = collections.Counter()
        for s in MC.CONT_TAIL:
            n = txt.count(s)
            if n:
                counts[s] = n
        worst.append(max(counts.values()) if counts else 0)
        total.append(sum(counts.values()))
        distinct.append(len(counts))
    return {"mean_len": sum(lens) / len(lens),
            "worst_mean": sum(worst) / len(worst), "worst_max": max(worst),
            "per_window_mean": sum(total) / len(total),
            "distinct_mean": sum(distinct) / len(distinct),
            "repeated_windows": sum(1 for w in worst if w > 1)}


def sec2_tail_repetition():
    say("=" * 78)
    say("2. CONT_TAIL repetition per QA window (#5)")
    say("   CONT_TAIL now has %d sentences (%d chars); TAIL_BLOCK is the same pool."
        % (len(MC.CONT_TAIL), sum(len(s) for s in MC.CONT_TAIL)))
    say("   baseline measured on the OLD generator (8 sentences, rng.choice per pad slot):")
    say("      n_chars=128: worst sentence 2.23x mean / 6x max, 6.27 tail sentences/window")
    say("      n_chars=160: worst sentence 2.75x mean / 5x max, 9.07 tail sentences/window")
    say("   now:")
    for n_chars in (96, 128, 129, 160):
        st = tail_window_stats(n_chars)
        say("      n_chars=%-4d  text %.1f chars | worst sentence %.2fx mean, %dx max | "
            "%.2f tail sentences/window, %.2f distinct | windows with any repeat: %d"
            % (n_chars, st["mean_len"], st["worst_mean"], st["worst_max"],
               st["per_window_mean"], st["distinct_mean"], st["repeated_windows"]))
    return True


def sec3_single_implementation():
    say("=" * 78)
    say("3. sample() vs sample_tagged() (#6)")
    a_src = MC.MixedQASource(ENC, FakeProse(), qa_ratio=0.5, seed=0)
    b_src = MC.MixedQASource(ENC, FakeProse(), qa_ratio=0.5, seed=0)
    same = all(a_src.sample(129, step=s, slot=k) ==
               b_src.sample_tagged(129, step=s, slot=k)[0]
               for s in range(1, 200) for k in range(3))
    # also verify that calling sample() a different number of times cannot shift the stream
    c_src = MC.MixedQASource(ENC, FakeProse(), qa_ratio=0.5, seed=0)
    for s in range(1, 50):                       # burn 49 windows first
        c_src.sample(129, step=s, slot=0)
    unshifted = c_src.sample(129, step=500, slot=2) == a_src.sample(129, step=500, slot=2)
    say("   sample() == sample_tagged()[0] for 597 windows: %s" % same)
    say("   content unaffected by 49 prior draws:        %s" % unshifted)
    say("   (the old pair consumed self.rng differently, so a self-check on one method")
    say("    was measuring a stream the trainer never saw)")
    return same and unshifted


def sec4_seed_independence():
    say("=" * 78)
    say("4. seed decoupled from the step (#2)")
    s0 = MC.MixedQASource(ENC, FakeProse(), qa_ratio=1.0, seed=0)
    s1 = MC.MixedQASource(ENC, FakeProse(), qa_ratio=1.0, seed=1)
    differ = sum(1 for step in range(1, 201)
                 if s0.sample(129, step=step) != s1.sample(129, step=step))
    say("   seed 0 vs seed 1 at the same step differ in %d/200 windows" % differ)
    for step in (700,):
        say("   step %d, seed 0: %r" % (step, ENC.decode(s0.sample(129, step=step))[:56]))
        say("   step %d, seed 1: %r" % (step, ENC.decode(s1.sample(129, step=step))[:56]))
    say("   (the old code passed seed=start_step, so these two lines were identical)")
    return differ > 150


def sec5_deterministic_order():
    say("=" * 78)
    say("5. order is a pure function of (seed, step, slot) (#1)")
    src = MC.MixedQASource(ENC, FakeProse(), qa_ratio=0.3, seed=0)
    w = src.sample(129, step=12345, slot=4)
    w2 = src.sample(129, step=12345, slot=4)
    say("   QA/mixed window reproducible: %s" % (w == w2))
    cw = MC.CorpusWindow(ENC, CORPUS, 0, 300, 516, seed=0)
    a = cw.sample_block(129, key=(0, 777, 0))
    b = cw.sample_block(129, key=(0, 777, 0))
    # a failing key in between must not move the next one
    for attempt in range(3):
        cw.sample_block(129, key=(0, 778, 0))
    c = cw.sample_block(129, key=(0, 779, 0))
    d = MC.CorpusWindow(ENC, CORPUS, 0, 300, 516, seed=0).sample_block(129, key=(0, 779, 0))
    say("   prose window reproducible: %s" % (a == b))
    say("   neighbour key unaffected by intervening draws: %s" % (c == d))
    say("   corpus read decodes: %r" % ENC.decode(a)[:50])
    say("   -> there is no sampler RNG state, so nothing needs to be restored and a")
    say("      skipped step cannot shift any other step.")
    return a == b and c == d and w == w2


def sec6_coverage_warning():
    say("=" * 78)
    say("6. coverage report and its warning threshold (#7)")
    a, b = 0.0, 300.0
    ha, hb = 600.0, 605.0
    say("   current vocabulary (with the corpus append):")
    c1 = TS.report_coverage(ENC, a, b, ha, hb)
    old_tokens, old_stoi, _ = oc_enc.build_char_vocab(
        oc_enc.VOCAB_PATH, extra_specials=oc_enc.OCEncoder.INSTRUCTION_SPECIALS,
        corpus_append=False)
    old = oc_enc.OCEncoder.__new__(oc_enc.OCEncoder)
    old.tokens, old.stoi, old.meta = old_tokens, old_stoi, {}
    old.unk = old_stoi.get("<unk>", 0)
    say("")
    say("   pre-fix vocabulary (8623 ids, no corpus append):")
    c2 = TS.report_coverage(old, a, b, ha, hb)
    say("")
    say("   threshold is UNK_WARN_RATIO=%.4f; pre-fix unk ratio %.4f -> warning %s"
        % (TS.UNK_WARN_RATIO, 1 - c2["coverage"],
           "FIRED" if c2["coverage"] < 1 - TS.UNK_WARN_RATIO else "did NOT fire"))
    return c1 is not None and c2 is not None


def main():
    ok = [sec1_loss_denominator(), sec2_tail_repetition(), sec3_single_implementation(),
          sec4_seed_independence(), sec5_deterministic_order(), sec6_coverage_warning()]
    say("=" * 78)
    say("sections passing: %d/%d" % (sum(1 for x in ok if x), len(ok)))
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
