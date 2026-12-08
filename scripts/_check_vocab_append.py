"""check that the vocabulary appends keep every existing id where it was.

Two things must hold before any training run uses the new tokens:

  1  APPEND-ONLY     every existing id keeps its value, so a checkpoint trained on the old
                     vocabulary is still meaningful token-for-token. The only difference
                     should be extra rows at the END.
  2  NESTED SUFFIX   the vocabularies form a chain where each stage adds only a suffix:
                         V0  base            no markers, no corpus characters
                         V1  +markers        <ask>/<ans>            (8,623 ids)
                         V2  +corpus         178 CJK characters     (8,801 ids, current)

If either fails, adding tokens would silently invalidate the checkpoints this project
already has, and every comparison across them would be measuring a broken vocabulary
instead of a model.

The check itself is the monotonically-strongest one available: for each stage, compare
token-by-token against the previous stage.
"""
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def say(*a):
    print(*a, flush=True)


def stage_vocab(with_markers, with_corpus):
    """build one rung of the ladder by switching the two appends independently"""
    import oc_enc
    markers = oc_enc.OCEncoder.INSTRUCTION_SPECIALS if with_markers else ()
    tokens, stoi, meta = oc_enc.build_char_vocab(
        oc_enc.VOCAB_PATH, extra_specials=markers, corpus_append=with_corpus)
    return tokens, stoi, meta


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()                    # V2, what training uses

    v0_tokens, v0_stoi, _ = stage_vocab(False, False)
    v1_tokens, v1_stoi, _ = stage_vocab(True, False)
    v2_tokens, _, v2_meta = stage_vocab(True, True)

    say("V0 base            %5d ids" % len(v0_tokens))
    say("V1 +ask/ans        %5d ids  (+%d)" % (len(v1_tokens), len(v1_tokens) - len(v0_tokens)))
    say("V2 +corpus chars   %5d ids  (+%d)   <- OCEncoder / training"
        % (len(v2_tokens), len(v2_tokens) - len(v1_tokens)))
    say("corpus characters actually new: %s"
        % v2_meta.get("corpus_chars_added"))
    say("training encoder size: %d (must equal V2)" % len(enc))

    failures = []

    # 1. append-only, rung by rung
    for name, older, newer in (("V1 vs V0", v0_tokens, v1_tokens),
                               ("V2 vs V1", v1_tokens, v2_tokens),
                               ("V2 vs V0", v0_tokens, v2_tokens)):
        n = len(older)
        bad = [(i, older[i], newer[i]) for i in range(n) if newer[i] != older[i]]
        say("%s: ids whose token changed: %d %s"
            % (name, len(bad), ("e.g. %r" % bad[:3]) if bad else ""))
        if bad:
            failures.append("%s changed %d existing ids" % (name, len(bad)))

    # the authoritative line the audit asks for, printed with the literal wording
    n_old = len(v1_tokens)
    mismatches = [(i, v1_tokens[i], enc.tokens[i])
                  for i in range(n_old) if enc.tokens[i] != v1_tokens[i]]
    say("ids whose token changed: %d %s"
        % (len(mismatches), ("e.g. %r" % mismatches[:3]) if mismatches else ""))
    if mismatches:
        failures.append("OCEncoder changed %d ids that V1 owned" % len(mismatches))

    # 2. the new tokens are at the END, at fresh ids
    ask_id = enc.stoi.get("<ask>")
    ans_id = enc.stoi.get("<ans>")
    say("\n<ask> id %s | <ans> id %s | both in the V1 suffix region: %s"
        % (ask_id, ans_id,
           (ask_id is not None and ans_id is not None
            and ask_id >= len(v0_tokens) and ans_id >= len(v0_tokens))))
    if not (ask_id is not None and ans_id is not None
            and ask_id >= len(v0_tokens) and ans_id >= len(v0_tokens)):
        failures.append("the markers are not in the appended suffix")

    # 3. the three named characters, which is the whole point of the corpus append
    say("\ncharacters the audit named:")
    for ch in ("眭", "訾", "…"):
        i = enc.stoi.get(ch)
        say("   %r U+%04X -> id %s  %s"
            % (ch, ord(ch), i,
               "OK" if i is not None and i >= n_old else "MISSING or below the V1 boundary"))
        if i is None or i < n_old:
            failures.append("%r did not land in the V2 suffix" % ch)

    # 4. round trip through the encoder
    probe = "abc<ask>问<ans>1234。眭主管訾老师…"
    ids = enc.encode(probe)
    back = enc.decode(ids)
    say("\nround trip: %r -> %d ids -> %r  %s"
        % (probe, len(ids), back, "OK" if back == probe else "BROKEN"))
    if back != probe:
        failures.append("round trip is broken")

    # 5. the two names must now differ in their first id -- that was the actual bug
    a = enc.encode("眭主管")
    b = enc.encode("訾老师")
    say("encode('眭主管') -> %s" % a)
    say("encode('訾老师') -> %s" % b)
    say("distinct first token: %s (was False: both were <unk>=0)"
        % (a[0] != b[0]))
    if a[0] == b[0]:
        failures.append("the two names still share their first id")
    if a[0] == enc.unk or b[0] == enc.unk:
        failures.append("a name still starts with <unk>")

    # 6. old checkpoints still load with migrated rows
    say("\nold checkpoint compatibility:")
    for name in ("ckpt_n121_trained.pt", "ckpt_n133.pt", "ckpt_n148_qa10.pt", "_t.pt"):
        path = os.path.join(ROOT, "runs", name)
        if not os.path.exists(path):
            say("   %-24s missing" % name)
            continue
        blob = torch.load(path, map_location="cpu", weights_only=False)
        sd = blob["model"]
        emb_old = sd["emb.weight"].shape[0]
        say("   %-24s emb rows %5d  (V2 has %d; %d new rows at init)"
            % (name, emb_old, len(enc), max(0, len(enc) - emb_old)))

    say("\n== reading ==")
    if failures:
        for f in failures:
            say("   FAIL: %s" % f)
        say("   The vocabulary rule is violated. Do not proceed.")
        return 1
    say("   PASS: appends are suffix-only, ids preserved, round trip exact,")
    say("   and 眭/訾/… now have their own ids at the end of the table.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
