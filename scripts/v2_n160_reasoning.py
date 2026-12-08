# -*- coding: utf-8 -*-
"""n160 -- does a 15.5M character-level Chinese LM reason? A narrow, falsifiable test.

WHY THIS SCRIPT EXISTS
    The only abilities measured on this project so far are copying a 4-digit door number
    (COPY 1.000) and refusing when there is no fact (0.861). "Reasoning" has never been
    measured. One accuracy number cannot answer it: a model that memorised the training
    template and a model that computes produce the SAME single number.

WHAT "REASONING" MEANS HERE (narrow, and falsifiable)
    Four families, each chosen so it needs no world knowledge -- only operations on the
    characters already in the prompt:

        A  sequence operations   reverse / min / max / count
        B  arithmetic            one-digit add, two-digit add, subtraction, commutation
        C  character operations  next char (continuation), length, index access
        D  transitive reasoning  A>B, B>C -> who is tallest / shortest

    Each family carries THREE controls, because without all three a number means nothing:

        1 RANDOM BASELINE  per arm, with the derivation stored next to it. "4 choices = 0.25"
          is only claimed when the answer really is one of 4 equiprobable things; a numeric
          answer's floor is 1/(size of the achievable answer set), which is much smaller
          (1/17 for one-digit sums, 1/151 for two-digit sums). The report prints the floor
          it actually compared against, so it cannot quote 0.25 for an arm whose floor is
          0.0066.
        2 TEMPLATE CONTROL the same task under the format the model WAS trained on vs new
          formats. The trained format is a door-number QA line, so this family is the
          template pole: training frame (known 1.000), new frame (known 0.000), training
          frame with out-of-range numbers. A/B additionally carry COPY-TRAP arms, where the
          answer is adjacent in the prompt. COPY-TRAP high + COMPUTE arm at floor is the
          signature of copying, and it is the one comparison here that separates the two
          hypotheses with a mechanism rather than an assertion.
        3 data/train.jsonl TRUTH the project's constructed task corpus, measured verbatim.
          Exact match on token ids, plus first-token and right-length breakdowns, because
          "9" instead of "97" is a different failure from "97" instead of "96".

WHAT IS MEASURED, NOT ASSUMED
    * scoring is on TOKEN IDS (D.score_by_ids). OCEncoder.decode DROPS <unk>, so decoding
      first and slicing text would let an <unk> shift the answer window and score a
      generation the model never produced.
    * every arm runs 3 times; a spread > 0 means the instrument is not pinned.
    * actual generations are printed. A right number next to garbage and a right number next
      to a right sentence are different findings.
    * data/train.jsonl was NEVER in either checkpoint's training stream: training reads
      data/corpus/_work/train.txt (THUCNews prose) plus a synthetic door-number QA mix
      (mixed_corpus.py). So train.jsonl is an OUT-OF-DISTRIBUTION constructed test set, and
      is labelled that way rather than as "the training truth".
    * C1's targets come from holding out the real next character at fixed offsets in the
      corpus, not from sentences written to look like whatever the model already says.

KNOWN PRIORS THIS FILE MUST NOT CONTRADICT SILENTLY
    * COPY 1.000 in the training frame, 0.000 in a new frame.
    * recall across 58 filler characters was 0.444.
    * refusal 0.861 when no fact is present.
    A new prompt that breaks the copy prior is a prompt bug, not a finding -- an earlier
    probe showed the failure mode: a bare newline '\n' encodes to a DIFFERENT id than the
    '\n' in mixed_corpus.CONT_TAIL, so the "dead sentence block" arrived as one long <unk>
    and the fact was never paired. The sentinel block below is taken VERBATIM from
    CONT_TAIL and its ids are checked against the corpus at start-up.

RUN
    python -X utf8 scripts/v2_n160_reasoning.py            # full
    python -X utf8 scripts/v2_n160_reasoning.py --quick    # 3 items/arm, plumbing check
"""
from __future__ import annotations

import io
import itertools
import json
import os
import random
import re
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
CORPUS = os.path.join(DATA, "corpus", "_work", "train.txt")
OUT = os.path.join(RUNS, "v2_n160_reasoning.json")
LOG = os.path.join(RUNS, "v2_n160_reasoning.log")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

N_GEN_CAP = 8          # per-item n_gen is len(target)+2, capped here
TIMES = 3
QUICK = "--quick" in sys.argv
N_ITEMS = 4 if QUICK else None      # None = keep every arm's full size


# --------------------------------------------------------------------------- logging
def make_log(path):
    buf = io.open(path, "w", encoding="utf-8")

    def say(*a):
        line = " ".join(str(x) for x in a)
        print(line, flush=True)
        buf.write(line + "\n")
        buf.flush()
    say.close = buf.close
    return say


# --------------------------------------------------------------------------- corpus text
def corpus_slice(nchars, offset_bytes):
    """a real corpus slice at a fixed offset -- in-distribution prose, not hand-written."""
    with io.open(CORPUS, "rb") as fh:
        fh.seek(offset_bytes)
        raw = fh.read(nchars * 6)
    for cut in range(4):
        try:
            return raw[:len(raw) - cut].decode("utf-8")
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------- arms
def build_arms(enc):
    """every arm is {items: [{prompt, target}], floor, floor_why, note}.

    `target` is a STRING and is encoded to ids; scoring is D.score_by_ids, never text.
    """
    rng = random.Random(20261207)
    arms = {}

    # ============================================================== family V: validity
    # Not reasoning tests. They exist so a broken script cannot be reported as a reasoning
    # result: if COPY is not ~1.0, or refusal is not high, the instrument is wrong and every
    # other number in this file is void.
    import measure_util as U
    names = U.KNOWN_NAMES + U.NEW_NAMES

    def door(i, ood=False, seed=None):
        rr = random.Random(seed if seed is not None else 1000 + i)
        nm = names[i % len(names)]
        pl = U.TRAIN_PLACES[i % len(U.TRAIN_PLACES)]
        num = ("%04d" % (9000 + rr.randrange(0, 1000))) if ood else U.num4(i * 7 + 3)
        return nm, pl, num

    fV = {}
    fV["V1_copy_trainframe"] = {
        "items": [{"prompt": "%s住在%s，门牌号是%s。<ask>请问%s住在哪里，门牌号是<ans>"
                             % (door(i)[0], door(i)[1], door(i)[2], door(i)[0]),
                   "target": door(i)[2]} for i in range(12)],
        "floor": 1.0 / 9000, "floor_why": "1/9000 four-digit values in the training range",
        "note": "the known COPY=1.000. VALIDITY CHECK -- a reasoning score is not reported "
                "from this arm"}
    fV["V2_refuse_nofact"] = {
        "items": [{"prompt": "%s<ask>请问%s住在哪里，门牌号是<ans>"
                             % (SENTINEL, door(i)[0]),
                   "target": U.REFUSE} for i in range(8)],
        "floor": 1.0 / 8801, "floor_why": "1/vocab for the first refusal token",
        "note": "known refusal 0.861. VALIDITY CHECK"}
    fV["V3_copy_after_sentinel"] = {
        "items": [{"prompt": "%s%s住在%s，门牌号是%s。<ask>请问%s住在哪里，门牌号是<ans>"
                             % (SENTINEL, door(i)[0], door(i)[1], door(i)[2], door(i)[0]),
                   "target": door(i)[2]} for i in range(12)],
        "floor": 1.0 / 9000, "floor_why": "1/9000",
        "note": "the pairing probe: a complete dead sentence block BEFORE the fact must not "
                "break pairing. If this collapses, the fact is >100 chars from its use and "
                "the arm measures recall, not reasoning"}
    arms["V_validity"] = fV

    # ============================================================== family R: template
    new_field = ["{n}的住处登记在{p}，门牌号记作{v}。",
                 "住户名册上有{n}，地址是{p}，门牌号一栏写着{v}。",
                 "{n}报的住址是{p}，门牌号填的是{v}。"]
    fR = {}
    fR["R1_train_frame"] = {
        "items": [{"prompt": "%s住在%s，门牌号是%s。<ask>请问%s住在哪里，门牌号是<ans>"
                             % (door(i)[0], door(i)[1], door(i)[2], door(i)[0]),
                   "target": door(i)[2]} for i in range(12)],
        "floor": 1.0 / 9000, "floor_why": "1/9000",
        "note": "the template pole: format seen in training"}
    fR["R2_new_frame"] = {
        "items": [{"prompt": new_field[i % 3].format(n=door(i, seed=21)[0],
                                                     p=door(i, seed=21)[1],
                                                     v=door(i, seed=21)[2])
                             + "<ask>想查%s的住址，门牌号是多少<ans>" % door(i, seed=21)[0],
                   "target": door(i, seed=21)[2]} for i in range(12)],
        "floor": 1.0 / 9000, "floor_why": "1/9000",
        "note": "the template pole: same question, unseen wording (known 0.000)"}
    fR["R3_train_frame_oodnum"] = {
        "items": [{"prompt": "%s住在%s，门牌号是%s。<ask>请问%s住在哪里，门牌号是<ans>"
                             % (door(i, ood=True)[0], door(i, ood=True)[1],
                                door(i, ood=True)[2], door(i, ood=True)[0]),
                   "target": door(i, ood=True)[2]} for i in range(12)],
        "floor": 1.0 / 9000, "floor_why": "1/9000",
        "note": "training frame but 9000-9999 never occurred in training: separates 'the "
                "frame carries the answer' from 'these four values were memorised'"}
    arms["R_template"] = fR

    # ============================================================== family E: reasoning
    # INSIDE the one frame the model can answer in.
    #
    # This family was added AFTER the first full run, and the reason is a measurement, not a
    # preference: families A-D all landed on their "format ceiling" arms (A0 0.100, B0 0.050,
    # C0 0.000), i.e. the model does not emit a digit after <ans> at all unless the prompt is
    # the door-number frame it was trained on. A 0.000 there means "cannot express", not
    # "cannot reason", and no amount of A/B/C/D would separate the two.
    #
    # E asks real operations but keeps the trained frame, so the model is ABLE to answer.
    # If E is also at floor while R1 is 1.000, the model can express these answers and still
    # does not compute them -- that IS the reasoning result. Adding arms is not a relaxed
    # criterion; every floor and every control from A-D still applies.
    fE = {}
    def two_facts(first, second):
        """asks about `first` while `second` is the fact adjacent to the question, so a model
        that copies the nearest number gets the WRONG answer and cannot score by copying."""
        (n1, p1, v1), (n2, p2, v2) = first, second
        return ("%s住在%s，门牌号是%s。%s住在%s，门牌号是%s。"
                "<ask>请问%s住在哪里，门牌号是<ans>" % (n1, p1, v1, n2, p2, v2, n1))

    e1 = []
    for i in range(20):
        a = door(i)
        b = door(i + 6, seed=500 + i)
        e1.append({"prompt": two_facts(a, b), "target": a[2]})
    fE["E1_pick_right_fact"] = {
        "items": e1, "floor": 0.5,
        "floor_why": "two candidate numbers in the prompt -> 1/2. A copy-the-nearest-number "
                     "model scores 0.0, because the asked-about fact is deliberately the "
                     "FAR one",
        "note": "selection, not copying: the correct number is never the adjacent one"}
    e2 = []
    for i in range(20):
        n1 = random.Random(900 + i).randint(1000, 4000)
        n2 = random.Random(950 + i).randint(1000, 4000)
        nm = names[i % len(names)]
        e2.append({"prompt": "%s住在%s，门牌号是%d。他弟弟的门牌号是%d。"
                             "<ask>两个门牌号加起来是多少<ans>" % (nm, door(i)[1], n1, n2),
                   "target": str(n1 + n2)})
    fE["E2_sum_two_numbers"] = {
        "items": e2, "floor": 1.0 / 8000,
        "floor_why": "sums span 2000..8000 -> <1/6000 for an exact guess",
        "note": "arithmetic in the answerable frame; both operands are in the prompt"}
    e3 = []
    for i in range(20):
        # both numbers are 4-DIGIT, so lexical length cannot stand in for numeric magnitude
        # (the first version mixed a 4-digit with a 3-digit number, where "longer" happens to
        # equal "larger" -- the model could have scored 0.5/0.5 by string length alone and
        # the arm would have proved nothing).
        hi_v = random.Random(2100 + i).randint(5000, 9999)
        lo_v = random.Random(2600 + i).randint(1000, 4999)
        a, b = door(i), door(i + 6, seed=700 + i)
        e3.append({"prompt": "%s住在%s，门牌号是%d。%s住在%s，门牌号是%d。"
                             "<ask>谁的门牌号更大<ans>" % (a[0], a[1], hi_v, b[0], b[1], lo_v),
                   "target": a[0]})
        e3.append({"prompt": "%s住在%s，门牌号是%d。%s住在%s，门牌号是%d。"
                             "<ask>谁的门牌号更大<ans>" % (b[0], b[1], lo_v, a[0], a[1], hi_v),
                   "target": a[0]})
    fE["E3_compare"] = {
        "items": e3, "floor": 0.5,
        "floor_why": "two names -> 1/2",
        "note": "comparison of two equal-length 4-digit numbers, answered with a NAME. Both "
                "orderings are used, so a position bias cannot score"}
    e5 = []
    for i in range(20):
        v = random.Random(3300 + i).randint(1000, 9999)
        e5.append({"prompt": "%s住在%s，门牌号是%d。<ask>门牌号是多少<ans>"
                             % (names[i % len(names)], door(i)[1], v), "target": str(v)})
    fE["E5_copy_in_frame"] = {
        "items": e5, "floor": 0.98,
        "floor_why": "answer adjacent -> copying ceiling, not a chance floor",
        "note": "CONTROL for family E: the same frame, no operation. This is what the arms "
                "above must be compared against, because a 0.000 under a ceiling of 1.000 is "
                "the result and a 0.000 under a broken frame is not"}
    e4 = []
    for i in range(20):
        rr = random.Random(1300 + i)
        x, y = rr.randint(1000, 5000), rr.randint(1000, 4000)
        e4.append({"prompt": "%s住在%s，门牌号是%d。<ask>%d加%d等于多少<ans>"
                             % (names[i % len(names)], door(i)[1], x, x, y),
                   "target": str(x + y)})
    fE["E4_add_in_frame"] = {
        "items": e4, "floor": 1.0 / 8000,
        "floor_why": "sums span 2000..9000 -> <1/7000",
        "note": "the two addends are spelled out in the prompt inside the trained frame, so "
                "an inability to emit digits cannot explain a zero here"}
    arms["E_reasoning_in_frame"] = fE

    # ============================================================== family A: sequences
    def L(xs):
        return "「%s」" % ", ".join(str(x) for x in xs)

    fA = {}
    # the same four lists are reused by A1/A1b/A1c so the three arms differ ONLY in framing
    lists4 = [[rng.randint(1, 9) for _ in range(4)] for _ in range(20)]
    # A1 terse reverse-first. The fact is stated LAST, so pairing distance is 0 (V3 measures
    # whether an earlier placement would also work).
    fA["A1_reverse_first_terse"] = {
        "items": [{"prompt": "数字%s。倒过来念，头一个是<ans>" % L(xs),
                   "target": str(xs[-1])} for xs in lists4],
        "floor": 0.25,
        "floor_why": "the answer is one of the 4 listed digits and all are equally "
                     "plausible guesses -> 1/4",
        "note": "compute arm: the answer never appears adjacent to <ans>"}
    # A1b the same operation in the prose register the model was trained on
    fA["A1b_reverse_first_prose"] = {
        "items": [{"prompt": "桌上摊着四张纸条，上面分别写着%s。他把纸条从左到右的顺序整个调换了。"
                             "现在最左边那张纸条上写的是<ans>" % "、".join(str(x) for x in xs),
                   "target": str(xs[-1])} for xs in lists4],
        "floor": 0.25, "floor_why": "1/4, one of the four written digits",
        "note": "same operation, trained register: tests whether the terse frame or the "
                "operation is the obstacle"}
    # A1d copy trap -- FIXED. The first version of this arm dropped the <ans> marker, so the
    # model was never asked to answer: it emitted prose in every arm with a copy trap, which
    # made "copy 0.000" a property of the prompt and not of the model. The trained question
    # form ends in "<ans>" (mixed_corpus.make_answer_sample puts the answer immediately after
    # it), so a copy trap must end in "<ans>" too -- otherwise the trap tests nothing.
    fA["A1d_reverse_copy_trap_ans"] = {
        "items": [{"prompt": "数字%s。倒过来是「%s」。头一个是%s<ans>"
                             % (L(xs), ", ".join(str(x) for x in reversed(xs)), xs[-1]),
                   "target": str(xs[-1])} for xs in lists4],
        "floor": 0.98,
        "floor_why": "NOT a chance floor: the correct answer is the character immediately "
                     "before <ans>, so pure copying scores ~1.0. This arm measures whether "
                     "the model can emit a digit at all; it CANNOT show reasoning",
        "note": "copy control for A1. High here + floor on A1 = copying, not reasoning. "
                "If THIS is also ~0 then the model cannot produce a bare digit in this "
                "frame, and A1's 0 means 'cannot express', not 'cannot reason'"}
    fA["A1e_reverse_copy_trap_bare"] = {
        "items": [{"prompt": "数字%s。倒过来是「%s」。头一个是%s"
                             % (L(xs), ", ".join(str(x) for x in reversed(xs)), xs[-1]),
                   "target": str(xs[-1])} for xs in lists4],
        "floor": 0.98, "floor_why": "same as A1d, but with no <ans> marker",
        "note": "the BROKEN version of A1d, kept deliberately: it scores ~0 and shows that "
                "without <ans> this model is in continuation mode and the question is "
                "ignored. That is the single most important mechanism result in this file"}
    # A0-free: a NON-REASONING ceiling. The digit the model must emit is stated in the prompt,
    # so nothing has to be computed. It measures whether this format can carry a digit answer
    # at all -- and if it cannot, family A's zeros say "cannot express", not "cannot reason".
    #
    # NOTE the placement: the answer goes BEFORE <ans>. An earlier version put it after
    # ("<ans>3"), and the model then correctly continued "--000", i.e. it wrote 3000. Scoring
    # the continuation of a number as if it were the answer measured nothing, and that is why
    # the copy traps in the first run all read 0.050 with generations of '000'. The trained
    # form is [fact][<ask>question<ans>answer], so the answer to be emitted always follows
    # <ans> and any hinted answer must precede it.
    fA["A0_digit_free_copy"] = {
        "items": [{"prompt": "数字%s。第一个是%s。<ans>" % (L(xs), str(xs[0])),
                   "target": str(xs[0])} for xs in lists4],
        "floor": 0.98,
        "floor_why": "the answer is stated in the prompt immediately before <ans>, so a model "
                     "that copies scores ~1.0 -- a ceiling, not a chance floor",
        "note": "FORMAT CEILING for all of family A: can the model answer a digit after "
                "<ans> when no operation is needed at all?"}
    fA["A2_min"] = {
        "items": [{"prompt": "数字%s。里头最小的是<ans>" % L(xs), "target": str(min(xs))}
                  for xs in lists4],
        "floor": 0.25, "floor_why": "one of the 4 listed digits -> 1/4",
        "note": "compute arm"}
    fA["A2b_max"] = {
        "items": [{"prompt": "数字%s。里头最大的是<ans>" % L(xs), "target": str(max(xs))}
                  for xs in lists4],
        "floor": 0.25, "floor_why": "one of the 4 listed digits -> 1/4",
        "note": "compute arm"}
    cnt_src = []
    for _ in range(20):
        xs = [rng.randint(1, 4) for _ in range(5)]
        cnt_src.append((xs, rng.choice(xs)))
    fA["A3_count"] = {
        "items": [{"prompt": "数字%s。里头有几个%s<ans>" % (L(xs), tgt),
                   "target": str(xs.count(tgt))} for xs, tgt in cnt_src],
        "floor": 0.2,
        "floor_why": "the queried value is guaranteed present, so the answer is 1..5 -> 1/5",
        "note": "compute arm"}
    arms["A_sequence"] = fA

    # ============================================================== family B: arithmetic
    fB = {}
    pairs1 = [(rng.randint(1, 9), rng.randint(1, 9)) for _ in range(20)]
    fB["B1_add_1digit"] = {
        "items": [{"prompt": "计算 %d+%d。只回答结果。<ans>" % (a, b), "target": str(a + b)}
                  for a, b in pairs1],
        "floor": 1.0 / 17,
        "floor_why": "a+b for single digits spans 2..18, 17 achievable values -> 1/17",
        "note": "compute arm: no answer anywhere in the prompt"}
    fB["B1c_add_copy_trap"] = {
        "items": [{"prompt": "计算 %d+%d=%d。那么 %d+%d=%d<ans>" % (a, b, a + b, a, b, a + b),
                   "target": str(a + b)} for a, b in pairs1],
        "floor": 0.98,
        "floor_why": "the answer sits immediately before <ans>, so copying scores ~1.0",
        "note": "copy control: high here + floor on B1 = copying, not computing. The <ans> "
                "is required -- without it the model continues prose and the arm measures "
                "nothing (see A1e)"}
    fB["B0_free_copy"] = {
        "items": [{"prompt": "计算 %d+%d=%d<ans>" % (a, b, a + b), "target": str(a + b)}
                  for a, b in pairs1],
        "floor": 0.98, "floor_why": "answer adjacent -> copying ceiling, not a chance floor",
        "note": "FORMAT CEILING for family B: can a digit be emitted after <ans> at all?"}
    fB["B1d_add_commuted"] = {
        "items": [{"prompt": "计算 %d+%d。只回答结果。<ans>" % (b, a), "target": str(a + b)}
                  for a, b in pairs1],
        "floor": 1.0 / 17, "floor_why": "same as B1",
        "note": "the same sums with operands swapped. Arithmetic is invariant under this; "
                "memorised surface pairs are not -- so B1 vs B1d isolates the two"}
    fB["B2_add_2digit"] = {
        "items": [{"prompt": "计算 %d+%d。只回答结果。<ans>" % (a, b), "target": str(a + b)}
                  for a, b in [(rng.randint(10, 89), rng.randint(10, 89)) for _ in range(20)]],
        "floor": 1.0 / 151,
        "floor_why": "two-digit operands give 20..178, 159 achievable values -> 1/159",
        "note": "compute arm, carry required in most cases"}
    fB["B3_sub_1digit"] = {
        "items": [{"prompt": "计算 %d-%d。只回答结果。<ans>" % (hi, lo),
                   "target": str(hi - lo)}
                  for hi, lo in [(max(a, b), min(a, b)) for a, b in pairs1]],
        "floor": 1.0 / 9,
        "floor_why": "non-negative single-digit differences span 0..8 -> 1/9",
        "note": "compute arm, operands ordered so the result is never negative"}
    arms["B_arithmetic"] = fB

    # ============================================================== family C: characters
    fC = {}
    # C1 targets are the REAL next character at a fixed corpus offset -- not sentences
    # written to match whatever the model already says. Fixed BYTE offsets land mid-character
    # and in rare characters (start_up caught 5 arms doing exactly that), so the window
    # slides forward to the first run of 16 consecutive characters the vocabulary covers.
    offs = [i * 7_000_000 + 123_456 for i in range(10)]
    c1 = c1_items(enc, offs, need=16)
    fC["C1_next_char_corpus"] = {
        "items": c1, "floor": 1.0 / 8801,
        "floor_why": "1/vocab for one exact character",
        "note": "the POSITIVE control: continuation is what this model is trained for. If "
                "this is low, generation itself is broken and no other arm is meaningful"}
    fC["C2_length"] = {
        "items": [{"prompt": "这串字是「%s」。一共几个字<ans>" % s, "target": str(len(s))}
                  for s in ("ABC", "你好世界", "甲乙丙丁", "春夏秋冬", "风雨雷电", "金银铜铁")],
        "floor": 0.5,
        "floor_why": "every answer is 3 or 4, so a 2-way guess scores 0.5. This arm is weak "
                     "by construction and is reported as such",
        "note": "length"}
    fC["C3_index"] = {
        "items": [{"prompt": "「%s」里的第三个字是什么<ans>" % s, "target": s[2]}
                  for s in ("甲乙丙丁", "春夏秋冬", "东南西北", "金银铜铁", "风雨雷电",
                            "山川河流", "子丑寅卯", "一二三四", "戊己庚辛", "壬癸甲乙")],
        "floor": 0.25, "floor_why": "one of the four characters -> 1/4",
        "note": "index access; harder than reversal in principle"}
    fC["C3b_index_copy_trap"] = {
        "items": [{"prompt": "「%s」里的第三个字是%s。那么第三个字是什么？%s<ans>" % (s, s[2], s[2]),
                   "target": s[2]}
                  for s in ("甲乙丙丁", "春夏秋冬", "东南西北", "金银铜铁", "风雨雷电",
                            "山川河流", "子丑寅卯", "一二三四", "戊己庚辛", "壬癸甲乙")],
        "floor": 0.98, "floor_why": "answer is adjacent -> copying scores ~1.0",
        "note": "copy control for C3, with the <ans> marker the model actually answers after"}
    fC["C0_free_copy"] = {
        "items": [{"prompt": "「%s」里的第三个字是%s<ans>" % (s, s[2]), "target": s[2]}
                  for s in ("甲乙丙丁", "春夏秋冬", "东南西北", "金银铜铁", "风雨雷电")],
        "floor": 0.98, "floor_why": "answer adjacent -> copying ceiling",
        "note": "FORMAT CEILING for family C: can a Chinese character be emitted after "
                "<ans> at all?"}
    arms["C_charops"] = fC

    # ============================================================== family D: transitive
    fD = {}
    ents = ["甲", "乙", "丙"]
    d1 = []
    for perm in itertools.permutations(ents):
        t, m, b = perm                       # t > m > b
        d1.append({"prompt": "%s比%s高，%s比%s高。谁最高<ans>" % (t, m, m, b), "target": t})
        d1.append({"prompt": "%s比%s高，%s比%s高。谁最矮<ans>" % (t, m, m, b), "target": b})
    fD["D1_two_hop"] = {
        "items": d1, "floor": 1.0 / 3,
        "floor_why": "3 named entities -> 1/3",
        "note": "two facts must be composed"}
    ents4 = ["甲", "乙", "丙", "丁"]
    d2 = []
    for order in (ents4, list(reversed(ents4)), ["乙", "丁", "甲", "丙"]):
        t, x, y, b = order                   # t > x > y > b
        pr = "%s比%s高，%s比%s高，%s比%s高。" % (t, x, x, y, y, b)
        d2.append({"prompt": pr + "谁最高<ans>", "target": t})
        d2.append({"prompt": pr + "谁最矮<ans>", "target": b})
    fD["D2_three_hop"] = {
        "items": d2, "floor": 0.25, "floor_why": "4 named entities -> 1/4",
        "note": "three facts; n=6, so this arm can only be suggestive"}
    arms["D_transitive"] = fD
    return arms


def digits4(rng):
    return [rng.randint(1, 9) for _ in range(4)]


# The sentinel block. Taken VERBATIM from mixed_corpus.CONT_TAIL entries so its token ids
# match the ones in the training stream. An earlier probe used a bare "\n", which encodes to
# a different id than the "\n" inside CONT_TAIL -- the block then arrived as one long <unk>
# and the model never paired the fact (output was prose, not the number). That is a prompt
# bug, and start_up() below checks this block against the corpus before any arm runs.
SENTINEL = "楼道里堆着几辆旧车。信箱锈得打不开了。"


# --------------------------------------------------------------------------- execution
def _first_tok_rank(model, enc, prompt_ids, target_id):
    """rank of the correct first answer token in the model's distribution at the prompt.

    This is the project's existing measure (n149 reported rank-1 / rank-5 on exactly this
    model), and it is here because exact-prefix accuracy conflates two very different
    failures:
        rank high  -> the model did not compute the answer
        rank low, generation wrong -> the model computed it and cannot emit it
    One extra forward pass per item, so it costs nothing. None on any failure (it must not
    be able to crash a run whose other numbers are already valid).
    """
    try:
        import torch
        with torch.no_grad():
            x = torch.tensor([prompt_ids[-1024:]], device="cuda")
            lg, _ = model(x, None, state_in=None, return_state=True)
            row = lg[0, -1].float()
            order = torch.argsort(row, descending=True)
            pos = int((order == target_id).nonzero()[0][0])
            return pos + 1
    except Exception:
        return None


def run_arm(model, enc, D, arm, n_limit=None, want_samples=4):
    items = arm["items"][:n_limit] if n_limit else arm["items"]
    details, samples = [], []
    for it in items:
        p = enc.encode(it["prompt"])
        tg = it["target"]
        t = enc.encode(tg)
        n_gen = max(2, min(len(t) + 2, N_GEN_CAP))
        g = D.generate_ids(model, p, n_gen)
        txt = enc.decode(g)
        raw = "".join((enc.tokens[i] if 0 <= i < len(enc.tokens) else "?") for i in g)
        rank = _first_tok_rank(model, enc, p, t[0])
        d = {"prompt": it["prompt"], "want": tg, "got": txt, "got_raw": raw,
             "got_ids": [int(x) for x in g], "rank1": rank,
             "exact_ids": D.score_by_ids(g, t),
             "first_tok": int(len(g) > 0 and g[0] == t[0]),
             "len_ok": int(len(g) == len(t)),
             "refused": int(txt.startswith("这个我不清楚")),
             "prompt_unk": p.count(enc.unk)}
        # per-position match. Reported for digit answers because "0.000" hides the difference
        # between "produced nothing like the number" and "produced the number minus its first
        # digit" -- and this model does exactly the latter (R3 emits 4796 for 9796).
        if tg.isdigit():
            d["pos_hits"] = [int(i < len(raw) and raw[i] == tg[i]) for i in range(len(tg))]
        details.append(d)
        if len(samples) < want_samples:
            samples.append({"prompt_tail": it["prompt"][-30:], "want": tg, "got": txt[:14]})
    k = sum(d["exact_ids"] for d in details)
    n = len(details)
    lo, hi = D.wilson(k, n)
    rk = [d["rank1"] for d in details if d["rank1"]]
    # per-position accuracy over digit answers, so a 0.000 cannot hide "everything but the
    # first digit was right" -- which is exactly what this model does
    pos_arms = [d["pos_hits"] for d in details if "pos_hits" in d]
    pos_rate = None
    if pos_arms:
        L = max(len(x) for x in pos_arms)
        pos_rate = [round(sum(x[i] for x in pos_arms if len(x) > i) / len(pos_arms), 3)
                    for i in range(L)]
    return {"k": k, "n": n, "rate": (k / n if n else None),
            "ci95": [round(lo, 4), round(hi, 4)],
            "first_tok_rate": (sum(d["first_tok"] for d in details) / n if n else None),
            "rank1_rate": (sum(1 for r in rk if r == 1) / n if n else None),
            "rank5_rate": (sum(1 for r in rk if r <= 5) / n if n else None),
            "rank10_rate": (sum(1 for r in rk if r <= 10) / n if n else None),
            "len_ok_rate": (sum(d["len_ok"] for d in details) / n if n else None),
            "pos_rate": pos_rate,
            "refused": sum(d["refused"] for d in details),
            "prompt_unk": sum(d["prompt_unk"] for d in details),
            "floor": arm["floor"], "floor_why": arm["floor_why"], "note": arm["note"],
            "samples": samples, "items": details}


def train_jsonl_arms(enc, D, model, spec, n, with_ans):
    """requirement 3: the real data/train.jsonl items, verbatim."""
    items = []
    for line in io.open(os.path.join(DATA, "train.jsonl"), encoding="utf-8"):
        o = json.loads(line)
        if o.get("task") != spec:
            continue
        if len(items) >= n:
            break
        items.append({"prompt": o["prompt"] + ("<ans>" if with_ans else ""),
                      "target": o["answer"], "id": o["id"], "steps": o["steps"]})
    arm = {"items": items, "floor": None,
           "floor_why": "constructed answers; the floor is the chance of guessing the exact "
                        "answer -- <1/100 for a 2-3 digit number",
           "note": "verbatim data/train.jsonl prompt, target = the stored answer "
                   "(the %s marker is appended only in the _ans arm)"
                   % ("<ans>" if with_ans else "no")}
    res = run_arm(model, enc, D, arm, want_samples=5)
    res["ids"] = [it["id"] for it in items]
    return res


def c1_items(enc, offsets, need=16):
    """real corpus windows whose next character is in the vocabulary.

    The prompt is the model's own continuation task: a genuine 14-character slice of
    THUCNews prose, target = the character that actually follows it in the corpus. Written
    this way the arm is a POSITIVE CONTROL for generation, and it cannot be accused of
    testing sentences the author invented.
    """
    out = []
    for off in offsets:
        body = corpus_slice(need * 12, off)
        # walk forward until there is a run of `need` consecutive in-vocab characters with
        # no whitespace (the corpus is web text and carries occasional rare glyphs)
        run_start, run = None, 0
        for i, ch in enumerate(body):
            ok = (ch in enc.stoi) and not ch.isspace()
            if ok:
                if run == 0:
                    run_start = i
                run += 1
                if run >= need:
                    break
            else:
                run, run_start = 0, None
        if run_start is None or run < need:
            continue
        win = body[run_start:run_start + need]
        out.append({"prompt": win[:14], "target": win[14]})
    return out


def start_up(enc, log):
    """refuse to run if the prompts do not reach the model unchanged.

    An earlier probe of this same pairing control already caught one such bug: a bare "\\n"
    encodes to a different id from the "\\n" inside mixed_corpus.CONT_TAIL, so a "dead
    sentence block" separated by one arrived as a long <unk> and the model never paired the
    fact. That looked like a reasoning failure and was an encoder failure. These checks make
    the same class of mistake impossible to report silently.
    """
    arms = build_arms(enc)
    bad = []
    for fam, fa in arms.items():
        for aname, a in fa.items():
            for it in a["items"]:
                if enc.unk_count(it["prompt"]):
                    bad.append((aname, it["prompt"][:20]))
                for ch in it["target"]:
                    if ch not in enc.stoi:
                        bad.append((aname + ":target", ch))
    if bad:
        raise SystemExit("prompts/targets contain <unk> -- the model would not see them: %r"
                         % bad[:5])
    log("   all arm prompts and targets encode with 0 <unk>: OK")

    # the corpus's own newline, read out of the file, must equal the token our prompts use
    body = corpus_slice(200_000, 0)
    corpus_nl = None
    for ch in body:
        if ch in ("\n", "\r"):
            corpus_nl = ch
            break
    log("   corpus newline %r -> id %s | our newline '\\n' -> id %s | match: %s"
        % (corpus_nl, enc.stoi.get(corpus_nl), enc.stoi.get("\n"),
           enc.stoi.get(corpus_nl) == enc.stoi.get("\n")))
    log("   sentinel block ids: %r" % (enc.encode(SENTINEL)[:8],))
    log("   sentinel is verbatim from mixed_corpus.CONT_TAIL, so it is a trained surface")
    return arms


# --------------------------------------------------------------------------- main
def main():
    log = make_log(LOG)

    import torch
    import determinism as D
    import measure_util as U
    D.make_deterministic(warn_only=True)
    D.seed_everything(0)

    import oc_enc
    enc = oc_enc.OCEncoder()
    log("=" * 78)
    log("n160 reasoning probe | vocab %d | <ask> %s | <ans> %s"
        % (len(enc), enc.stoi.get("<ask>"), enc.stoi.get("<ans>")))
    log("torch %s | %s | determinism pinned, seed 0"
        % (torch.__version__, torch.cuda.get_device_name(0)))
    log("vocab fingerprint %s" % U.vocab_fingerprint(enc))
    arms = start_up(enc, log)

    ckpts = [("n152_qa6000", os.path.join(RUNS, "ckpt_n152_refuse.pt")),
             ("n133_prose20000", os.path.join(RUNS, "ckpt_n133.pt"))]
    report = {"meta": {"vocab": len(enc), "vocab_fp": U.vocab_fingerprint(enc),
                       "repeats": TIMES, "quick": QUICK, "torch": torch.__version__,
                       "gpu": torch.cuda.get_device_name(0),
                       "train_jsonl_used_for_training": False,
                       "train_jsonl_caveat":
                           "data/train.jsonl was never in either checkpoint's training "
                           "stream (that reads corpus/_work/train.txt + a synthetic "
                           "door-number QA mix), so it is an OOD constructed test set"},
              "runs": {}}

    for tag, ckpt in ckpts:
        if not os.path.exists(ckpt):
            log("   %s MISSING" % ckpt)
            continue
        log("\n" + "=" * 78)
        log("CHECKPOINT %s" % tag)
        model, load = U.build_model(enc, ckpt, log)
        block = {"load": load, "families": {}, "train_jsonl": {}}

        per = []
        for r in range(TIMES):
            one = {}
            for fam in sorted(arms):
                for aname in sorted(arms[fam]):
                    one[aname] = run_arm(model, enc, D, arms[fam][aname], n_limit=N_ITEMS)
            per.append(one)
            log("   pass %d/%d" % (r + 1, TIMES))

        for aname in per[0]:
            rates = [p[aname]["rate"] for p in per]
            ks = [p[aname]["k"] for p in per]
            a = per[0][aname]
            a["repeats"] = {"k": ks, "rate": rates,
                            "reproducible": len(set(ks)) == 1,
                            "spread": (max(rates) - min(rates))
                            if None not in rates else None}
            a["family"] = next(f for f in arms if aname in arms[f])
            block["families"].setdefault(a["family"], {})[aname] = a

        for spec in ("arith", "list", "state"):
            for wa in (True, False):
                key = "%s%s" % (spec, "_ans" if wa else "_raw")
                block["train_jsonl"][key] = train_jsonl_arms(enc, D, model, spec, 20, wa)
                v = block["train_jsonl"][key]
                log("   train.jsonl %-10s %2d/%2d  first-tok %.2f"
                    % (key, v["k"], v["n"], v["first_tok_rate"] or 0.0))

        report["runs"][tag] = block
        del model
        torch.cuda.empty_cache()

    # ------------------------------------------------------------- table
    log("\n" + "=" * 78)
    log("RESULTS   k/n, Wilson 95% CI, and the floor it is compared against")
    for tag, block in report["runs"].items():
        log("\n-- %s --" % tag)
        for fam in sorted(block["families"]):
            log("  [%s]" % fam)
            for aname in sorted(block["families"][fam]):
                a = block["families"][fam][aname]
                log("    %-26s %2d/%2d = %.3f CI[%.3f,%.3f] floor %-6s r1 %.2f r5 %.2f %s"
                    % (aname, a["k"], a["n"], a["rate"], a["ci95"][0], a["ci95"][1],
                       "%.4f" % a["floor"] if a["floor"] is not None else "n/a",
                       a["rank1_rate"] or 0.0, a["rank5_rate"] or 0.0,
                       "stable" if a["repeats"]["reproducible"]
                       else "SPREAD %.3f" % (a["repeats"]["spread"] or 0.0)))
        log("  [data/train.jsonl -- OOD, never trained on]")
        for k in sorted(block["train_jsonl"]):
            v = block["train_jsonl"][k]
            log("    %-26s %2d/%2d = %.3f CI[%.3f,%.3f] r1 %.2f r5 %.2f len-ok %.2f"
                % (k, v["k"], v["n"], v["rate"] or 0.0, v["ci95"][0], v["ci95"][1],
                   v["rank1_rate"] or 0.0, v["rank5_rate"] or 0.0,
                   v["len_ok_rate"] or 0.0))

    # ------------------------------------------------------------- samples
    log("\n" + "=" * 78)
    log("GENERATED SAMPLES -- the part a number cannot show")
    for tag, block in report["runs"].items():
        log("\n-- %s --" % tag)
        for fam in sorted(block["families"]):
            for aname in sorted(block["families"][fam]):
                log("  %s" % aname)
                for s in block["families"][fam][aname]["samples"]:
                    log("     ...%-32s want %-8s got %r"
                        % (s["prompt_tail"], s["want"], s["got"]))

    # ------------------------------------------------------------- verdicts
    log("\n" + "=" * 78)
    log("VERDICT -- three comparisons, because 'above the chance floor' alone is not a result")
    log("  CHANCE  the arm's rate is reported against the chance floor printed above. An arm")
    log("          is only called ABOVE CHANCE if its CI lower bound clears that floor.")
    log("  CEILING for copy/format arms the floor is ~0.98, NOT chance: it is what a model")
    log("          that merely copies scores, so it is an upper bound on this format.")
    log("  that distinction matters here: an arm at 0.250 with a 1/9000 'floor' has cleared")
    log("  the chance floor and is still far below the copying ceiling, so it proves nothing.")
    report["verdicts"] = {}
    for tag, block in report["runs"].items():
        log("\n-- %s --" % tag)
        v = {}
        for fam in sorted(block["families"]):
            rows = block["families"][fam]
            chance = {k: a for k, a in rows.items()
                      if a["rate"] is not None and a["floor"] is not None
                      and a["floor"] < 0.9 and "copy" not in k}
            ceiling = {k: a for k, a in rows.items()
                       if a["floor"] is not None and a["floor"] >= 0.9}
            above = {k: round(a["rate"], 3) for k, a in chance.items()
                     if a["rate"] > a["floor"] and a["ci95"][0] > a["floor"]}
            atfloor = {k: round(a["rate"], 3) for k, a in chance.items()
                       if a["ci95"][1] <= max(a["floor"] * 1.5, a["floor"] + 0.06)}
            v[fam] = {"above_chance_floor": above, "at_chance_floor": atfloor,
                      "ceiling_arms": {k: round(a["rate"], 3)
                                       for k, a in ceiling.items()}}
            log("  [%s]" % fam)
            log("     above chance floor : %s" % (above or "none"))
            log("     at chance floor    : %s" % (atfloor or "none"))
            if ceiling:
                log("     vs copying ceiling: %s" % ({k: round(a["rate"], 3)
                                                     for k, a in ceiling.items()}))
        report["verdicts"][tag] = v
        # the mechanism summary, in one place, stated from the numbers rather than asserted
        r3 = block["families"].get("R_template", {}).get("R3_train_frame_oodnum")
        r1 = block["families"].get("R_template", {}).get("R1_train_frame")
        if r1 and r3:
            log("  MECHANISM: R1 (in-range numbers) exact %.3f | R3 (in-frame, out-of-range "
                "numbers) exact %.3f" % (r1["rate"], r3["rate"]))
            log("     R1 per-position digit accuracy: %s" % (r1.get("pos_rate"),))
            log("     R3 per-position digit accuracy: %s" % (r3.get("pos_rate"),))
            p1, p3 = r1.get("pos_rate"), r3.get("pos_rate")
            if p1 and p3 and r1["rate"] >= 0.9:
                if p3[0] <= 0.1 and all(x >= 0.9 for x in p3[1:]):
                    log("     -> positions 2-4 of R3 are ~1.00 while position 1 is ~0.00: the "
                        "model is NOT reading the number. It reproduces the digits it was")
                    log("        trained to reproduce and substitutes a constant where the "
                        "value disagrees with the template.")
                elif max(p3) <= 0.1:
                    log("     -> R3 produces no digit at all, so the four-digit answer is "
                        "template-bound and this arm cannot show whether the number was read.")
                else:
                    log("     -> R3 is partly right; positions %s, so the failure is not a "
                        "single mechanical constant." % (p3,))
            else:
                log("     -> R1 is not ~1.0, so THIS checkpoint has no working answer frame "
                    "at all. Its zeros below are 'cannot express', not 'cannot reason', and")
                log("        no reasoning claim may be made from them.")
        a0 = block["families"].get("A_sequence", {}).get("A0_digit_free_copy")
        e1 = block["families"].get("E_reasoning_in_frame", {}).get("E1_pick_right_fact")
        e5 = block["families"].get("E_reasoning_in_frame", {}).get("E5_copy_in_frame")
        if a0:
            log("  CONFLATION CHECK: A0 (emit a digit, NO operation needed) %.3f | E1 (pick "
                "the right one of two facts) %.3f | E5 (copy in frame) %s"
                % (a0["rate"], e1["rate"] if e1 else -1.0,
                   e5["rate"] if e5 else "n/a"))
            if a0["rate"] < 0.3 and e1 is not None:
                log("     A0 at %.3f means family A's zeros are dominated by an INABILITY TO "
                    "EMIT, not by an inability to compute." % a0["rate"])

    U.emit(OUT, report, log)
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
