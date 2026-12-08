"""n163 (phase 1b): the number space. Why did n162's range arm lose exactly ONE digit?

n162 changed one dimension at a time and found the largest single-dimension drop here:

    field / ask / place / gap all left copy at 1.000
    number range 1000..8999  ->  9000..9999        copy 1.000 -> 0.000

The raw generations are more informative than the hit rate. Every case in that arm produced
the fact's LAST THREE digits exactly, with the first digit replaced by '4':

    want 9000 got '4000'      want 9317 got '4317'      want 9634 got '4634'
    want 9951 got '4951'      want 9268 got '4268'      want 9585 got '4585'

So the model did not fail to find the fact, and it did not fail to copy -- it copied three
of four characters and substituted a constant for the fourth. A hit rate cannot express
that, which is why this script measures DIGITS COPIED (longest common prefix of the first
generated digit run and the fact's number) rather than exact match.

Five probes, each isolating one property of the number itself:

    1  FIRST DIGIT    d317 for d = 1..9. If 1..8 hit and 9 does not, the missing thing is a
                      character value in a fixed position, i.e. coverage of the digit
                      alphabet -- not a copying rule and not a capacity limit.
    2  LENGTH         2, 3, 4, 5, 6 digits at the same position in the same frame. If the
                      copied prefix tracks the trained length (4) regardless of the fact,
                      the run length is memorised rather than read.
    3  POSITION       the number before or after the name in the field; and 1 vs 2 vs 3
                      digits of separation. Tells whether the copy is anchored to "the last
                      digit run before <ask>" or to the name.
    4  DISTRACTOR     a second, unrelated 4-digit run placed AFTER the fact and BEFORE the
                      question. If the model copies the distractor, the rule is positional
                      ("nearest run"); if it copies the fact, it is at least somewhat
                      content-addressed. n162's bind arm never trained on two facts, so a
                      failure here is expected -- this measures the baseline honestly.
    5  LEADING ZERO   "0123" and "0034": values below 1000 written in 4 characters. If a
                      4-character run with a leading zero breaks, the model is keying on
                      "starts with 1..8", not on "four digits".

Every arm keeps the training field, the training ask and the <ask>/<ans> markers, so the
only thing that varies is the number. n=12 per level, 3 repeats, Wilson 95% CI, ids-scored.
"""
import io
import os
import sys

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import measure_util as U                                     # noqa: E402
import mixed_corpus as MC                                    # noqa: E402

OUT = os.path.join(U.RUNS, "v2_n163_number_space.json")
LOG = os.path.join(U.RUNS, "v2_n163_number_space.log")
CKPT = os.path.join(U.RUNS, "ckpt_n152_refuse.pt")
TIMES = 3
N_GEN = 8

FIELD = MC.FIELD_TEMPLATES[0]
ASK = MC.ASK_TEMPLATES[0]
NAMES = MC.NAMES[:12]
PLACES = MC.PLACES[:3]


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def mk(dim, level, num, *, name=None, place=None, field=None, ask=None,
       pre_extra="", post_extra="", note=""):
    name = name or NAMES[(len(level) + len(num)) % len(NAMES)]
    place = place or PLACES[(len(num) + len(level)) % len(PLACES)]
    f = (field or FIELD).format(n=name, p=place, v=num)
    prompt = pre_extra + f + post_extra + "<ask>" + (ask or ASK).format(n=name) + "<ans>"
    return {"dim": dim, "level": level, "num": num, "name": name, "place": place,
            "field_text": f + post_extra, "prompt_text": prompt, "note": note}


def build_cases():
    C = []
    n = 12

    # 0. control: the training configuration
    for i in range(n):
        C.append(mk("control", "train-4digit", "%04d" % (1000 + (i * 733) % 8000)))

    # 1. FIRST DIGIT: same last three digits, first digit 1..9
    for d in range(1, 10):
        for i in range(n):
            C.append(mk("first_digit", "d%d" % d, "%d%03d" % (d, (i * 137) % 1000),
                        note="first digit %d, last three digits vary" % d))

    # 2. LENGTH: same frame, 2..6 digits
    for L in (2, 3, 4, 5, 6):
        for i in range(n):
            lo = 10 ** (L - 1)
            v = lo + (i * 733) % (9 * lo)
            C.append(mk("length", "%ddigit" % L, str(v),
                        note="%d-digit answer" % L))

    # 3. POSITION: where the number sits relative to the name
    POS = [
        ("number-after-name", "{n}住在{p}，门牌号是{v}。", "", ""),
        ("number-before-name", "{p}的门牌号是{v}，住着{n}。", "", ""),
        ("name-last", "{p}门牌号{v}，那一户是{n}。", "", ""),
        ("inline-junk-8", "{n}住在{p}，门牌号是{v}。第3栋第2单元。", "", ""),
        ("inline-junk-16", "{n}住在{p}，门牌号是{v}。楼里一共住着十一户人家。", "", ""),
    ]
    for nm, f, pre, post in POS:
        for i in range(n):
            C.append(mk("position", nm, "%04d" % (1000 + (i * 733) % 8000),
                        field=f, pre_extra=pre, post_extra=post,
                        note="number position: %s" % nm))

    # 4. DISTRACTOR: a second 4-digit run after the fact, before the question
    for i in range(n):
        num = "%04d" % (1000 + (i * 733) % 8000)
        other = "%04d" % (9000 + (i * 317) % 1000)
        C.append(mk("distractor", "one-far", num,
                    post_extra="上个月查过一次，登记号是%s。" % other,
                    note="an unrelated 4-digit run sits between the fact and the question"))
    for i in range(n):
        num = "%04d" % (1000 + (i * 733) % 8000)
        other = "%04d" % (9000 + (i * 317) % 1000)
        C.append(mk("distractor", "one-adjacent", num,
                    post_extra="登记号%s。" % other,
                    note="the unrelated run is IMMEDIATELY before <ask>"))

    # 5. LEADING ZERO
    for i in range(n):
        C.append(mk("leading_zero", "4char-0lead", "%04d" % ((i * 83) % 1000),
                    note="4 characters, value below 1000"))
    return C


def main():
    log = U.Log(LOG)
    U.pin(log)
    import oc_enc
    enc = oc_enc.OCEncoder()
    log("vocab %d" % len(enc))
    cases = build_cases()
    log("cases %d | field %r | ask %r" % (len(cases), FIELD, ASK))
    log("measured: exact 4-token hit AND digits copied (common prefix), so a partial copy")
    log("          is visible instead of being scored as a total failure")

    model, rep = U.build_model(enc, CKPT, log)
    meter = U.UnkMeter(enc)

    per = {}
    for r in range(TIMES):
        for c in cases:
            p = enc.encode(c["prompt_text"])
            meter.prompt(p)
            g = U.gen_ids(model, p, N_GEN)
            meter.gen(g)
            want = enc.encode(c["num"])
            span = U.digits_span(g, enc)
            key = (c["dim"], c["level"])
            b = per.setdefault(key, {"n": 0, "hit": 0, "cp": 0, "exact_digits": 0,
                                     "refuse": 0, "reps": []})
            b["n"] += 1
            b["hit"] += U.score(g, want)
            cp = common_prefix(span, c["num"])
            b["cp"] += cp
            b["exact_digits"] += int(cp == len(c["num"]))
            b["refuse"] += int(enc.decode(g).startswith(U.REFUSE))
            b["reps"].append((g[0] if g else -1, span))
    log("unk %s" % meter.report())

    agg = []
    for (dim, lvl), b in per.items():
        n = b["n"] // TIMES
        k = b["hit"] // TIMES
        lo, hi = U.ci(k, n)
        agg.append({"dim": dim, "level": lvl, "n": n, "hit": k,
                    "hit_rate": round(k / n, 4), "ci95": [round(lo, 4), round(hi, 4)],
                    "mean_digits_copied": round(b["cp"] / delete_zero(b["n"]), 3),
                    "all_digits_copied": b["exact_digits"] // TIMES,
                    "refused": b["refuse"] // TIMES,
                    "sample": b["reps"][:2]})
    order = ["control", "first_digit", "length", "position", "distractor", "leading_zero"]
    agg.sort(key=lambda r: (order.index(r["dim"]), r["level"]))

    log("\n" + "=" * 104)
    log("%-11s %-18s %5s %-20s %-10s %-10s %s"
        % ("DIM", "LEVEL", "n", "exact hit [95% CI]", "digits", "all-digits", "refuse"))
    log("=" * 104)
    for r in agg:
        log("%-11s %-18s %5d %-20s %-10.2f %-10d %d"
            % (r["dim"], r["level"], r["n"],
               "%d/%d=%.3f [%.2f,%.2f]" % (r["hit"], r["n"], r["hit_rate"],
                                           r["ci95"][0], r["ci95"][1]),
               r["mean_digits_copied"], r["all_digits_copied"], r["refused"]))
        log("      e.g. %r" % (r["sample"][0][1],))
    log("=" * 104)

    verdict, reading = _verdict(agg)
    log("\n== reading ==")
    for line in reading:
        log("   " + line)
    log("\n   -> %s" % verdict)

    U.emit(OUT, {"ckpt": os.path.basename(CKPT), "load": rep, "agg": agg,
                 "cases": [{k: c[k] for k in ("dim", "level", "num", "prompt_text")}
                           for c in cases],
                 "vocab": U.vocab_fingerprint(enc), "verdict": verdict,
                 "reading": reading, "unk": meter.report(), "times": TIMES}, log)
    log.close()


def delete_zero(n):
    return max(1, n)


def _v(agg, dim, level, key="hit_rate"):
    for r in agg:
        if r["dim"] == dim and r["level"] == level:
            return r[key]
    return None


def _verdict(agg):
    fd = {r["level"]: r for r in agg if r["dim"] == "first_digit"}
    lg = {r["level"]: r for r in agg if r["dim"] == "length"}
    pos = {r["level"]: r for r in agg if r["dim"] == "position"}
    ds = {r["level"]: r for r in agg if r["dim"] == "distractor"}
    zl = {r["level"]: r for r in agg if r["dim"] == "leading_zero"}
    ctl = _v(agg, "control", "train-4digit")
    reading = []
    reading.append("control (training number): %.3f" % ctl)
    reading.append("first digit 1..8: %s"
                   % " ".join("%d:%.2f" % (d, fd["d%d" % d]["hit_rate"]) for d in range(1, 9)))
    reading.append("first digit 9  : %.3f  (mean digits copied %.2f)"
                   % (fd["d9"]["hit_rate"], fd["d9"]["mean_digits_copied"]))
    reading.append("length 2/3/4/5/6: %s"
                   % " ".join("%s=%.2f(d%.2f)" % (L, lg["%ddigit" % L]["hit_rate"],
                                                  lg["%ddigit" % L]["mean_digits_copied"])
                              for L in (2, 3, 4, 5, 6)))
    reading.append("number position: %s"
                   % " | ".join("%s=%.2f" % (k, v["hit_rate"]) for k, v in pos.items()))
    reading.append("distractor: %s"
                   % " | ".join("%s=%.2f" % (k, v["hit_rate"]) for k, v in ds.items()))
    reading.append("leading zero (4 chars, value<1000): %.2f"
                   % zl["4char-0lead"]["hit_rate"])

    d9_bad = fd["d9"]["hit_rate"] < 0.5 <= fd["d1"]["hit_rate"]
    len_fixed = lg["4digit"]["hit_rate"] >= 0.9 and lg["6digit"]["hit_rate"] < 0.3
    if d9_bad and len_fixed:
        verdict = (
            "THE COPIE IS A TEMPLATE OVER CHARACTERS, NOT A RULE OVER A RUN. Removing "
            "first-digit 9 (only the digit's VALUE changes, position and length are fixed) "
            "takes the exact hit to %.2f, and the model still reproduces %.2f of the 4 "
            "characters -- so it copies a FIXED-LENGTH WINDOW and predicts the leading "
            "character from the training distribution instead of from the text. The length "
            "probe agrees: 4 digits %.2f, 5 digits %.2f, 6 digits %.2f, while 'digits "
            "copied' stays near %.1f. BOTH failures are absence-of-coverage, not capacity: "
            "the model has never seen a 9 in that slot and never seen a 5-character run."
            % (fd["d9"]["hit_rate"], fd["d9"]["mean_digits_copied"],
               lg["4digit"]["hit_rate"], lg["5digit"]["hit_rate"], lg["6digit"]["hit_rate"],
               lg["5digit"]["mean_digits_copied"]))
    elif d9_bad:
        verdict = (
            "THE FIRST DIGIT IS PREDICTED, NOT COPIED. With position and length unchanged, "
            "changing only the value 1..8 -> 9 takes the exact hit to %.2f while the model "
            "still copies %.2f characters. The copy window is right; the leading character "
            "comes from a learned prior. That is a coverage hole in the digit alphabet, "
            "cheap to close by training on all first digits."
            % (fd["d9"]["hit_rate"], fd["d9"]["mean_digits_copied"]))
    elif len_fixed:
        verdict = (
            "THE RUN LENGTH IS MEMORISED. 4 digits %.2f but 6 digits %.2f even though the "
            "field, the ask and the number's position are identical; 'digits copied' stays "
            "near %.1f, i.e. the model emits four characters and stops. Train on lengths 2-6."
            % (lg["4digit"]["hit_rate"], lg["6digit"]["hit_rate"],
               lg["5digit"]["mean_digits_copied"]))
    else:
        verdict = ("NO SINGLE NUMBER PROPERTY DOMINATES: control %.3f, first-digit-9 %.3f, "
                   "6-digit %.3f, leading zero %.3f. Read the table."
                   % (ctl, fd["d9"]["hit_rate"], lg["6digit"]["hit_rate"],
                      zl["4char-0lead"]["hit_rate"]))
    return verdict, reading


if __name__ == "__main__":
    main()
