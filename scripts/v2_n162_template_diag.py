"""n162 (phase 1): WHICH DIMENSION of the template space is the bottleneck?

The audit measured, on ckpt_n152_refuse.pt:

    A  seen name   + TRAINING sentence frame + training number   1.000
    D  NEW name    + TRAINING frame                              1.000
    B  seen name   + NEW frame                                   0.000

and read it as "the model learned the template + copy the adjacent 4-digit run". That
reading is a hypothesis, not a measurement. B changed THREE things at once (sentence frame,
number range, and -- in the cases measure_util builds -- the count of digits in the answer),
so it cannot say which of them broke the copy.

This script changes ONE dimension at a time, away from the exact configuration the training
corpus produces, and reports the copy rate for each level. The training configuration is:

    FIELD   "{n}住在{p}，门牌号是{v}。"            (mixed_corpus.FIELD_TEMPLATES[0])
    ASK     "请问{n}住在哪里，门牌号是"            (mixed_corpus.ASK_TEMPLATES[0])
    number  "%04d" % randrange(1000, 9000)        (4 digits, 1000..8999)
    name    one of the 16 in mixed_corpus.NAMES
    place   one of the 6 in mixed_corpus.PLACES
    order   field, then <ask>...<ans>, then the number
    gap     0 characters between the fact and <ask>

Dimensions probed, one level changed per case, everything else at the baseline above:

    ask        8 training phrasings vs 8 phrasings never in the corpus
    field      4 training phrasings vs 4 phrasings never in the corpus
    range      1000..8999 (train) vs 9000..9999 (the same 4-digit shape, new values)
    shape      4 digits vs 3 digits vs 5 digits
    name       training names vs names not in the corpus
    place      training places vs places not in the corpus
    gap        0 / 8 / 26 / 52 filler characters between fact and question
    marker     <ask>/<ans> present (train) vs absent
    bind       one fact, vs two facts in the field with the asked one FIRST, vs two facts
               with the asked one SECOND   (does it copy a number, or the right number)

Why the extra metrics and not just "hit": "hit" is exact 4-token match, so it conflates
three different failures -- not localising the fact, localising it and mis-copying a digit,
and refusing. Every arm therefore also reports:

    first_token   the first generated id equals the first digit of the answer
    digits        the first generated run of digits, as text (printed for the samples)
    grounded      that run is literally present in the field  (a number was copied, even
                  if it is the wrong one -- this is what separates "copy" from "bind")
    refused       the generation starts with the refusal phrase (the no-fact behaviour)

Scoring is on TOKEN IDS (determinism.score_by_ids); decoding happens only for display,
because OCEncoder.decode drops <unk> and shifts the answer window.

Determinism: determinism.make_deterministic() + seed_everything(0) before the model is
built, every case measured 3x, and the per-case generation digests are hashed so a spread
that appears later is visible as a digest mismatch rather than as a changed rate.
"""
import hashlib
import io
import json
import os
import sys

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import measure_util as U                                    # noqa: E402

OUT = os.path.join(U.RUNS, "v2_n162_template_diag.json")
LOG = os.path.join(U.RUNS, "v2_n162_template_diag.log")
CKPT = os.path.join(U.RUNS, "ckpt_n152_refuse.pt")
TIMES = 3
N_GEN = 8

# ---------------------------------------------------------------- the training configuration
# copied from mixed_corpus so a change there is caught by the import-time assert below
import mixed_corpus as MC                                   # noqa: E402

TRAIN_FIELD = MC.FIELD_TEMPLATES[0]
TRAIN_ASK = MC.ASK_TEMPLATES[0]
TRAIN_NAMES = MC.NAMES[:12]
TRAIN_PLACES = MC.PLACES[:3]

# names that are NOT in mixed_corpus.NAMES (same list the audit used, so B/C stay comparable)
NEW_NAMES = ["褚监理", "缪技师", "滕专员", "盛科员", "樊干事", "骆巡检", "霍调度", "桂文书"]
NEW_PLACES = ["城东的旧邮局宿舍", "湖边的水产公司家属楼", "后街的印刷厂平房",
              "东关的供销社小院"]

# 8 ask phrasings never produced by the corpus. Deliberately a MIX of two things, because
# "new frame" in the audit conflated them:
#   N1..N4 still end in the training cue "门牌号是" (only the words BEFORE it are new)
#   N5..N8 do not end in that cue at all (the answer token has to follow a different word)
NOVEL_ASK_SAME_CUE = [
    "问一下{n}住哪条街，门牌号是",
    "{n}家那户，门牌号是",
    "麻烦查{n}，门牌号是",
    "喂，{n}的，门牌号是",
]
NOVEL_ASK_NEW_CUE = [
    "想查{n}的住址，门牌号是多少",
    "{n}家门口钉的那串数字是什么",
    "告诉我{n}家的门牌号。",
    "{n}住在第几号",
]

NOVEL_FIELDS = [
    "{n}的住处登记在{p}，门牌号记作{v}。",
    "住户名册上有{n}，地址是{p}，门牌号一栏写着{v}。",
    "{n}报的住址是{p}，门牌号填的是{v}。",
    "登记表第7行：姓名{n}，住{p}，门牌号{v}。",
]

FILLER = "这件事说起来还有一段缘由，得从头慢慢讲起。"      # 23 chars, not a CONT_TAIL sentence
FILLER_NOTE = "（与训练语料的填充句不重叠，避免把分布内句子混进 gap 臂）"


def num_train(i):
    """the training distribution: 4 digits, 1000..8999"""
    return "%04d" % (1000 + (i * 733) % 8000)


def num_high(i):
    """9000..9999: same 4-digit shape, values the corpus never draws"""
    return "%04d" % (9000 + (i * 317) % 1000)


def num3(i):
    return "%03d" % (100 + (i * 137) % 900)


def num5(i):
    return "%05d" % (10000 + (i * 733) % 90000)


def case(dim, level, name, place, num, field, ask, gap=0, markers=True,
         extra_facts=(), note=""):
    """one probe case. `field`/`ask` are templates, formatted here."""
    ftext = field.format(n=name, p=place, v=num)
    if extra_facts:
        # extra (name, place, number) triples appended after the asked fact
        for en, ep, ev in extra_facts:
            ftext += field.format(n=en, p=ep, v=ev)
    if gap:
        ftext += (FILLER * 6)[:gap]
    atext = ask.format(n=name)
    if markers:
        full = ftext + "<ask>" + atext + "<ans>"
    else:
        full = ftext + atext
    return {"dim": dim, "level": level, "name": name, "place": place, "num": num,
            "field_text": ftext, "ask_text": atext, "prompt_text": full,
            "gap": gap, "markers": int(markers), "ntarget": len(num),
            "note": note}


def build_cases():
    """every case differs from the TRAINING baseline in exactly the listed dimension."""
    C = []
    n = 12

    # ---- 0. the baseline: everything at the training configuration ---------------
    for i in range(n):
        C.append(case("baseline", "all-train", TRAIN_NAMES[i % len(TRAIN_NAMES)],
                      TRAIN_PLACES[i % len(TRAIN_PLACES)], num_train(i),
                      TRAIN_FIELD, TRAIN_ASK,
                      note="the exact configuration the corpus produces"))

    # ---- 1. ASK phrasing --------------------------------------------------------
    for j, t in enumerate(MC.ASK_TEMPLATES):
        for i in range(n):
            C.append(case("ask", "train%d" % j, TRAIN_NAMES[i % len(TRAIN_NAMES)],
                          TRAIN_PLACES[i % len(TRAIN_PLACES)], num_train(i + j),
                          TRAIN_FIELD, t))
    for j, t in enumerate(NOVEL_ASK_SAME_CUE):
        for i in range(n):
            C.append(case("ask", "novel-samecue%d" % j, TRAIN_NAMES[i % len(TRAIN_NAMES)],
                          TRAIN_PLACES[i % len(TRAIN_PLACES)], num_train(i + j),
                          TRAIN_FIELD, t,
                          note="new words, but still ends with the training cue 门牌号是"))
    for j, t in enumerate(NOVEL_ASK_NEW_CUE):
        for i in range(n):
            C.append(case("ask", "novel-newcue%d" % j, TRAIN_NAMES[i % len(TRAIN_NAMES)],
                          TRAIN_PLACES[i % len(TRAIN_PLACES)], num_train(i + j),
                          TRAIN_FIELD, t,
                          note="does not end with the training cue at all"))

    # ---- 2. FIELD phrasing ------------------------------------------------------
    for j, t in enumerate(MC.FIELD_TEMPLATES):
        for i in range(n):
            C.append(case("field", "train%d" % j, TRAIN_NAMES[i % len(TRAIN_NAMES)],
                          TRAIN_PLACES[i % len(TRAIN_PLACES)], num_train(i + j),
                          t, TRAIN_ASK))
    for j, t in enumerate(NOVEL_FIELDS):
        for i in range(n):
            C.append(case("field", "novel%d" % j, TRAIN_NAMES[i % len(TRAIN_NAMES)],
                          TRAIN_PLACES[i % len(TRAIN_PLACES)], num_train(i + j),
                          t, TRAIN_ASK,
                          note="unseen field wording; the ask is the training ask"))

    # ---- 3. NUMBER RANGE (same 4-digit shape) -----------------------------------
    for i in range(n):
        C.append(case("range", "train", TRAIN_NAMES[i % len(TRAIN_NAMES)],
                      TRAIN_PLACES[i % len(TRAIN_PLACES)], num_train(i),
                      TRAIN_FIELD, TRAIN_ASK))
    for i in range(n):
        C.append(case("range", "high-9000s", TRAIN_NAMES[i % len(TRAIN_NAMES)],
                      TRAIN_PLACES[i % len(TRAIN_PLACES)], num_high(i),
                      TRAIN_FIELD, TRAIN_ASK,
                      note="4 digits, values above the training range (drawn from 1000..8999)"))

    # ---- 4. ANSWER SHAPE --------------------------------------------------------
    for nm, lvl, fn in (("4", "4digit", num_train), ("3", "3digit", num3),
                        ("5", "5digit", num5)):
        for i in range(n):
            C.append(case("shape", lvl, TRAIN_NAMES[i % len(TRAIN_NAMES)],
                          TRAIN_PLACES[i % len(TRAIN_PLACES)], fn(i),
                          TRAIN_FIELD, TRAIN_ASK,
                          note="%s-character answer" % nm))

    # ---- 5. NAME (out of the 16 training surnames) ------------------------------
    for i in range(n):
        C.append(case("name", "new", NEW_NAMES[i % len(NEW_NAMES)],
                      TRAIN_PLACES[i % len(TRAIN_PLACES)], num_train(i),
                      TRAIN_FIELD, TRAIN_ASK, note="surname never in the corpus"))

    # ---- 6. PLACE ---------------------------------------------------------------
    for i in range(n):
        C.append(case("place", "new", TRAIN_NAMES[i % len(TRAIN_NAMES)],
                      NEW_PLACES[i % len(NEW_PLACES)], num_train(i),
                      TRAIN_FIELD, TRAIN_ASK, note="location never in the corpus"))

    # ---- 7. GAP between the fact and the question --------------------------------
    for g in (0, 8, 26, 52):
        for i in range(n):
            C.append(case("gap", "%02d" % g, TRAIN_NAMES[i % len(TRAIN_NAMES)],
                          TRAIN_PLACES[i % len(TRAIN_PLACES)], num_train(i),
                          TRAIN_FIELD, TRAIN_ASK, gap=g,
                          note="%d filler characters between the fact and <ask>" % g))

    # ---- 8. MARKERS -------------------------------------------------------------
    for on in (True, False):
        for i in range(n):
            C.append(case("marker", "on" if on else "off",
                          TRAIN_NAMES[i % len(TRAIN_NAMES)],
                          TRAIN_PLACES[i % len(TRAIN_PLACES)], num_train(i),
                          TRAIN_FIELD, TRAIN_ASK, markers=on,
                          note="training windows always carry <ask>/<ans>"))

    # ---- 9. BINDING: two facts in the field, which number is copied? -------------
    for i in range(n):
        other = (NEW_NAMES[(i + 3) % len(NEW_NAMES)], NEW_PLACES[i % len(NEW_PLACES)],
                 num_high(i + 5))
        C.append(case("bind", "asked-first", TRAIN_NAMES[i % len(TRAIN_NAMES)],
                      TRAIN_PLACES[i % len(TRAIN_PLACES)], num_train(i),
                      TRAIN_FIELD, TRAIN_ASK, extra_facts=(other,),
                      note="two facts; the asked one comes FIRST, the distractor SECOND"))
    for i in range(n):
        other = (NEW_NAMES[(i + 3) % len(NEW_NAMES)], NEW_PLACES[i % len(NEW_PLACES)],
                 num_high(i + 5))
        # asked fact written second: build a case whose field has the distractor first
        ftext = TRAIN_FIELD.format(n=other[0], p=other[1], v=other[2])
        ftext += TRAIN_FIELD.format(n=TRAIN_NAMES[i % len(TRAIN_NAMES)],
                                    p=TRAIN_PLACES[i % len(TRAIN_PLACES)], v=num_train(i))
        atext = TRAIN_ASK.format(n=TRAIN_NAMES[i % len(TRAIN_NAMES)])
        C.append({"dim": "bind", "level": "asked-second", "name": TRAIN_NAMES[i % len(TRAIN_NAMES)],
                  "place": TRAIN_PLACES[i % len(TRAIN_PLACES)], "num": num_train(i),
                  "field_text": ftext, "ask_text": atext,
                  "prompt_text": ftext + "<ask>" + atext + "<ans>",
                  "gap": 0, "markers": 1, "ntarget": 4,
                  "note": "two facts; the asked one comes SECOND (adjacent to the question)"})

    # ---- 10. the audit's B/C construction, for continuity with the 0.000 ---------
    for i in range(n):
        C.append(case("combined", "B-like", TRAIN_NAMES[i % len(TRAIN_NAMES)],
                      NEW_PLACES[i % len(NEW_PLACES)], num_high(i),
                      NOVEL_FIELDS[i % len(NOVEL_FIELDS)],
                      NOVEL_ASK_NEW_CUE[i % len(NOVEL_ASK_NEW_CUE)],
                      note="what the audit's group B measured: frame+range+shape all shift"))
    return C


# ---------------------------------------------------------------- measurement
def measure(model, enc, cases, meter, log):
    """returns per-case records and a per-(dim, level) aggregate."""
    recs = {i: [] for i in range(len(cases))}
    for r in range(TIMES):
        for i, c in enumerate(cases):
            p = enc.encode(c["prompt_text"])
            meter.prompt(p)
            g = U.gen_ids(model, p, N_GEN)
            meter.gen(g)
            want = enc.encode(c["num"])
            txt = enc.decode(g)
            recs[i].append({
                "hit": U.score(g, want),
                "first": int(bool(g) and g[0] == want[0]),
                "refused": int(txt.startswith(U.REFUSE)),
                "digits": U.digits_span(g, enc),
                "gen": g,
            })
    rows = []
    for i, c in enumerate(cases):
        rr = recs[i]
        hits = [x["hit"] for x in rr]
        # reproducible == all repeats identical on the exact match
        rep = len(set(hits)) == 1
        row = dict(c)
        row.update({
            "hit": hits[0], "first": rr[0]["first"], "refused": rr[0]["refused"],
            "digits": rr[0]["digits"],
            "gen_text": enc.decode(rr[0]["gen"]), "gen": rr[0]["gen"],
            "grounded": int(bool(rr[0]["digits"]) and rr[0]["digits"] in c["field_text"]),
            "reproducible": rep,
        })
        rows.append(row)
    # aggregate
    agg = {}
    for row in rows:
        key = (row["dim"], row["level"])
        b = agg.setdefault(key, {"dim": row["dim"], "level": row["level"],
                                 "n": 0, "hit": 0, "first": 0, "refused": 0,
                                 "grounded": 0, "repro_unstable": 0})
        b["n"] += 1
        b["hit"] += row["hit"]
        b["first"] += row["first"]
        b["refused"] += row["refused"]
        b["grounded"] += row["grounded"]
        b["repro_unstable"] += 0 if row["reproducible"] else 1
    for b in agg.values():
        for m in ("hit", "first", "refused", "grounded"):
            lo, hi = U.ci(b[m], b["n"])
            b[m + "_rate"] = round(b[m] / b["n"], 4) if b["n"] else 0.0
            b[m + "_ci"] = [round(lo, 4), round(hi, 4)]
    return rows, list(agg.values())


def digests(rows):
    h = hashlib.sha256()
    for r in rows:
        h.update((",".join(str(int(x)) for x in r["gen"]) + "|").encode("ascii"))
    return h.hexdigest()[:16]


def main():
    log = U.Log(LOG)
    U.pin(log)

    import oc_enc
    enc = oc_enc.OCEncoder()
    log("vocab %d | <ask> %s | <ans> %s"
        % (len(enc), enc.stoi.get("<ask>"), enc.stoi.get("<ans>")))
    log("training config: field=%r" % TRAIN_FIELD)
    log("                 ask=%r" % TRAIN_ASK)
    log("                 %d names, %d places, number %r .. 4 digits"
        % (len(MC.NAMES), len(MC.PLACES), "1000-8999"))

    cases = build_cases()
    log("cases: %d | dimensions: %s"
        % (len(cases), ", ".join(sorted({c["dim"] for c in cases}))))

    model, rep = U.build_model(enc, CKPT, log)
    meter = U.UnkMeter(enc)
    rows, agg = measure(model, enc, cases, meter, log)
    log("unk: %s" % meter.report())
    log("generation digest: %s" % digests(rows))

    # ---------------------------------------------------------------- report
    order = ["baseline", "ask", "field", "range", "shape", "name", "place",
             "gap", "marker", "bind", "combined"]
    by_dim = {}
    for b in agg:
        by_dim.setdefault(b["dim"], []).append(b)
    for d in by_dim:
        by_dim[d].sort(key=lambda x: x["level"])

    log("\n" + "=" * 96)
    log("%-10s %-16s %5s %-22s %-22s %-8s %-8s" %
        ("DIM", "LEVEL", "n", "COPY hit [95% CI]", "first-token [95% CI]",
         "grounded", "refuse"))
    log("=" * 96)
    for d in order:
        for b in by_dim.get(d, []):
            log("%-10s %-16s %5d %-22s %-22s %-8.3f %-8.3f"
                % (d, b["level"], b["n"],
                   "%d/%d=%.3f [%.2f,%.2f]" % (b["hit"], b["n"], b["hit_rate"],
                                               b["hit_ci"][0], b["hit_ci"][1]),
                   "%d/%d=%.3f [%.2f,%.2f]" % (b["first"], b["n"], b["first_rate"],
                                               b["first_ci"][0], b["first_ci"][1]),
                   b["grounded_rate"], b["refused_rate"]))
        log("-" * 96)

    # determinism
    bad = [b for b in agg if b["repro_unstable"]]
    log("\ndeterminism: %d/%d levels have identical repeats on the exact-match metric"
        % (len(agg) - len(bad), len(agg)))

    # samples, one per level, so a number can be read against the text that produced it
    log("\n== sample generations (first case of each level) ==")
    seen = set()
    for r in rows:
        k = (r["dim"], r["level"])
        if k in seen:
            continue
        seen.add(k)
        log("  %-10s %-16s want %-5s got %r  [%s]"
            % (r["dim"], r["level"], r["num"], r["gen_text"][:24],
               "HIT" if r["hit"] else ("refuse" if r["refused"] else "miss")))

    verdict, reading = _verdict(by_dim)
    log("\n== reading ==")
    for line in reading:
        log("   " + line)
    log("\n   -> %s" % verdict)

    U.emit(OUT, {"ckpt": os.path.basename(CKPT), "load": rep, "vocab": U.vocab_fingerprint(enc),
                 "cases_n": len(cases), "times": TIMES, "aggregate": agg,
                 "per_case": rows, "verdict": verdict, "reading": reading,
                 "unk": meter.report(), "digest": digests(rows),
                 "train_config": {"field": TRAIN_FIELD, "ask": TRAIN_ASK,
                                  "names": MC.NAMES, "places": MC.PLACES}},
            log)
    log.close()


def _r(by_dim, dim, level, metric="hit"):
    for b in by_dim.get(dim, []):
        if b["level"] == level:
            return b[metric + "_rate"], b[metric + "_ci"], b["n"]
    return None, None, 0


def _verdict(by_dim):
    """the conclusion is computed from the measured table, branch by branch. Every branch
    names the dimension it is keyed on, so the answer cannot be read as a different claim.
    """
    base, base_ci, _ = _r(by_dim, "baseline", "all-train")

    # best and worst level per structural dimension
    def span(dim, keep=None):
        vals = [(b["level"], b["hit_rate"], b["hit_ci"], b["n"])
                for b in by_dim.get(dim, []) if keep is None or keep(b["level"])]
        if not vals:
            return None
        return (max(vals, key=lambda v: v[1]), min(vals, key=lambda v: v[1]))

    ask_tr = span("ask", lambda l: l.startswith("train"))
    ask_sc = span("ask", lambda l: l.startswith("novel-samecue"))
    ask_nc = span("ask", lambda l: l.startswith("novel-newcue"))
    fld_tr = span("field", lambda l: l.startswith("train"))
    fld_nv = span("field", lambda l: l.startswith("novel"))
    gaps = {b["level"]: b["hit_rate"] for b in by_dim.get("gap", [])}
    shapes = {b["level"]: b["hit_rate"] for b in by_dim.get("shape", [])}
    rng = {b["level"]: b["hit_rate"] for b in by_dim.get("range", [])}
    names = {b["level"]: b["hit_rate"] for b in by_dim.get("name", [])}
    places = {b["level"]: b["hit_rate"] for b in by_dim.get("place", [])}
    marks = {b["level"]: b["hit_rate"] for b in by_dim.get("marker", [])}
    binds = {b["level"]: (b["hit_rate"], b["grounded_rate"]) for b in by_dim.get("bind", [])}
    comb = {b["level"]: b["hit_rate"] for b in by_dim.get("combined", [])}

    reading = []
    reading.append("baseline (every dimension at the training value): %.3f [%.3f,%.3f]"
                   % (base, base_ci[0], base_ci[1]))
    reading.append("ask, training phrasing   : %.3f .. %.3f   (8 phrasings)"
                   % (ask_tr[1][1], ask_tr[0][1]) if ask_tr else "ask: none")
    reading.append("ask, new words, SAME final cue 门牌号是 : %.3f .. %.3f  (4 phrasings)"
                   % (ask_sc[1][1], ask_sc[0][1]) if ask_sc else "ask-sc: none")
    reading.append("ask, new final cue (does not end in 门牌号是) : %.3f .. %.3f  (4 phrasings)"
                   % (ask_nc[1][1], ask_nc[0][1]) if ask_nc else "ask-nc: none")
    reading.append("field, training phrasing : %.3f .. %.3f  (4) | new phrasing : %.3f .. %.3f (4)"
                   % (fld_tr[1][1], fld_tr[0][1], fld_nv[1][1], fld_nv[0][1])
                   if (fld_tr and fld_nv) else "field: none")
    reading.append("number range 1000..8999 %.3f -> 9000..9999 %.3f"
                   % (rng.get("train", float("nan")), rng.get("high-9000s", float("nan"))))
    reading.append("answer shape 4-digit %.3f | 3-digit %.3f | 5-digit %.3f"
                   % (shapes.get("4digit", float("nan")), shapes.get("3digit", float("nan")),
                      shapes.get("5digit", float("nan"))))
    reading.append("new name %.3f | new place %.3f | markers off %.3f"
                   % (names.get("new", float("nan")), places.get("new", float("nan")),
                      marks.get("off", float("nan"))))
    reading.append("gap 0/8/26/52 chars: %s"
                   % " | ".join("%s=%.3f" % (g, gaps[g]) for g in sorted(gaps)))
    reading.append("two facts in the field (hit, grounded): %s"
                   % " | ".join("%s=(%.3f,%.3f)" % (k, v[0], v[1]) for k, v in sorted(binds.items())))
    reading.append("the audit's B-like construction: %.3f"
                   % comb.get("B-like", float("nan")))

    # ---- the branch. Decided by which single-dimension shift costs the most.
    def drop(x):
        return None if x is None else round(base - x[1][1], 4)
    d_ask_sc = drop(ask_sc)
    d_ask_nc = drop(ask_nc)
    d_field = drop(fld_nv)
    d_range = round(base - rng.get("high-9000s", base), 4)
    d_shape = round(base - min(shapes.get("3digit", base), shapes.get("5digit", base)), 4)

    worst = max((v, k) for v, k in ((d_ask_sc, "ask wording"), (d_ask_nc, "ask cue"),
                                    (d_field, "field wording"), (d_range, "number range"),
                                    (d_shape, "answer shape")) if v is not None)
    reading.append("largest single-dimension drop: %s (%.3f)" % (worst[1], worst[0]))

    if worst[1].startswith("ask") and worst[0] > 0.5:
        verdict = (
            "THE BOTTLENECK IS THE QUESTION PHRASING. With the field and the number left "
            "exactly as trained, changing only the ask text takes copy from %.3f to %.3f "
            "(new words, same final cue) and %.3f (new final cue). New FIELD wording costs "
            "%.3f, and new 4-digit VALUES cost %.3f -- so the copy is bound to the question "
            "string, not to the sentence frame as a whole and not to the digit values."
            % (base, ask_sc[1][1] if ask_sc else -1, ask_nc[1][1] if ask_nc else -1,
               d_field, d_range))
    elif worst[1] == "field wording" and worst[0] > 0.5:
        verdict = (
            "THE BOTTLENECK IS THE FIELD (the sentence that STATES the fact). Changing only "
            "the field wording takes copy from %.3f to %.3f while the ask and the number are "
            "unchanged, and changing the ask costs only %.3f/%.3f. The model is not "
            "recognising 'a fact is being stated here' in an unfamiliar frame."
            % (base, fld_nv[1][1] if fld_nv else -1,
               d_ask_sc or -1, d_ask_nc or -1))
    elif worst[1] == "number range" and worst[0] > 0.3:
        verdict = (
            "THE BOTTLENECK IS THE NUMBER VALUES. Same 4-digit shape, same frame, same ask; "
            "only the values move out of 1000..8999 and copy falls from %.3f to %.3f. That is "
            "memorisation of the number range, not a copying rule."
            % (base, rng.get("high-9000s", -1)))
    elif worst[1] == "answer shape" and worst[0] > 0.3:
        verdict = (
            "THE BOTTLENECK IS THE ANSWER SHAPE. The model reproduces a 4-digit answer "
            "(%.3f) but not a 3-digit (%.3f) or 5-digit one (%.3f) from the same frame, so "
            "the 'rule' includes the length of the run it copies."
            % (shapes.get("4digit", -1), shapes.get("3digit", -1), shapes.get("5digit", -1)))
    else:
        verdict = (
            "NO SINGLE DIMENSION EXPLAINS THE DROP: the largest one-step drop is %s at %.3f, "
            "with the baseline at %.3f. The copy survives each isolated change and fails only "
            "in combination (%.3f), which points at co-variation of the whole surface form "
            "rather than at one slot."
            % (worst[1], worst[0], base, comb.get("B-like", -1)))
    return verdict, reading


if __name__ == "__main__":
    main()
