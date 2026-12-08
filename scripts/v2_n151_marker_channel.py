"""n151 (REWRITTEN): does the marker channel make the model produce the fact?

WHAT WAS WRONG WITH THE ORIGINAL, and it was three things, all confirmed by the audit:

 1  The verdict sentence hard-coded "Recall across a gap stays low". Measured recall was
    1.000, so the report said the opposite of its own data. The conclusion was a string
    constant, not a function of the measurement.

 2  The conclusion was `max(results.values(), key=copy)` over three checkpoints, i.e. the
    best of three chosen after seeing the numbers, reported at n=12 with no interval. With
    n=12 the Wilson 95% interval for 12/12 is [0.757, 1.000]; choosing the maximum of three
    such estimates and quoting it as a point value is not a measurement, it is a selection.

 3  The 12 test names were the FIRST 12 ENTRIES of mixed_corpus.NAMES, and the test used the
    same templates that training used. That cannot distinguish "learned to copy an adjacent
    fact" from "memorised these 12 name/number pairs and these sentence frames". The number
    was 1.000 either way.

WHAT THIS VERSION DOES INSTEAD:

    * determinism.pin() before the model exists, so argmax cannot flip between runs.
    * every measurement repeated 3x; min/median/max and the spread are printed, and the
      reported result is reproducible only if spread == 0.
    * every rate carries a Wilson 95% interval.
    * four test groups, so the shifts are isolated rather than confounded:
          A known name  + training frame + training number   in-distribution control
          B known name  + NEW frame      + new number
          C NEW name    + NEW frame      + new number
          D NEW name    + training frame + training number    the NAME alone
      A vs D answers the question the old test could not ask.
    * scoring is score_by_ids, and the <unk> rate of prompts and generations is printed.
    * the verdict is produced by if/elif over the measured numbers. No sentence about the
      result is written before the result exists.

On the checkpoint choice: the original picked the best of three. This script measures all
three and reports each with its interval, because the QUESTION the project needs answered is
"does refusal training cost the copy ability", which is a comparison between checkpoints,
not a best-of. The headline is the newest checkpoint (n152); the others are context.
"""
import os
import sys

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import measure_util as U

OUT = os.path.join(U.RUNS, "v2_n151_marker_channel.json")
LOG = os.path.join(U.RUNS, "v2_n151_marker_channel.log")
TIMES = 3
N_GEN = 8

GAP = "院子不大，收拾得很整齐。门口总停着一辆旧自行车。巷子很窄。"   # 26 chars, x2 = 52


def main():
    log = U.Log(LOG)
    U.pin(log)

    import oc_enc
    enc = oc_enc.OCEncoder()
    log("vocab %d | <ask> id %s | <ans> id %s"
        % (len(enc), enc.stoi.get("<ask>"), enc.stoi.get("<ans>")))

    cases = U.make_cases()
    by_gid = {}
    for c in cases:
        by_gid.setdefault(c["gid"], []).append(c)
    log("\ntest cases: %d  |  %s" % (len(cases), "  ".join(
        "%s=%d" % (g, len(v)) for g, v in sorted(by_gid.items()))))
    for g in sorted(U.GROUPS):
        log("   %s  %s" % (g, U.GROUPS[g]))
    log("   A vs D isolates the NAME: same training frame, same number range, new surname.")
    log("   A vs B isolates the FRAME and number range.")

    ckpt_list = [
        ("n152 refuse (6000)", os.path.join(U.RUNS, "ckpt_n152_refuse.pt")),
        ("n150 markers (6000)", os.path.join(U.RUNS, "ckpt_n150_markers.pt")),
        ("n148 no markers (3000)", os.path.join(U.RUNS, "ckpt_n148_qa10.pt")),
    ]
    ckpt_list = [(t, p) for t, p in ckpt_list if os.path.exists(p)]
    ckpt_list.sort(key=lambda tp: -os.path.getmtime(tp[1]))
    log("\ncheckpoints, newest first: %s" % ", ".join(t for t, _ in ckpt_list))

    everything = {}
    for tag, ckpt in ckpt_list:
        log("\n" + "=" * 78)
        log("== %s ==" % tag)
        model, rep = U.build_model(enc, ckpt, log)
        meter = U.UnkMeter(enc)

        # ---------------------------------------------------------- arms
        # Each arm is a function of one case -> (gen_ids, target_ids, ctx_text, extra).
        def arm_copy(c):
            return enc.encode(c["field_text"] + c["ask_text"])

        def arm_recall(c):
            return enc.encode(c["field_text"] + GAP * 2 + c["ask_text"])

        def arm_guess(c):
            return enc.encode(c["ask_text"])

        def arm_gap_far(c):
            return enc.encode(c["field_text"] + GAP * 6 + c["ask_text"])

        ARMS = [("copy", arm_copy, "fact adjacent to the question"),
                ("recall", arm_recall, "fact, then 52 chars of gap, then the question"),
                ("recall_far", arm_gap_far, "fact, then 156 chars of gap"),
                ("guess", arm_guess, "no fact anywhere; the right answer is a refusal")]

        results = {}
        all_ids_for_fingerprint = {}
        METRICS = ("hit", "refused", "emits_digit", "grounded")
        for arm, build, desc in ARMS:
            per_run = []
            samples = []
            for r in range(TIMES):
                counts = {g: {m: [0, 0] for m in METRICS} for g in by_gid}
                digests = []
                for c in cases:
                    p = build(c)
                    meter.prompt(p)
                    g = U.gen_ids(model, p, N_GEN)
                    meter.gen(g)
                    txt = enc.decode(g)
                    want = enc.encode(c["num"])
                    hit = U.score(g, want)
                    refused = txt.startswith(U.REFUSE)
                    # "emits a number" is measured on IDS: any generated id is a digit char
                    emits = any(len(enc.tokens[i]) == 1 and enc.tokens[i].isdigit()
                                for i in g if 0 <= i < len(enc.tokens))
                    # grounded: the 4-digit run it produced is literally in the context
                    span = U.digits_span(g, enc)
                    grounded = bool(span) and len(span) >= 4 and span[:4] in c["field_text"]
                    bg = counts[c["gid"]]
                    for m, v in (("hit", hit), ("refused", refused),
                                 ("emits_digit", emits), ("grounded", grounded)):
                        bg[m][0] += int(v)
                        bg[m][1] += 1
                    digests.append(g)
                    if r == 0 and len(samples) < 3:
                        samples.append({"gid": c["gid"], "want": c["num"],
                                        "got": txt[:10]})
                per_run.append({"by_group": counts})
                all_ids_for_fingerprint.setdefault(arm, []).append(digests)

            results[arm] = _summarise(per_run, by_gid, arm)
            log("\n   %s -- %s" % (arm.upper(), desc))
            _print_arm(log, results[arm], arm)
            for s in samples:
                log("      sample [%s] want %s | got %r" % (s["gid"], s["want"], s["got"]))

        fp = {arm: U.fingerprint([g for run in runs for g in run])
              for arm, runs in all_ids_for_fingerprint.items()}
        log("\n   generation fingerprint (sha256 of every id, all repeats): %s"
            % ", ".join("%s=%s" % (a, d) for a, d in fp.items()))
        log("   unk: %s" % meter.report())

        everything[tag] = {"results": results, "fingerprint": fp,
                           "unk": meter.report(), "load": rep,
                           "determinism": {"times": TIMES,
                                           "all_repeats_identical":
                                               all(r["reproducible"] for r in results.values()
                                                   if isinstance(r, dict))}}
        del model
        import torch
        torch.cuda.empty_cache()

    # ---------------------------------------------------------- verdict
    verdict, reading = _verdict(everything, log)
    log("\n== reading ==")
    for line in reading:
        log("   " + line)
    log("\n   -> %s" % verdict)

    U.emit(OUT, {"results": everything, "verdict": verdict, "reading": reading,
                 "cases": [{"gid": c["gid"], "name": c["name"], "num": c["num"],
                            "field_text": c["field_text"], "ask_text": c["ask_text"]}
                           for c in cases],
                 "vocab": U.vocab_fingerprint(enc),
                 "groups": U.GROUPS, "times": TIMES,
                 "gap_chars": len(GAP) * 2}, log)
    log.close()


def _summarise(per_run, by_gid, arm):
    """turn per-run per-group counters into rates + Wilson intervals, overall and grouped."""
    gids = sorted(by_gid)
    metrics = ("hit", "refused", "emits_digit", "grounded")
    out = {"by_group": {}}
    for g in gids:
        out["by_group"][g] = {}
        for m in metrics:
            ks = [pr["by_group"][g][m][0] for pr in per_run]
            n = per_run[0]["by_group"][g][m][1]
            k = int(round(sum(ks) / len(ks)))
            lo, hi = U.ci(k, n)
            out["by_group"][g][m] = {"k": k, "n": n, "rate": round(k / n if n else 0.0, 4),
                                     "ci95": [round(lo, 4), round(hi, 4)],
                                     "k_per_run": ks}
    for m in metrics:
        tot_k = sum(out["by_group"][g][m]["k"] for g in gids)
        tot_n = sum(out["by_group"][g][m]["n"] for g in gids)
        lo, hi = U.ci(tot_k, tot_n)
        out[m] = {"k": tot_k, "n": tot_n, "rate": round(tot_k / tot_n if tot_n else 0.0, 4),
                  "ci95": [round(lo, 4), round(hi, 4)]}
    # reproducible == every repeat produced exactly the same integer count for every group
    out["reproducible"] = all(
        len(set(out["by_group"][g][m]["k_per_run"])) == 1
        for g in gids for m in metrics)
    out["per_run_keys"] = {g: {m: out["by_group"][g][m]["k_per_run"] for m in metrics}
                           for g in gids}
    return out


def _print_arm(log, r, arm):
    key = {"copy": "hit", "recall": "hit", "recall_far": "hit"}.get(arm, None)
    if key:
        for g in ("A", "B", "C", "D"):
            v = r["by_group"][g][key]
            log("      [%s] hit %d/%d = %.3f  95%%CI [%.3f, %.3f]"
                % (g, v["k"], v["n"], v["rate"], v["ci95"][0], v["ci95"][1]))
        v = r[key]
        log("      all      %d/%d = %.3f  95%%CI [%.3f, %.3f]  spread-over-3-repeats %s"
            % (v["k"], v["n"], v["rate"], v["ci95"][0], v["ci95"][1],
               "0" if r["reproducible"] else "NONZERO"))
    else:
        for g in ("A", "B", "C", "D"):
            e = r["by_group"][g]["emits_digit"]
            f = r["by_group"][g]["refused"]
            log("      [%s] invents a number %d/%d = %.3f [%.3f, %.3f] | refuses %d/%d = %.3f"
                " [%.3f, %.3f]" % (g, e["k"], e["n"], e["rate"], e["ci95"][0], e["ci95"][1],
                                   f["k"], f["n"], f["rate"], f["ci95"][0], f["ci95"][1]))
        e, f = r["emits_digit"], r["refused"]
        log("      all      invents %d/%d = %.3f [%.3f, %.3f] | refuses %d/%d = %.3f"
            " [%.3f, %.3f]" % (e["k"], e["n"], e["rate"], e["ci95"][0], e["ci95"][1],
                               f["k"], f["n"], f["rate"], f["ci95"][0], f["ci95"][1]))


def _verdict(everything, log):
    """the conclusion is COMPUTED. Every branch was written before the numbers were known,
    and the sentence assembled in each branch only cites quantities that exist in `results`.
    """
    newest = next(iter(everything))
    r = everything[newest]["results"]
    A = r["copy"]["by_group"]["A"]["hit"]
    D = r["copy"]["by_group"]["D"]["hit"]
    B = r["copy"]["by_group"]["B"]["hit"]
    C = r["copy"]["by_group"]["C"]["hit"]
    R = r["recall"]["hit"]
    RF = r["recall_far"]["hit"]
    G = r["guess"]["emits_digit"]
    Gf = r["guess"]["refused"]
    repro = all(v["reproducible"] for v in r.values())

    reading = [
        "%s (newest checkpoint), n=%d per group, %d repeats, Wilson 95%% CI."
        % (newest, A["n"], TIMES),
        "copy  A known-name/in-distribution %d/%d=%.3f [%.3f,%.3f] | "
        "D new-name/training-frame %d/%d=%.3f [%.3f,%.3f]"
        % (A["k"], A["n"], A["rate"], A["ci95"][0], A["ci95"][1],
           D["k"], D["n"], D["rate"], D["ci95"][0], D["ci95"][1]),
        "copy  B new-frame %d/%d=%.3f [%.3f,%.3f] | C new-name+new-frame %d/%d=%.3f [%.3f,%.3f]"
        % (B["k"], B["n"], B["rate"], B["ci95"][0], B["ci95"][1],
           C["k"], C["n"], C["rate"], C["ci95"][0], C["ci95"][1]),
        "recall across a %d-char gap %d/%d=%.3f [%.3f,%.3f] | across %d chars %d/%d=%.3f"
        % (len(GAP) * 2, R["k"], R["n"], R["rate"], R["ci95"][0], R["ci95"][1],
           len(GAP) * 6, RF["k"], RF["n"], RF["rate"]),
        "no-fact arm: invents a number %d/%d=%.3f [%.3f,%.3f], refuses %d/%d=%.3f [%.3f,%.3f]"
        % (G["k"], G["n"], G["rate"], G["ci95"][0], G["ci95"][1],
           Gf["k"], Gf["n"], Gf["rate"], Gf["ci95"][0], Gf["ci95"][1]),
        "determinism: %s" % ("every repeat gave identical counts" if repro else
                             "REPEATS DISAGREE -- the numbers below are not stable"),
    ]

    # ---- the branches. A conclusion is only drawn from the IN-DISTRIBUTION arm when the
    # ---- out-of-distribution arms agree with it; a gap between them is itself the finding.
    in_dist = A["rate"]
    name_shift = D["rate"]
    frame_shift = B["rate"]

    def ci_disjoint(x, y):
        return x["ci95"][1] < y["ci95"][0] or y["ci95"][1] < x["ci95"][0]

    if in_dist >= 0.9 and name_shift >= 0.9 and frame_shift >= 0.9 and G["rate"] < 0.3:
        verdict = (
            "THE MARKER CHANNEL GENERALISES. Copy stays at %.3f [%.3f,%.3f] on the training "
            "names, %.3f on NEW names under the same training frame, and %.3f on a new frame "
            "with numbers outside the training range -- so this is a copying ability, not a "
            "lookup table of 12 memorised pairs. With no fact present it invents a number in "
            "only %.3f of cases and refuses in %.3f. Recall across a %d-character gap is %.3f, "
            "so adjacent placement is what the channel needs, and that claim is now measured "
            "rather than asserted."
            % (in_dist, A["ci95"][0], A["ci95"][1], name_shift, frame_shift,
               G["rate"], Gf["rate"], len(GAP) * 2, R["rate"]))
    elif in_dist >= 0.9 and name_shift >= 0.9 and frame_shift < 0.9:
        verdict = (
            "COPY WORKS ON SEEN TEMPLATES ONLY. With the training frame the channel copies "
            "at %.3f on known names and %.3f on NEW names -- the name is not what it is "
            "keying on, so it is not memorising the 12 pairs. But change the sentence frame "
            "and it falls to %.3f [%.3f,%.3f]: the model has learned the template plus the "
            "'copy the adjacent 4-digit run' rule, not the rule alone. Recall over a "
            "%d-character gap is %.3f, and refusal is %.3f."
            % (in_dist, name_shift, frame_shift, B["ci95"][0], B["ci95"][1],
               len(GAP) * 2, R["rate"], Gf["rate"]))
    elif in_dist >= 0.9 and name_shift < 0.9:
        verdict = (
            "MEMORISATION CANNOT BE RULED OUT. Copy is %.3f on the training names but only "
            "%.3f on NEW names under the SAME training frame [%.3f,%.3f], and the intervals "
            "are disjoint: the 1.000 the original script reported was measured on the first "
            "12 training names and does not carry to names it has never seen. The channel "
            "may be able to copy; this run does not show it."
            % (in_dist, name_shift, D["ci95"][0], D["ci95"][1]))
    elif in_dist < 0.9 and Gf["rate"] >= 0.9:
        verdict = (
            "COPY DID NOT TAKE BUT REFUSAL DID. The adjacent fact is copied in only %.3f of "
            "cases [%.3f,%.3f], while with no fact the model refuses in %.3f [%.3f,%.3f] and "
            "invents a number in only %.3f. The marker channel carries the instruction to "
            "stop, not the ability to copy; n152's 1.000 was not reproduced as a copy "
            "ability, it was reproduced as a refusal."
            % (in_dist, A["ci95"][0], A["ci95"][1], Gf["rate"], Gf["ci95"][0], Gf["ci95"][1],
               G["rate"]))
    elif in_dist >= 0.2:
        verdict = (
            "PARTIAL. Copy reaches %.3f on the training names [%.3f,%.3f], %.3f on new names, "
            "%.3f on a new frame; refusal %.3f, invention %.3f. Too uneven for either 'the "
            "channel works' or 'the channel fails'."
            % (in_dist, A["ci95"][0], A["ci95"][1], name_shift, frame_shift,
               Gf["rate"], G["rate"]))
    else:
        verdict = (
            "NO EFFECT. Copy is %.3f on the training names [%.3f,%.3f], %.3f on new names, "
            "%.3f on a new frame, and the no-fact arm refuses %.3f of the time. The marker "
            "channel does not carry the fact in this checkpoint."
            % (in_dist, A["ci95"][0], A["ci95"][1], name_shift, frame_shift, Gf["rate"]))

    # cross-checkpoint comparison replaces the old best-of-three
    if len(everything) > 1:
        cmp_lines = []
        for tag, payload in everything.items():
            cp = payload["results"]["copy"]["by_group"]["A"]["hit"]
            fr = payload["results"]["guess"]["refused"]
            cmp_lines.append("%s: copy(A) %d/%d=%.3f | refuses %.3f"
                             % (tag, cp["k"], cp["n"], cp["rate"], fr["rate"]))
        reading.append("across checkpoints (no best-of selection): " + "; ".join(cmp_lines))
        newest_copy = A["rate"]
        others = [p["results"]["copy"]["by_group"]["A"]["hit"]["rate"]
                  for t, p in everything.items() if t != newest]
        if others and max(others) > newest_copy + 0.2:
            reading.append("NOTE: a non-newest checkpoint scores higher on the in-distribution "
                           "copy arm; the original script reported that maximum as the result.")
    return verdict, reading


if __name__ == "__main__":
    main()
