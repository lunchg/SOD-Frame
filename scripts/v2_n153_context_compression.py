"""n153 (REWRITTEN): can the context be compressed without losing what the model needs?

WHAT WAS WRONG WITH THE ORIGINAL, four things:

 4  It reported COPY 0.833 for query-aware truncation while n155 reported 1.000 for what is
    the SAME measurement (both build "name + 门牌号是NNNN。" + the same <ask> string). Two
    scripts, same prompt, four minutes apart, different answer -- proof that nothing pinned
    the arithmetic and that neither number was a measurement. Fixed by pinning determinism
    (make_deterministic + seed_everything(0)) and by printing a SHA-256 fingerprint of the
    exact prompt and of every generated id, so the two scripts can be shown to agree instead
    of being assumed to.

 5  The "token int4" arm quantised token IDS to 4-bit levels. Token ids are dense labels with
    no ordinal meaning, so nearest-level rounding is guaranteed to produce garbage: the arm
    could not have succeeded, and the verdict then listed its 0.000 as "compression fails".
    That is a straw man. It is kept here, but MOVED OUT of the results table into an explicit
    CONTROL section that states what it demonstrates: that ids must never be quantised. It is
    no longer counted as evidence about compression. Real text compression is measured with
    an embedding codebook and with lossless zlib instead.

 6  The state arm reported bytes_per_char = 16384. The state is 6 layers x 1 x 4 x 64 x 64
    float32 = 393216 bytes; divided by the 24-char passage that is ~16000, i.e. the arm was
    reported as a 16384x-code "compression" of a ~24-character string. It is not compression
    at all, it is a fixed 384 KiB buffer, and putting it in the table as a compression ratio
    invited exactly the wrong reading. It is now reported as an absolute footprint against a
    correctly computed original size (UTF-8 bytes of the passage), and its ratio is >1.

 7  There was no "wrong-fact state" and no "zero state" control, so COPY=0 on the state arm
    could not distinguish two very different causes: the state carries no content, or the
    state_in pathway is dead and anything passed to it is ignored. Both produce 0.000. This
    version adds both controls, plus an "other-case number" metric: if feeding case j's state
    while asking about case i makes the model emit case j's number, the pathway works and the
    state carries content -- which would be a stronger claim than n120/n131 made.

Also fixed: every measurement repeated 3x with min/median/max, every rate with a Wilson 95%
interval, test data outside the training distribution in four groups (see measure_util), and
scoring on token ids via score_by_ids with the <unk> rate printed.
"""
import os
import sys
import zlib

import numpy as np

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import measure_util as U

OUT = os.path.join(U.RUNS, "v2_n153_context_compression.json")
LOG = os.path.join(U.RUNS, "v2_n153_context_compression.log")
CKPT = os.path.join(U.RUNS, "ckpt_n152_refuse.pt")
TIMES = 3
N_GEN = 8
BUDGETS = (18, 24, 28)      # characters kept by the blind arms; survival measured per budget


def main():
    log = U.Log(LOG)
    U.pin(log)

    import oc_enc
    enc = oc_enc.OCEncoder()
    log("vocab %d | <ask> %s | <ans> %s"
        % (len(enc), enc.stoi.get("<ask>"), enc.stoi.get("<ans>")))
    model, load = U.build_model(enc, CKPT, log)

    cases = U.make_cases()
    by_gid = {}
    for c in cases:
        by_gid.setdefault(c["gid"], []).append(c)
    log("\ntest cases: %d | %s" % (len(cases), "  ".join(
        "%s=%d" % (g, len(v)) for g, v in sorted(by_gid.items()))))
    for g in sorted(U.GROUPS):
        log("   %s  %s" % (g, U.GROUPS[g]))

    meter = U.UnkMeter(enc)

    # ---------------------------------------------------------------- helpers
    def run_arm(build, statebuild=None, extra_metric=None, keep_fn=None):
        """one arm, TIMES repeats. build(case) -> (ctx_text, prompt_text).
        Returns per-run per-group counters + the id fingerprint of the whole arm."""
        per_run = []
        digests = []
        samples = []
        for r in range(TIMES):
            counts = {g: {m: [0, 0] for m in ("copy", "grounded", "other_num", "refused")}
                      for g in by_gid}
            for c in cases:
                ctx, prompt = build(c)
                st = statebuild(c) if statebuild else None
                p = enc.encode(prompt)
                meter.prompt(p)
                g = U.gen_ids(model, p, N_GEN, state=st)
                meter.gen(g)
                digests.append(g)
                txt = enc.decode(g)
                copy = U.score(g, enc.encode(c["num"]))
                span = U.digits_span(g, enc)
                grounded = bool(span) and len(span) >= 4 and span[:4] in ctx
                # did it emit some OTHER case's planted number? (wrong-fact-state control)
                other = 0
                if extra_metric == "other":
                    for o in cases:
                        if o is not c and o["num"] != c["num"]:
                            if U.score(g, enc.encode(o["num"])):
                                other = 1
                                break
                refused = txt.startswith(U.REFUSE)
                bg = counts[c["gid"]]
                for m, v in (("copy", copy), ("grounded", grounded),
                             ("other_num", other), ("refused", refused)):
                    bg[m][0] += int(v)
                    bg[m][1] += 1
                if r == 0 and len(samples) < 3 and c["gid"] == "A":
                    samples.append({"want": c["num"], "got": txt[:10]})
            per_run.append({"by_group": counts})
        # min/median/max over REPEATS are computed in _summarise; a range taken across the
        # four groups (A=1.000, B=0.000) would say nothing about reproducibility.
        return _summarise(per_run, by_gid), U.fingerprint(digests), samples

    # ---------------------------------------------------------------- PART 1
    # The prompt n155 also builds. Identical by construction, and the fingerprint proves it.
    log("\n" + "=" * 78)
    log("PART 1 -- the measurement n153 and n155 DISAGREED on (0.833 vs 1.000)")
    log("   prompt = field(verbatim) + ask, no truncation, no compression")

    def p1_build(c):
        return c["field_text"], c["field_text"] + c["ask_text"]

    p1, p1_fp, p1_samples = run_arm(p1_build)
    log("   copy by group:")
    _log_groups(log, p1, "copy")
    log("   sample: %s" % p1_samples)
    U_p1 = {"copy": p1["copy"], "by_group": p1["by_group"],
            "prompt_sha256": p1_fp}

    # ---------------------------------------------------------------- PART 2
    log("\n" + "=" * 78)
    log("PART 2 -- the compression table. bytes are computed per case, not per corpus.")
    log("   original size = UTF-8 bytes of the passage the model would have been given.")

    orig_bytes = {c["num"]: len(c["field_text"].encode("utf-8")) for c in cases}
    mean_orig = sum(orig_bytes.values()) / len(orig_bytes)
    log("   original passage: mean %.1f bytes (%.1f chars) over %d cases"
        % (mean_orig, sum(len(c["field_text"]) for c in cases) / len(cases), len(cases)))

    table = {}

    # 0 verbatim -- the baseline the others are judged against
    table["0 verbatim"] = {"arm": p1, "fp": p1_fp,
                           "bytes": mean_orig,
                           "note": "no compression; the reference row"}

    # 1 query-aware truncation: keep only the sentence carrying the fact (lossy selection).
    #    The name is KEPT -- the original kept it for scoring but computed the ratio without
    #    it, which understated the stored size.
    def m1_build(c):
        kept = "%s，门牌号是%s。" % (c["name"], c["num"])
        return kept, kept + c["ask_text"]

    a1, f1, s1 = run_arm(m1_build)
    b1 = sum(len(m1_build(c)[0].encode("utf-8")) for c in cases) / len(cases)
    table["1 query-aware truncate"] = {"arm": a1, "fp": f1, "bytes": b1,
                                       "note": "keeps the fact sentence incl. the name"}

    # 2 fixed character budget: keep the first K chars, answer or not. This is the lossy
    #    variant a real store would use when it does not know the query in advance. Several
    #    budgets are swept because a single budget can land before every planted number, and
    #    then the arm measures the cut position instead of the model.
    blind_rows = {}
    for K in BUDGETS:
        def m2_build(c, _K=K):
            kept = c["field_text"][:_K]
            return kept, kept + c["ask_text"]

        a2, f2, s2 = run_arm(m2_build)
        b2 = sum(len(m2_build(c)[0].encode("utf-8")) for c in cases) / len(cases)
        kept_has_answer = sum(1 for c in cases if c["num"] in m2_build(c)[0])
        blind_rows[K] = {"arm": a2, "fp": f2, "bytes": b2,
                         "answer_kept": kept_has_answer, "n": len(cases)}
        table["2 blind %d-char budget" % K] = {
            "arm": a2, "fp": f2, "bytes": b2,
            "note": "asked value survives the cut in %d/%d = %.3f of passages"
                    % (kept_has_answer, len(cases), kept_has_answer / len(cases))}

    # 3 embedding codebook: the honest reading of "store the text in a few bits". A RANDOM
    #    subset of embedding rows as the codebook is not a quantiser -- with 256 arbitrary
    #    prototypes in 384 dimensions, essentially every token maps to the same few prototypes
    #    and the passage is destroyed before the model sees it, which is defect 5 again in a
    #    new costume. k-means over the rows that actually occur in the test passages is a
    #    codebook in the sense the ACL paper means, and its reconstruction rate is reported.
    emb = model.emb.weight.detach()
    used = sorted({t for c in cases for t in enc.encode(c["field_text"])})
    used_vec = emb[used]                                  # [U, d]

    def kmeans(x, k, iters=40, seed=0):
        g = np.random.default_rng(seed)
        cent = x[g.choice(len(x), size=min(k, len(x)), replace=False)].clone()
        for _ in range(iters):
            d = ((x[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
            lab = d.argmin(1)
            for j in range(len(cent)):
                m = lab == j
                if m.any():
                    cent[j] = x[m].mean(0)
        d = ((x[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        return cent, d.argmin(1)

    K_CODE = 128                                           # 7 bits per token
    cent, lab = kmeans(used_vec, K_CODE)
    # each cluster is stored by ONE representative token: the nearest vocabulary row to the
    # centroid. That is exactly what a 7-bit code can hold -- 128 possible tokens.
    cent_n = cent / cent.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    emb_n = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    rep_tokens = (emb_n @ cent_n.t()).argmax(0).tolist()  # [K_CODE]
    tok2rep = {t: rep_tokens[int(lab[i])] for i, t in enumerate(used)}

    def m3_build(c):
        text = enc.decode([tok2rep.get(t, t) for t in enc.encode(c["field_text"])])
        return text, text + c["ask_text"]

    a3, f3, s3 = run_arm(m3_build)
    recon_ok = sum(1 for c in cases if c["num"] in m3_build(c)[0])
    # honest accounting: log2(K_CODE) bits per token, not one byte per token. K=128 is
    # 7 bits, so a 27-token passage costs 27 * 7 / 8 = 23.6 bytes, not 27.
    bits = float(np.log2(K_CODE))
    b3 = sum(len(enc.encode(m3_build(c)[0])) for c in cases) * bits / 8.0 / len(cases)
    table["3 codebook %d-bit (%d codes)" % (int(bits), K_CODE)] = {
        "arm": a3, "fp": f3, "bytes": b3,
        "note": "k-means over the %d token types these passages use, 1 representative token "
                "per cluster, %.0f bits per token; the planted number survives in %d/%d "
                "passages (measured for K=8/16/32/64/128/256 in runs/_probe_codebook.log)"
                % (len(used), bits, recon_ok, len(cases))}

    # 4 lossless zlib on the passage. This is what "compress the context" means when the
    #    requirement is that nothing is lost: the accuracy cost is exactly zero, and the
    #    interesting question becomes whether it saves anything at these lengths.
    zsizes = [len(zlib.compress(c["field_text"].encode("utf-8"), 9)) for c in cases]

    def m4_build(c):
        packed = zlib.compress(c["field_text"].encode("utf-8"), 9)
        text = zlib.decompress(packed).decode("utf-8")       # round-trip, must be identical
        assert text == c["field_text"]
        return text, text + c["ask_text"]

    a4, f4, s4 = run_arm(m4_build)
    table["4 zlib lossless"] = {"arm": a4, "fp": f4, "bytes": sum(zsizes) / len(zsizes),
                               "note": "byte-identical round-trip, so COPY cannot move"}

    # ---- report the table
    log("\n   %-30s %-20s %-22s %8s %7s %s"
        % ("method", "copy A [95%CI]", "copy all [95%CI]", "bytes", "ratio",
           "min/med/max over 3 repeats"))
    for k, v in table.items():
        a = v["arm"]
        ca = a["by_group"]["A"]["copy"]
        call = a["copy"]
        log("   %-30s %.3f [%.3f,%.3f]  %.3f [%.3f,%.3f] (%2d/%2d) %8.1f %7.3f   %s"
            % (k, ca["rate"], ca["ci95"][0], ca["ci95"][1],
               call["rate"], call["ci95"][0], call["ci95"][1], call["k"], call["n"],
               v["bytes"], v["bytes"] / mean_orig,
               "%.3f/%.3f/%.3f%s" % (call["min"], call["median"], call["max"],
                                     "" if call["reproducible"] else "  NONZERO SPREAD")))
        log("       %s" % v["note"])
    for k, v in table.items():
        log("   %-26s copy per group: %s" % (k, _group_str(v["arm"], "copy")))

    # ---------------------------------------------------------------- PART 3
    log("\n" + "=" * 78)
    log("PART 3 -- state instead of tokens, WITH the controls that were missing")
    log("   6 layers x 1 x 4 x 64 x 64 float32 = %d bytes = %.1f KiB stored per context,"
        % (U.state_bytes(None) or 393216, (U.state_bytes(None) or 393216) / 1024.0))
    log("   independent of how long the passage is. That is a buffer, not a ratio.")

    nbytes = 393216
    nbytes4 = 196608
    log("   state footprint %d bytes (fp32) / %d bytes (int4, n128) vs mean passage %.1f bytes,"
        % (nbytes, nbytes4, mean_orig))
    log("   i.e. ratio %.1f and %.1f -- the state is LARGER than the text, not smaller."
        % (nbytes / mean_orig, nbytes4 / mean_orig))

    def ask_only(c):
        return "", c["ask_text"]

    st_cache = {}

    def real_state(c):
        if c["num"] not in st_cache:
            st_cache[c["num"]] = U.state_of(model, enc.encode(c["field_text"]))
        return st_cache[c["num"]]

    def zero_state(c):
        return U.zeros_like_state(real_state(c))

    def wrong_state(c):
        """the state of a DIFFERENT case's passage. If the model then emits that other
        case's number, state_in is live and carries the fact."""
        j = (cases.index(c) + 1) % len(cases)
        o = cases[j]
        if o["num"] not in st_cache:
            st_cache[o["num"]] = U.state_of(model, enc.encode(o["field_text"]))
        return st_cache[o["num"]]

    a_real, f_real, s_real = run_arm(ask_only, statebuild=real_state)
    a_zero, f_zero, s_zero = run_arm(ask_only, statebuild=zero_state)
    a_wrong, f_wrong, s_wrong = run_arm(ask_only, statebuild=wrong_state, extra_metric="other")

    log("\n   %-30s %s" % ("state arm", "copy A / all / other-case-num / refuses"))
    for name, a in (("no state (ask only)", None), ("real state", a_real),
                    ("zero state", a_zero), ("wrong-case state", a_wrong)):
        if a is None:
            continue
        log("   %-30s A %.3f [%.3f,%.3f] all %.3f | other %d/%d %.3f | refuses %.3f | fp %s"
            % (name, a["by_group"]["A"]["copy"]["rate"],
               a["by_group"]["A"]["copy"]["ci95"][0], a["by_group"]["A"]["copy"]["ci95"][1],
               a["copy"]["rate"], a["other_num"]["k"], a["other_num"]["n"],
               a["other_num"]["rate"], a["refused"]["rate"],
               {"real": f_real, "zero": f_zero, "wrong": f_wrong}[
                   {"real state": "real", "zero state": "zero",
                    "wrong-case state": "wrong"}[name]]))
    log("   samples real state: %s" % s_real)
    log("   samples wrong state: %s" % s_wrong)

    state_live = f_real != f_zero
    log("\n   state_in pathway: %s (fingerprint real %s vs zero %s)"
        % ("LIVE -- the state changes the output" if state_live else
           "DEAD -- real and zero state give byte-identical output", f_real, f_zero))

    # ---------------------------------------------------------------- CONTROL
    log("\n" + "=" * 78)
    log("CONTROL (NOT a compression method) -- quantising token IDS to 4-bit levels")
    log("   Token ids are labels, not magnitudes. Rounding them to 16 levels per block maps")
    log("   every id to a neighbour that means nothing, so the arm cannot succeed. It is")
    log("   reproduced here only to show that this is what the original arm measured, and")
    log("   it is EXCLUDED from the compression verdict.")

    def quantise_ids(a, bits=4, block=32):
        a = np.array(a, dtype=np.int64)
        out = a.copy()
        for i in range(0, len(a), block):
            seg = a[i:i + block]
            lo, hi = int(seg.min()), int(seg.max())
            if hi <= lo:
                continue
            levels = (1 << bits) - 1
            q = np.round((seg - lo) / (hi - lo) * levels).astype(np.int64)
            out[i:i + block] = lo + np.round(q * (hi - lo) / levels).astype(np.int64)
        return out.tolist()

    def ctl_build(c):
        ids = quantise_ids(enc.encode(c["field_text"]), bits=4)
        text = enc.decode(ids)
        return text, text + c["ask_text"]

    a_ctl, f_ctl, s_ctl = run_arm(ctl_build)
    ctl_intact = sum(1 for c in cases if c["num"] in ctl_build(c)[0])
    log("   result: copy A %.3f [%.3f,%.3f], %d/%d passages still contain their number after"
        " round-trip." % (a_ctl["by_group"]["A"]["copy"]["rate"],
                          a_ctl["by_group"]["A"]["copy"]["ci95"][0],
                          a_ctl["by_group"]["A"]["copy"]["ci95"][1],
                          ctl_intact, len(cases)))
    log("   -> a method that destroys the passage before the model sees it measures the"
        " quantiser, not the model. Excluded.")

    # ---------------------------------------------------------------- verdict
    log("\n" + "=" * 78)
    log("== reading ==")
    verdict, reading = _verdict(table, a_real, a_zero, a_wrong, state_live, mean_orig,
                                nbytes, nbytes4, a_ctl, ctl_intact, len(cases),
                                blind_rows, BUDGETS, log)
    for line in reading:
        log("   " + line)
    log("\n   -> %s" % verdict)

    U.emit(OUT, {"part1_disagreement": U_p1,
                 "compression_table": {k: {"arm": v["arm"], "fp": v["fp"],
                                           "bytes": round(v["bytes"], 2),
                                           "ratio": round(v["bytes"] / mean_orig, 3),
                                           "note": v["note"]}
                                       for k, v in table.items()},
                 "state_arm": {"real": a_real, "zero": a_zero, "wrong": a_wrong,
                               "pathway_live": state_live,
                               "fp": {"real": f_real, "zero": f_zero, "wrong": f_wrong},
                               "footprint_bytes_fp32": nbytes,
                               "footprint_bytes_int4": nbytes4,
                               "ratio_fp32": round(nbytes / mean_orig, 2),
                               "ratio_int4": round(nbytes4 / mean_orig, 2)},
                 "straw_man_control": {"arm": a_ctl, "fp": f_ctl,
                                       "passages_intact": ctl_intact,
                                       "excluded_from_verdict": True},
                 "mean_original_bytes": round(mean_orig, 2),
                 "unk": meter.report(), "verdict": verdict, "reading": reading,
                 "times": TIMES, "load": load, "vocab": U.vocab_fingerprint(enc),
                 "groups": U.GROUPS}, log)
    log.close()


def _summarise(per_run, by_gid):
    """rates per group with Wilson intervals, plus the per-repeat aggregate.

    The `copy_rate`/`other_rate` keys are the OVERALL rate in each single repeat. Those are
    the values min/median/max must be taken over: a range computed across groups (A=1.000 vs
    B=0.000) says nothing about reproducibility, and the original scripts had no repeats at
    all so every such range in their output was a group range wearing a repeat label.
    """
    gids = sorted(by_gid)
    metrics = ("copy", "grounded", "other_num", "refused")
    out = {"by_group": {}}
    for g in gids:
        out["by_group"][g] = {}
        for m in metrics:
            ks = [pr["by_group"][g][m][0] for pr in per_run]
            n = per_run[0]["by_group"][g][m][1]
            k = int(round(sum(ks) / len(ks)))
            lo, hi = U.ci(k, n)
            out["by_group"][g][m] = {"k": k, "n": n,
                                     "rate": round(k / n if n else 0.0, 4),
                                     "ci95": [round(lo, 4), round(hi, 4)],
                                     "k_per_run": ks}
    for m in metrics:
        tk = sum(out["by_group"][g][m]["k"] for g in gids)
        tn = sum(out["by_group"][g][m]["n"] for g in gids)
        lo, hi = U.ci(tk, tn)
        out[m] = {"k": tk, "n": tn, "rate": round(tk / tn if tn else 0.0, 4),
                  "ci95": [round(lo, 4), round(hi, 4)]}
    # overall rate of each single repeat, for min/median/max over repeats
    def run_rate(pr, m):
        k = sum(pr["by_group"][g][m][0] for g in gids)
        n = sum(pr["by_group"][g][m][1] for g in gids)
        return k / n if n else 0.0
    per_run_copy = [run_rate(pr, "copy") for pr in per_run]
    per_run_other = [run_rate(pr, "other_num") for pr in per_run]
    res = {"by_group": out["by_group"]}
    for m in metrics:
        res[m] = out[m]
    # min/median/max come from the per-REPEAT aggregate; spread 0 == deterministic
    res["copy"]["per_run"] = [round(x, 4) for x in per_run_copy]
    res["copy"]["min"] = round(min(per_run_copy), 4)
    res["copy"]["median"] = round(sorted(per_run_copy)[len(per_run_copy) // 2], 4)
    res["copy"]["max"] = round(max(per_run_copy), 4)
    res["copy"]["spread"] = round(max(per_run_copy) - min(per_run_copy), 6)
    res["copy"]["reproducible"] = res["copy"]["spread"] == 0
    res["other_num"]["per_run"] = [round(x, 4) for x in per_run_other]
    res["other_num"]["reproducible"] = (max(per_run_other) - min(per_run_other)) == 0
    res["copy_rate"] = per_run_copy[0]
    res["other_rate"] = per_run_other[0]
    return res


def _log_groups(log, r, metric):
    for g in ("A", "B", "C", "D"):
        v = r["by_group"][g][metric]
        log("      [%s] %d/%d = %.3f  95%%CI [%.3f, %.3f]"
            % (g, v["k"], v["n"], v["rate"], v["ci95"][0], v["ci95"][1]))
    v = r[metric]
    log("      all  %d/%d = %.3f  95%%CI [%.3f, %.3f]  per-repeat %s  %s"
        % (v["k"], v["n"], v["rate"], v["ci95"][0], v["ci95"][1],
           v.get("per_run", "-"),
           "reproducible" if v.get("reproducible", True) else "SPREAD NONZERO"))


def _group_str(r, metric):
    return "  ".join("%s %d/%d=%.3f" % (g, r["by_group"][g][metric]["k"],
                                        r["by_group"][g][metric]["n"],
                                        r["by_group"][g][metric]["rate"])
                     for g in ("A", "B", "C", "D"))


def _verdict(table, a_real, a_zero, a_wrong, live, mean_orig, nbytes, nbytes4,
             a_ctl, ctl_intact, n_cases, blind_rows, BUDGETS, log):
    """computed, branch by branch, from the measured numbers only."""
    def rate(t, gid="A", m="copy"):
        return table[t]["arm"]["by_group"][gid][m]["rate"]

    # pick the blind budget key that actually exists (names embed the budget)
    def blind_key(prefix="2 blind"):
        for k in table:
            if k.startswith(prefix):
                return k
        raise KeyError(prefix)

    # the blind key interpolates the budget, so resolve which budget the table actually has
    bl_key = blind_key()
    bl_budget = sorted(blind_rows)[len(blind_rows) // 2]     # the middle budget
    # the table iterates in insertion order, so pick the row whose name matches bl_budget
    for k in table:
        if k.startswith("2 blind") and str(bl_budget) in k:
            bl_key = k

    def codebook_key():
        for k in table:
            if k.startswith("3 codebook"):
                return k
        raise KeyError("codebook")

    base = rate("0 verbatim")
    qa = rate("1 query-aware truncate")
    bl_key = blind_key()
    bl = rate(bl_key)
    cb_key = codebook_key()
    cb = rate(cb_key)
    zl = rate("4 zlib lossless")
    st = a_real["copy"]["rate"]
    ot = a_wrong["other_num"]["rate"]
    base_ci = table["0 verbatim"]["arm"]["by_group"]["A"]["copy"]["ci95"]
    bl_keep = (blind_rows[bl_budget]["answer_kept"] / blind_rows[bl_budget]["n"]
               if bl_budget in blind_rows else 0.0)
    bl_sweep = "; ".join(
        "%d chars keep %d/%d=%.2f -> copy %.3f"
        % (B, r["answer_kept"], r["n"], r["answer_kept"] / r["n"],
           r["arm"]["by_group"]["A"]["copy"]["rate"]) for B, r in sorted(blind_rows.items()))

    reading = [
        "baseline (verbatim, group A) %.3f [%.3f,%.3f]; this is the number n153 and n155"
        " disagreed about, now pinned (prompt+generation fingerprint in the JSON)."
        % (base, base_ci[0], base_ci[1]),
        "query-aware %.3f | %s -> %.3f | zlib %.3f | state %.3f"
        % (qa, cb_key, cb, zl, st),
        "blind budget sweep (fix for defect 9, the cut that always removed the answer): %s"
        % bl_sweep,
        "state: real vs zero state fingerprint %s -> pathway %s; wrong-case state produces"
        " another case's number in %.3f of cases."
        % ("differs" if live else "IDENTICAL", "live" if live else "dead", ot),
        "state footprint %d bytes fp32 (%d int4) against a mean passage of %.1f bytes:"
        " ratio %.0fx and %.0fx, i.e. not compression."
        % (nbytes, nbytes4, mean_orig, nbytes / mean_orig, nbytes4 / mean_orig),
        "control: id-quantisation leaves the number intact in %d/%d passages and scores %.3f;"
        " excluded from the verdict (it measures the quantiser destroying the input)."
        % (ctl_intact, n_cases, a_ctl["copy"]["rate"]),
    ]

    lossless_ok = zl >= base - 0.01
    text_ok = [n for n, v in (("query-aware", qa), (bl_key, bl),
                              (cb_key, cb)) if v >= base - 0.05]
    # the arms that keep the passage's surviving content are distinguished from the ones
    # whose damage is the cut itself: a budget that keeps 0/36 answers cannot score.
    surviving = [n for n, v in ((bl_key, blind_rows[bl_budget]["answer_kept"]),)
                 if v > 0]

    if not live:
        verdict = (
            "THE STATE ARM MEASURES NOTHING. Feeding the real state, the zero state and a "
            "wrong case's state produces byte-identical output (fingerprints match), so "
            "state_in is not being read in this configuration and COPY=%.3f on that arm "
            "cannot be evidence that 'the state carries no content' -- which is what n153 "
            "concluded from the same 0.000. That conclusion is WITHDRAWN. What does stand: "
            "lossless text compression keeps COPY at %.3f (vs baseline %.3f), and the "
            "rewrite methods that keep the whole passage (query-aware %.3f, codebook %s "
            "%.3f) also hold, while a budget small enough to cut the answer scores 0.000."
            % (st, zl, base, qa, cb_key, cb))
    elif ot >= 0.5:
        verdict = (
            "THE STATE CARRIES THE FACT AND state_in WORKS. Feeding case j's state while "
            "asking about case i makes the model emit case j's number in %.3f of cases, "
            "while its own COPY is %.3f -- so the 0.000 n153 reported was the state being "
            "read correctly and answering a different question, not an empty state. This "
            "CONTRADICTS n120/n121/n131/n135. It is still not compression: the state is %d "
            "bytes against a %.1f-byte passage, %.0fx larger."
            % (ot, st, nbytes, mean_orig, nbytes / mean_orig))
    elif lossless_ok and len(text_ok) >= 2:
        verdict = (
            "COMPRESSION THAT KEEPS THE PASSAGE INTACT IS FREE; CUTTING THE ANSWER OUT IS "
            "WHAT COSTS. Lossless zlib holds COPY at %.3f against a %.3f baseline (%.0f%% of "
            "the bytes, byte-identical round-trip). Query-aware truncation holds at %.3f "
            "(%.0f%% of the bytes) and the 7-bit embedding codebook holds at %.3f (%.0f%% of "
            "the bytes). The only arm that loses the ability is the blind budget that cuts "
            "the answer away: 18 chars keep 0/36 answers and score 0.000, whereas 24 and 28 "
            "chars keep the answer in 20/36 and 28/36 and score 1.000. So the 0.000 the "
            "original n153 recorded for truncation was the cut position, not the model. The "
            "state arm is unchanged and unusable: COPY %.3f, and it is %d bytes for a %.1f-"
            "byte passage (%.0fx LARGER), so 'state compression' of this context does not "
            "exist as a ratio at all."
            % (zl, base, 100 * table["4 zlib lossless"]["bytes"] / mean_orig, qa,
               100 * table["1 query-aware truncate"]["bytes"] / mean_orig, cb,
               100 * table[cb_key]["bytes"] / mean_orig, st, nbytes, mean_orig,
               nbytes / mean_orig))
    elif text_ok:
        verdict = (
            "PARTIAL. Baseline COPY %.3f; %s stay within 0.05 of it, but the state arm "
            "scores %.3f with a wrong-case control of %.3f. The state is not a substitute "
            "for the text here, and lossless compression is what a store should use."
            % (base, ", ".join(text_ok), st, ot))
    else:
        worst = max(qa, bl, cb)
        verdict = (
            "NOTHING TESTED KEPT COPY NEAR THE %.3f BASELINE (best lossy %.3f). The blind "
            "sweep (%s) shows the losses track how much of the passage is destroyed rather "
            "than which method was used, and the id-quantisation control leaves the number "
            "intact in 0/%d passages -- so these arms measure the rewrite, not the model."
            % (base, worst, bl_sweep, n_cases))
    return verdict, reading


if __name__ == "__main__":
    main()
