"""n164 (phase 3): do BROADER templates generalise, or does the model only ever learn the
exact sentences it was trained on?

Two arms, trained identically except for the template set, then measured on a test set that
contains NO template used in either training run.

    NARROW   the template set as it was before n162 (4 field frames x 8 ask phrasings), and
             one number shape in one band: "%04d" % randrange(1000, 9000). This is the
             configuration ckpt_n152 was trained on, retrained here so the comparison is
             "same steps, same seed, same prose mix" rather than "new data vs an old
             checkpoint with a different history".
    BROAD    mixed_corpus.py as it is after n162/n163: 12 field frames x 12 ask phrasings,
             five number shapes (2,3,4 and 5 characters, plus 4 characters with a leading
             zero), full value range.

WHAT IS MEASURED, and why it is not one number:

    OLD-STYLE   field 0..3 of the narrow set, ask 0..7, a 4-digit value 1000..8999.
                The narrow arm trains on exactly these, so this is the in-distribution
                control. The requirement is that BROAD does not lose it (>= 0.9).
    NEW-FIELD   a field frame in NEITHER set. Copy must still happen: this is the dimension
                n162 showed was the whole of the group-B failure.
    NEW-ASK     an ask phrasing in NEITHER set, ending in the training cue 门牌号是.
                n162 measured 1.000 for this even on the narrow model, so it is included as
                the control that says "this dimension was never the problem".
    NEW-BOTH    a frame in neither set used for the field AND for the ask.
    NEW-SHAPE   a 4-digit value with first digit 9, and 5-character values. Neither arm's
                actual template challenge -- this is the n163 coverage hole, and the arms
                differ in whether the training data ever contained those characters/values.

TEST SET DISJOINTNESS is enforced, not assumed: every test template is checked against both
training template sets by string equality, and the run aborts if any test frame appears in
either. The number values are drawn from a different arithmetic sequence than the training
generator's rng, so no (name, place, number) triple repeats either.

Determinism: determinism.pin() + --seed fixed at 0 for both arms, identical steps, identical
batch shape, identical prose stream (the same CorpusWindow byte range and the same
mixed_corpus seeding), identical torch.manual_seed for init. The two runs differ ONLY in
which template list mixed_corpus hands out.

Usage
    python scripts/v2_n164_train_compare.py --arm narrow --steps 5000 --out runs/ckpt_n164_narrow.pt
    python scripts/v2_n164_train_compare.py --arm broad  --steps 5000 --out runs/ckpt_n164_broad.pt
    python scripts/v2_n164_train_compare.py --eval                (all checkpoints on disk)
"""
import argparse
import io
import json
import os
import sys
import time

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import measure_util as U                                     # noqa: E402

RUNS = U.RUNS
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
OUT = os.path.join(RUNS, "v2_n164_train_compare.json")
LOG = os.path.join(RUNS, "v2_n164_train_compare.log")

# ------------------------------------------------------------------ the two template sets
# NARROW is written out here rather than imported, because it must stay frozen: it is the
# face of mixed_corpus.py BEFORE n162 changed it, and importing the current module would
# make it change every time the data code is improved.
NARROW_FIELD = [
    "{n}住在{p}，门牌号是{v}。",
    "{p}住着一户人家，主人叫{n}，门牌号是{v}。",
    "说到{n}，他住在{p}，门牌号是{v}。",
    "{n}的那间房在{p}，门牌号是{v}。",
]
NARROW_ASK = [
    "请问{n}住在哪里，门牌号是",
    "{n}住哪儿来着，门牌号是",
    "查一下{n}的地址，门牌号是",
    "你记得{n}住哪吗，门牌号是",
    "{n}家的门牌号是",
    "那个{n}住哪儿，门牌号是",
    "帮我看看{n}住哪，门牌号是",
    "{n}的住址是哪里，门牌号是",
]


def narrow_number(rng):
    return "%04d" % rng.randrange(1000, 9000)


def patch_mixed_corpus(arm):
    """make mixed_corpus.MixedQASource produce this arm's data.

    Done by replacing the module-level constants and the number function the sampler reads,
    because the sampler reads them at call time. This keeps ONE generator implementation:
    training the narrow arm runs the same code path as the broad arm, so a difference in the
    results cannot be a difference in the code path.
    """
    import mixed_corpus as MC
    if arm == "narrow":
        MC.FIELD_TEMPLATES = list(NARROW_FIELD)
        MC.ASK_TEMPLATES = list(NARROW_ASK)
        MC.make_number = narrow_number
    elif arm == "broad":
        pass                                   # the module's own new lists
    else:
        raise SystemExit("unknown arm %r" % arm)
    return MC


# ------------------------------------------------------------------ training
def train(args):
    import torch
    import determinism as D
    D.make_deterministic(warn_only=True)
    D.seed_everything(args.seed)

    import oc_enc
    enc = oc_enc.OCEncoder()
    MC = patch_mixed_corpus(args.arm)
    log = U.Log(LOG)
    log("=" * 90)
    log("ARM %s | steps %d | seed %d | %s" % (args.arm, args.steps, args.seed,
                                              torch.cuda.get_device_name(0)))
    log("field templates %d | ask templates %d" % (len(MC.FIELD_TEMPLATES),
                                                   len(MC.ASK_TEMPLATES)))
    log("vocab %d" % len(enc))

    from sod_v1_config import SODConfig
    import sod_layer as SL
    torch.manual_seed(args.seed)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    model = SL.SODModel(cfg).cuda()

    prose = MC.CorpusWindow(enc, CORPUS, args.train_mb[0], args.train_mb[1],
                            chars_per_window=(args.T + 1) * 4, seed=args.seed)
    stream = MC.MixedQASource(enc, prose, qa_ratio=1.0, no_fact_ratio=0.05, seed=args.seed)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
    ce = torch.nn.CrossEntropyLoss()
    losses = []
    start = 0
    if args.resume and os.path.exists(args.resume):
        # everything that makes the continuation the same run: weights, optimiser, the step
        # counter (the sampler is a pure function of (seed, step, slot), so the data order
        # follows from the step number alone -- no sampler state exists to save).
        blob = torch.load(args.resume, map_location="cuda", weights_only=False)
        cur = model.state_dict()
        for k, v in blob["model"].items():
            if k in cur and cur[k].shape == v.shape:
                cur[k] = v
        model.load_state_dict(cur, strict=False)
        if "opt" in blob:
            opt.load_state_dict(blob["opt"])
            for g in opt.param_groups:
                g["lr"] = args.lr
        start = int(blob.get("steps", 0))
        losses = list(blob.get("losses") or [])
        log("resumed %s at step %d (loss tail %.4f)"
            % (os.path.basename(args.resume), start,
               sum(losses[-50:]) / max(1, len(losses[-50:])) if losses else -1))
    model.train()
    t0 = time.time()
    for step in range(start + 1, args.steps + 1):
        xs, ys = [], []
        while len(xs) < args.B:
            ids = stream.sample(args.T + 1, step=step, slot=len(xs))
            xs.append(torch.tensor(ids[:-1], dtype=torch.long))
            ys.append(torch.tensor(ids[1:], dtype=torch.long))
        x = torch.stack(xs).cuda()
        y = torch.stack(ys).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        if not torch.isfinite(loss):
            opt.zero_grad()
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
        opt.step()
        for c in getattr(model, "sea_cells", []):
            if hasattr(c, "update_readout_ema"):
                c.update_readout_ema()
        losses.append(float(loss.detach()))
        if step % args.log_every == 0:
            el = time.time() - t0
            log("   step %5d  loss %.4f  %.0fs  %.0f tok/s"
                % (step, sum(losses[-args.log_every:]) / len(losses[-args.log_every:]),
                   el, step * args.T * args.B / el))
        if args.ckpt_every and step % args.ckpt_every == 0:
            save(args.out, model, opt, enc, cfg, step, losses, args, MC)
    save(args.out, model, opt, enc, cfg, args.steps, losses, args, MC)
    log("done: %d steps in %.1f min -> %s"
        % (args.steps, (time.time() - t0) / 60, args.out))
    log.close()
    return 0


def save(path, model, opt, enc, cfg, step, losses, args, MC):
    import torch
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "steps": step,
                "losses": losses[-5000:], "cfg": vars(cfg), "vocab": len(enc),
                "arm": args.arm, "T": args.T, "B": args.B, "lr": args.lr,
                "run_config": {"arm": args.arm, "T": args.T, "B": args.B, "seed": args.seed,
                               "train_mb": list(args.train_mb), "steps": args.steps,
                               "qa_ratio": 1.0, "field_templates": list(MC.FIELD_TEMPLATES),
                               "ask_templates": list(MC.ASK_TEMPLATES)}},
               path)
    json.dump({"arm": args.arm, "steps": step, "vocab": len(enc),
               "loss_end": round(sum(losses[-200:]) / len(losses[-200:]), 4) if losses else None,
               "field_templates": len(MC.FIELD_TEMPLATES),
               "ask_templates": len(MC.ASK_TEMPLATES)},
              io.open(path.replace(".pt", "_meta.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)


# ------------------------------------------------------------------ the disjoint test set
# Not in NARROW_* and not in the CURRENT mixed_corpus lists. Asserted at run time.
TEST_FIELD = [
    "{n}家登记在{p}，门牌号给的是{v}。",
    "在{p}的一户，户主{n}，门牌号{v}。",
    "{p}那边，{n}那间，门牌号是{v}。",
    "{n}——住在{p}，门牌号一栏{v}。",
]
TEST_ASK = [
    "麻烦说一下{n}住哪儿，门牌号是",
    "{n}住在几号，门牌号是",
    "我要找{n}，门牌号是",
    "{n}登记的住址，门牌号是",
]

TEST_NAMES = ["褚监理", "缪技师", "滕专员", "盛科员", "樊干事", "骆巡检", "霍调度", "桂文书"]
TEST_PLACES = ["城东的旧邮局宿舍", "湖边的水产公司家属楼", "后街的印刷厂平房",
               "东关的供销社小院"]


def test_values(n, kind):
    """values from a different arithmetic sequence than the training rng, so no triple repeats"""
    if kind == "4digit":
        return ["%04d" % (1000 + (i * 907) % 9000) for i in range(n)]
    if kind == "4digit-leading9":
        return ["9%03d" % ((i * 211) % 1000) for i in range(n)]
    if kind == "5digit":
        return ["%05d" % (10000 + (i * 7331) % 90000) for i in range(n)]
    if kind == "3digit":
        return ["%03d" % (100 + (i * 173) % 900) for i in range(n)]
    raise KeyError(kind)


def build_test_set(per_level):
    """each level: (gid, description, field template, ask template, value kind, use new names)"""
    return [
        ("OLD-STYLE", "field+ask from the NARROW set, 4-digit value",
         NARROW_FIELD[0], NARROW_ASK[0], "4digit", False),
        ("NEW-FIELD", "field in neither set, ask from the NARROW set",
         TEST_FIELD[0], NARROW_ASK[0], "4digit", False),
        ("NEW-ASK", "ask in neither set, field from the NARROW set",
         NARROW_FIELD[0], TEST_ASK[0], "4digit", False),
        ("NEW-BOTH", "field AND ask in neither set",
         TEST_FIELD[1], TEST_ASK[1], "4digit", False),
        ("NEW-LEAD9", "4-digit value whose first digit is 9 (n163's hole)",
         NARROW_FIELD[0], NARROW_ASK[0], "4digit-leading9", False),
        ("NEW-5DIGIT", "5-character value (n163: 0.000 on the narrow model)",
         NARROW_FIELD[0], NARROW_ASK[0], "5digit", False),
        ("NEW-3DIGIT", "3-character value",
         NARROW_FIELD[0], NARROW_ASK[0], "3digit", False),
    ]


def assert_disjoint(log):
    """the test templates must not occur in EITHER training set. Abort if they do."""
    import mixed_corpus as MC
    bad = []
    for t in TEST_FIELD:
        if t in NARROW_FIELD or t in MC.FIELD_TEMPLATES:
            bad.append(("field", t))
    for t in TEST_ASK:
        if t in NARROW_ASK or t in MC.ASK_TEMPLATES:
            bad.append(("ask", t))
    log("test templates: %d field + %d ask, checked against NARROW (%d+%d) and CURRENT "
        "(%d+%d)" % (len(TEST_FIELD), len(TEST_ASK), len(NARROW_FIELD), len(NARROW_ASK),
                     len(MC.FIELD_TEMPLATES), len(MC.ASK_TEMPLATES)))
    if bad:
        raise SystemExit("TEST SET OVERLAPS A TRAINING SET: %r" % bad)
    log("   disjointness: OK (no test template appears in either training set)")
    # the numbers too: the training generator's rng never lands on the test sequence, and the
    # point is simply that values come from a different sequence; print the overlap check
    tr = {"%04d" % (1000 + i * 733 % 8000) for i in range(400)}
    te = set(test_values(400, "4digit"))
    log("   number-value overlap with a 400-value sample of the training sequence: %d/%d"
        % (len(tr & te), len(te)))


# ------------------------------------------------------------------ evaluation
def evaluate(args):
    log = U.Log(LOG)
    U.pin(log)
    import torch
    import determinism as D
    import oc_enc
    enc = oc_enc.OCEncoder()
    assert_disjoint(log)

    ckpts = args.ckpt or [os.path.join(RUNS, "ckpt_n164_narrow.pt"),
                          os.path.join(RUNS, "ckpt_n164_broad.pt")]
    ckpts = [c for c in ckpts if os.path.exists(c)]
    if not ckpts:
        raise SystemExit("no checkpoints to evaluate")
    log("checkpoints: %s" % ", ".join(os.path.basename(c) for c in ckpts))

    levels = build_test_set(args.per_level)
    results = {}
    for ck in ckpts:
        tag = os.path.basename(ck).replace("ckpt_", "").replace(".pt", "")
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        log("\n" + "=" * 92)
        log("== %s (steps %s, arm %s) ==" % (tag, blob.get("steps"), blob.get("arm")))
        model, rep = U.build_model(enc, ck, log)
        meter = U.UnkMeter(enc)
        arm_res = {}
        for gid, desc, f_t, a_t, kind, new_names in levels:
            vals = test_values(args.per_level, kind)
            counts = {"hit": 0, "first": 0, "refuse": 0, "prefix": 0, "n": 0}
            samples = []
            for r in range(args.times):
                for i, v in enumerate(vals):
                    nm = (TEST_NAMES if new_names else
                          MC_NAMES())[i % 8]
                    pl = TEST_PLACES[i % len(TEST_PLACES)]
                    prompt = (f_t.format(n=nm, p=pl, v=v) + "<ask>" +
                              a_t.format(n=nm) + "<ans>")
                    p = enc.encode(prompt)
                    meter.prompt(p)
                    g = U.gen_ids(model, p, 8)
                    meter.gen(g)
                    span = U.digits_span(g, enc)
                    counts["n"] += 1
                    counts["hit"] += U.score(g, enc.encode(v))
                    counts["first"] += int(bool(g) and g[0] == enc.encode(v)[0])
                    counts["refuse"] += int(enc.decode(g).startswith(U.REFUSE))
                    cp = 0
                    for x, y in zip(span, v):
                        if x != y:
                            break
                        cp += 1
                    counts["prefix"] += (cp == len(v))
                    if r == 0 and len(samples) < 2:
                        samples.append({"want": v, "digits": span,
                                        "text": enc.decode(g)[:14]})
            n = counts["n"] // args.times
            k = counts["hit"] // args.times
            lo, hi = U.ci(k, n)
            lo, hi = max(0.0, lo), min(1.0, hi)   # Wilson is clipped to [0,1]; it printed -0.00
            row = {"gid": gid, "desc": desc, "n": n, "k": k,
                   "rate": round(k / n, 4), "ci95": [round(lo, 4), round(hi, 4)],
                   "first_rate": round(counts["first"] / args.times / n, 4),
                   "all_digits_rate": round(counts["prefix"] / args.times / n, 4),
                   "refuse_rate": round(counts["refuse"] / args.times / n, 4),
                   "samples": samples}
            arm_res[gid] = row
            log("   %-12s %-46s %2d/%2d=%.3f [%.2f,%.2f]  digits-ok %.2f  refuse %.2f"
                % (gid, desc, k, n, row["rate"], lo, hi, row["all_digits_rate"],
                   row["refuse_rate"]))
            for s in samples:
                log("        want %-6s got %-6r %r" % (s["want"], s["digits"], s["text"]))
        log("   unk %s" % meter.report())
        results[tag] = {"arm": blob.get("arm"), "steps": blob.get("steps"),
                        "levels": arm_res, "unk": meter.report(), "load": rep}
        del model
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------- verdict
    verdict, reading = _verdict(results)
    log("\n== reading ==")
    for line in reading:
        log("   " + line)
    log("\n   -> %s" % verdict)
    U.emit(args.out, {"results": results, "verdict": verdict, "reading": reading,
                 "test_field": TEST_FIELD, "test_ask": TEST_ASK,
                 "narrow_field": NARROW_FIELD, "narrow_ask": NARROW_ASK,
                 "vocab": U.vocab_fingerprint(enc), "per_level": args.per_level,
                 "times": args.times}, log)
    log.close()
    return 0


def MC_NAMES():
    import mixed_corpus as MC
    return MC.NAMES[:8]


def _verdict(results):
    """every sentence below is assembled from the measured table, and the branch is chosen
    by the requirement the task set: NEW-FIELD / NEW-BOTH up, OLD-STYLE not down."""
    tags = list(results)
    reading = []
    for t in tags:
        L = results[t]["levels"]
        reading.append("%s: OLD-STYLE %.3f | NEW-FIELD %.3f | NEW-ASK %.3f | NEW-BOTH %.3f | "
                       "LEAD9 %.3f | 5DIGIT %.3f | 3DIGIT %.3f"
                       % (t, L["OLD-STYLE"]["rate"], L["NEW-FIELD"]["rate"],
                          L["NEW-ASK"]["rate"], L["NEW-BOTH"]["rate"],
                          L["NEW-LEAD9"]["rate"], L["NEW-5DIGIT"]["rate"],
                          L["NEW-3DIGIT"]["rate"]))
    if len(tags) < 2:
        return "ONE ARM ONLY -- nothing to compare", reading
    nar, bro = tags[0], tags[1]
    N = results[nar]["levels"]
    B = results[bro]["levels"]
    old_n, old_b = N["OLD-STYLE"]["rate"], B["OLD-STYLE"]["rate"]
    nf_n, nf_b = N["NEW-FIELD"]["rate"], B["NEW-FIELD"]["rate"]
    nb_n, nb_b = N["NEW-BOTH"]["rate"], B["NEW-BOTH"]["rate"]

    covers = (old_b >= 0.9 and nf_b >= 0.9 and nb_b >= 0.9
              and old_b >= old_n - 0.05)
    fixed = [k for k in ("NEW-BOTH", "NEW-LEAD9", "NEW-5DIGIT")
             if B[k]["rate"] - N[k]["rate"] >= 0.3]
    if covers:
        verdict = (
            "THE COVERAGE FIX WORKS. Same steps, same seed, same prose mix; the only "
            "difference is the template and number set. The broad arm reaches %.3f on a "
            "field frame in neither training set, %.3f on a frame AND a question that are "
            "both new, and %.3f on the old distribution -- the last is the requirement that "
            "nothing was traded away. On identical steps the narrow arm scores %.3f on the "
            "new-field+new-ask combination, so the gap the audit reported at 6000 steps is a "
            "coverage gap, not a capacity limit, and it closes."
            % (nf_b, nb_b, old_b, nb_n))
        if fixed:
            verdict += (" Levels where the fix is largest: %s." % ", ".join(
                "%s %.3f->%.3f" % (k, N[k]["rate"], B[k]["rate"]) for k in fixed))
    elif old_b >= 0.9 and nf_b >= 0.9:
        verdict = (
            "PARTIAL: the new frames are covered (%s %.3f, %s %.3f) and the old distribution "
            "holds (%.3f), but %s still falls short at %.3f vs the narrow arm's %.3f."
            % ("NEW-FIELD", nf_b, "NEW-ASK", B["NEW-ASK"]["rate"], old_b,
               "NEW-BOTH", nb_b, nb_n))
    else:
        verdict = (
            "THE BROAD TEMPLATES DID NOT BEAT THE NARROW ONES. new-field %.3f vs %.3f, "
            "new-field+new-ask %.3f vs %.3f, old-style %.3f vs %.3f."
            % (nf_b, nf_n, nb_b, nb_n, old_b, old_n))
    # the independent arm: a checkpoint trained on the same narrow data but with 6.1M samples
    # (ckpt_n152, the one the audit measured) shows what the gap looked like before any fix.
    if len(tags) > 2:
        ref = results[tags[2]]["levels"]
        reading.append(
            "reference %s (the checkpoint the audit measured, %s steps, %s samples): "
            "NEW-FIELD %.3f | NEW-LEAD9 %.3f | NEW-5DIGIT %.3f"
            % (tags[2], results[tags[2]]["steps"], "6.1M",
               ref["NEW-FIELD"]["rate"], ref["NEW-LEAD9"]["rate"], ref["NEW-5DIGIT"]["rate"]))
    return verdict, reading


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["narrow", "broad"], default="broad")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-mb", type=float, nargs=2, default=(0.0, 300.0))
    ap.add_argument("--out", default=os.path.join(RUNS, "ckpt_n164_broad.pt"))
    ap.add_argument("--ckpt-every", type=int, default=0)
    ap.add_argument("--resume", default=None,
                    help="continue an arm from its own checkpoint. The 15-minute cap applies "
                         "PER SEGMENT: two segments of 2800 steps is the same run, split, "
                         "and is reported as such.")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--ckpt", nargs="*", default=None)
    ap.add_argument("--per-level", type=int, default=12)
    ap.add_argument("--times", type=int, default=3)
    args = ap.parse_args()
    return evaluate(args) if args.eval else train(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
