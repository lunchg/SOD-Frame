"""train_seacot.py -- the training entry point this project has been missing.

Every training script before this one was a one-off experiment: build a model, loop some
steps, measure, exit. n106 and n107 each trained 4000 steps and threw the weights away
because neither called torch.save. That is why every later comparison had to retrain from
scratch, and why a run killed after two hours produced nothing.

This is the reusable entry point. It does the unglamorous things that make results
accumulate:

    STREAMING CORPUS   reads windows from disk by byte offset, never loads 3.34 GB
    PHYSICAL SPLIT     train on one region, hold out on two distant regions (n107's rule)
    CHECKPOINTS        every N steps, with enough state to resume exactly
    RESUME             --resume continues from the last checkpoint, same data order
    BF16               n140 measured 1.34x and 33% less VRAM; on by default
    PERIODIC EVAL      held-out loss and exact next-token accuracy, logged

Usage
    python train_seacot.py --steps 20000 --out runs/ckpt_run1.pt
    python train_seacot.py --resume runs/ckpt_run1.pt --steps 40000
    python train_seacot.py --verify-resume runs/a.pt runs/b.pt

The corpus is read as bytes and decoded per window, with a search for a valid UTF-8
boundary so a window never starts mid-character (n107 hit that: a raw bytes[:n] decode
silently truncated one region to 68134 chars).

------------------------------------------------------------------------------
HOW "RESUME == CONTINUE" IS ACTUALLY OBTAINED

`--resume` used to restore weights and the optimiser and nothing else. Two RNG streams were
left to chance:

    1  the data order. Both samplers were seeded with the step count, which only reproduces
       if every step before the resume consumed exactly the same number of draws. A single
       `continue` (a corpus read that decoded too short) changed that, silently, forever.
    2  torch's global RNG. The model has no dropout, but torch.randn_like exists in SeaCell
       (h_noise_std, off by default) and any future change that uses global RNG would have
       diverged across a resume with nothing in the log to show it.

The fix for (1) is structural: every window is now a pure function of (seed, step, slot)
-- see mixed_corpus.mix_key -- so there is no cumulative sampler state to save and a skipped
step cannot move any other step. For (2) the checkpoint carries torch.get_rng_state(),
torch.cuda.get_rng_state_all() and random.getstate(), plus a digest of the samplers'
parameters so a changed --seed is caught instead of silently producing a different order.

`--verify-resume A.pt B.pt` compares two checkpoints' loss curves and reports the largest
difference, which is the only honest way to answer "did it reproduce?".

------------------------------------------------------------------------------
TRAIN-LOSS AVERAGING

`sum(losses[-log_every:]) / log_every` divides by a constant. After a resume, or when
eval_every is not a multiple of log_every, the numerator holds fewer than log_every entries
and the reported number is a fabricated average -- it reads LOW, because the missing terms
act as zero. Both the log line and the eval line now divide by len(recent), and the eval
line is measured over the steps actually between two evals.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time

import torch

# this file lives AT the repo root, so one dirname, not two. Two dirnames would walk up
# to D:\ and every path below would be wrong -- which is what happened on the first run.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
sys.path.insert(0, HERE)                                  # mixed_corpus.py
sys.path.insert(0, os.path.join(HERE, "scripts"))          # oc_enc.py, sod_layer.py
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")

# coverage is measured on a sample, not the whole corpus: the point is to catch a vocabulary
# that does not fit the corpus, and 8 MB is enough for that (measured within 0.02% of a
# 102 MB census). The threshold is deliberately below the state this was measured in:
# the pre-fix vocabulary had unk=0.0044 (99.56% coverage), so a threshold of 0.0050 would
# NOT have fired on the exact situation the audit found. 0.001 catches it, and the current
# vocabulary sits at unk=0.0005 -- an order of magnitude under -- so this warns on
# regression without crying wolf on the working configuration.
COVERAGE_MB = 8
UNK_WARN_RATIO = 0.001       # 0.1%; pre-fix 0.44%, current 0.05%


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- coverage
def corpus_sample_text(path, start_mb, end_mb, budget_mb=COVERAGE_MB, chunk_mb=1.0):
    """read about `budget_mb` of the range in spread-out 1 MB chunks

    Chunks are spread across the range instead of taken from the front: the front of a
    corpus file is one document, and one document is not a sample of a character inventory.
    """
    size = os.path.getsize(path)
    a = int(start_mb * 1e6)
    b = min(int(end_mb * 1e6), size)
    if b <= a:
        return ""
    want = int(budget_mb * 1e6)
    chunks, read, stride = [], 0, max(int(chunk_mb * 1e6), (b - a) // max(1, int(budget_mb)))
    with io.open(path, "rb") as fh:
        off = a
        while off < b and read < want:
            fh.seek(off)
            raw = fh.read(int(chunk_mb * 1e6))
            if not raw:
                break
            chunks.append(raw.decode("utf-8", errors="ignore"))
            read += len(raw)
            off += stride
    return "".join(chunks)


def report_coverage(enc, a, b, ha, hb):
    """print what fraction of the corpus the vocabulary can represent (#7).

    oc_enc has had coverage() since it was written and nothing called it, so a vocabulary
    that dropped 0.45% of characters was invisible in every training log. The number is not
    cosmetic: an unknown character becomes <unk>, and two DIFFERENT unknown characters
    become the SAME id. That is exactly how 眭 and 訾 arrived at the model as one input.
    """
    text = corpus_sample_text(CORPUS, a, b)
    if not text:
        say("coverage: NOT MEASURED (training range read returned nothing)")
        return None
    cov = enc.coverage([text])
    unk = {}
    for ch in text:
        if ch not in enc.stoi:
            unk[ch] = unk.get(ch, 0) + 1
    top = sorted(unk.items(), key=lambda kv: -kv[1])[:8]
    say("coverage: %.4f | %d sampled chars | %d unk chars (%d distinct)"
        % (cov["coverage"], cov["chars"], cov["unk"], len(unk)))
    if top:
        say("   most frequent unknown: %s"
            % ", ".join("%r x%d" % (ch, n) for ch, n in top))
    htext = corpus_sample_text(CORPUS, ha, hb)
    if htext:
        say("coverage (holdout): %.4f | %d sampled chars"
            % (enc.coverage([htext])["coverage"], len(htext)))
    if cov["coverage"] < 1.0 - UNK_WARN_RATIO:
        say("   WARNING: %.2f%% of corpus characters are UNK (threshold %.2f%%)."
            % (100 * (1 - cov["coverage"]), 100 * UNK_WARN_RATIO))
        say("   Every unknown character collapses to id %d, so distinct characters become"
            % enc.unk)
        say("   the same input. Extend CORPUS_APPEND in scripts/oc_enc.py (APPEND ONLY) and")
        say("   re-run scripts/_check_vocab_append.py before training.")
    return cov


# ---------------------------------------------------------------- model
def build(enc, seed=0):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    torch.manual_seed(seed)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    return SL.SODModel(cfg).cuda(), cfg


# ---------------------------------------------------------------- eval
def heldout_eval(model, enc, text, T=128, nb=16, seed=0):
    """loss and exact next-token accuracy on a held-out region, no state carry"""
    ids = torch.tensor(enc.encode(text), dtype=torch.long)
    if len(ids) < (T + 1) * nb:
        nb = max(1, len(ids) // (T + 1))
    g = torch.Generator().manual_seed(seed)
    ce = torch.nn.CrossEntropyLoss()
    tot = 0.0
    hit = tot_tok = 0
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(nb):
            off = int(torch.randint(0, max(1, len(ids) - T - 1), (1,), generator=g))
            x = ids[off:off + T].unsqueeze(0).cuda()
            y = ids[off + 1:off + T + 1].unsqueeze(0).cuda()
            lg, _ = model(x, None, state_in=None, return_state=True)
            tot += float(ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1)))
            hit += int((lg[0].argmax(-1) == y[0]).sum())
            tot_tok += T
    model.train()
    return tot / nb, hit / max(1, tot_tok)


# ---------------------------------------------------------------- rng state
def rng_state():
    """everything that can make two runs of the same code differ"""
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "python": random.getstate()}


def restore_rng_state(blob, resuming=True):
    """restore; report honestly when the checkpoint predates the fix"""
    st = blob.get("rng")
    if not st:
        if resuming:
            say("   RNG state: NOT IN THIS CHECKPOINT (written before the fix). This resume")
            say("   cannot reproduce the uninterrupted run's data order. Start a new run, or")
            say("   accept that the rest of this run is a new trajectory.")
        return False
    try:
        # torch.load(..., map_location="cuda") moves EVERY tensor in the blob to the GPU,
        # including these ByteTensors, and set_rng_state then raises
        # "RNG state must be a torch.ByteTensor" -- measured, on the first resume attempt
        # after this was written. The data order is unaffected (it is a pure function of
        # seed/step), but a model that ever consumes global RNG would silently diverge, so
        # coerce back to a CPU uint8 tensor first.
        torch.set_rng_state(st["torch"].detach().to("cpu", torch.uint8))
        if st.get("cuda") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(
                [s.detach().to("cpu", torch.uint8) for s in st["cuda"]])
        random.setstate(st["python"])
        say("   RNG state restored (torch, cuda x%d, python)"
            % len(st.get("cuda") or []))
        return True
    except Exception as e:                        # wrong device count, older torch, ...
        say("   RNG state could not be restored (%s: %s); continuing from a fresh RNG"
            % (type(e).__name__, e))
        return False


def data_key(seed):
    """what determines the data order, as a checkpoint field.

    No sampler state is stored because there is none to store: the order is a pure function
    of these numbers. Recording them means a resume that changed --seed is caught.
    """
    return {"seed": int(seed)}


# ---------------------------------------------------------------- resume check
def verify_resume(path_a, path_b, tol=1e-9):
    """compare the loss curves of two runs; the honest answer to "did it reproduce?" """
    def load(p):
        b = torch.load(p, map_location="cpu", weights_only=False)
        return b, list(b.get("losses") or [])
    a, la = load(path_a)
    b, lb = load(path_b)
    say("%-28s steps=%-6s losses=%d" % (os.path.basename(path_a), a.get("steps"), len(la)))
    say("%-28s steps=%-6s losses=%d" % (os.path.basename(path_b), b.get("steps"), len(lb)))
    n = min(len(la), len(lb))
    if n == 0:
        raise SystemExit("no overlapping losses; nothing to compare")
    diffs = [abs(la[i] - lb[i]) for i in range(n)]
    worst = max(diffs)
    worst_i = diffs.index(worst) + 1
    import statistics
    say("compared the first %d stored losses" % n)
    say("   max |diff| %.3e at stored position %d | mean |diff| %.3e"
        % (worst, worst_i, statistics.fmean(diffs)))
    say("   last loss A %.6f | B %.6f" % (la[n - 1], lb[n - 1]))
    same = worst <= tol
    say("-> %s (tolerance %.0e)"
        % ("IDENTICAL: the resume reproduced the uninterrupted run" if same
           else "DIFFERS: the two runs diverged by %.3e" % worst, tol))
    if not same:
        big = [i + 1 for i, d in enumerate(diffs) if d > tol]
        say("   %d of %d positions differ; the first is position %d"
            % (len(big), n, big[0]))
    return 0 if same else 1


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0,
                    help="the data-order and init seed. Decoupled from the step number: two "
                         "runs with different --seed see different windows at the same step. "
                         "Previously the seed WAS the resume step, so every run re-used the "
                         "same QA windows at the same step.")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "ckpt_run.pt"))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--verify-resume", nargs=2, default=None, metavar=("A", "B"),
                    help="compare two checkpoints' loss curves and exit")
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--bf16", type=int, default=1)
    ap.add_argument("--train-mb", default="0:300", help="byte range in MEGABYTES, e.g. 0:600")
    ap.add_argument("--holdout", default="600:605",
                    help="held-out byte range in MEGABYTES. The corpus is ~1100 MB, so a "
                         "range beyond that reads nothing and the run aborts with a hint")
    ap.add_argument("--qa-ratio", type=float, default=0.0,
                    help="fraction of windows drawn from the QA generator; 0 disables it. "
                         "0.5 is a reasonable start when the model must learn to answer")
    ap.add_argument("--strict-config", type=int, default=1,
                    help="on resume, refuse a checkpoint whose run_config differs")
    ap.add_argument("--warm-steps", type=int, default=0,
                    help="ignore, kept so old command lines do not fail on an unknown flag")
    args = ap.parse_args()

    if args.verify_resume:
        return verify_resume(*args.verify_resume)

    import oc_enc
    import mixed_corpus
    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("vocab %d | %s" % (V, torch.cuda.get_device_name(0)))

    a, b = (float(x) for x in args.train_mb.split(":"))
    ha, hb = (float(x) for x in args.holdout.split(":"))

    # ---- F3: the held-out range must not overlap the training range ------------------
    # Measured after the fact: the defaults were --train-mb 0:600 and --holdout 300:305, so
    # the "held-out" set was inside the training set and every generalisation number in the
    # log was a memorisation number. Nothing warned, because each range is individually
    # valid. Refuse to start rather than train for a day on a broken metric.
    if not (hb <= a or ha >= b):
        raise SystemExit(
            "held-out range %.0f..%.0f MB overlaps the training range %.0f..%.0f MB.\n"
            "  Every held-out number would be a training number. Pick a disjoint range,\n"
            "  e.g. --train-mb 0:300 --holdout 600:605"
            % (ha, hb, a, b))

    report_coverage(enc, a, b, ha, hb)

    model, cfg = build(enc, seed=args.seed)
    n_par = sum(p.numel() for p in model.parameters())
    say("params %.2fM | bf16=%d | T=%d B=%d | seed=%d"
        % (n_par / 1e6, args.bf16, args.T, args.B, args.seed))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
    start_step = 0
    losses = []
    recent = []          # losses since the last log line (#4: the real denominator)

    if args.resume:
        # S3: a typo in --resume used to start a fresh run SILENTLY and then overwrite the
        # only good checkpoint 1000 steps later. Refuse instead.
        if not os.path.exists(args.resume):
            raise SystemExit("--resume %s does not exist; refusing to start from scratch "
                             "and overwrite the output" % args.resume)
        blob = torch.load(args.resume, map_location="cuda", weights_only=False)
        sd = blob["model"]

        # F4 / M3: the run configuration must match. A changed --qa-ratio or a changed
        # --holdout silently changes what the remaining days train on, and no code would
        # notice: run 3 days at qa-ratio 0.5, restart without the flag, and the next 14 days
        # are pure prose with a pretty loss curve.
        saved = blob.get("run_config", {})
        now = {"qa_ratio": args.qa_ratio, "T": args.T, "B": args.B,
               "train_mb": args.train_mb, "holdout": args.holdout,
               "seed": args.seed}
        mismatched = {k: (saved.get(k), now[k]) for k in now
                      if k in saved and saved[k] != now[k]}
        if mismatched:
            say("resume config differs from the checkpoint:")
            for k, (was, is_now) in mismatched.items():
                say("   %-10s was %r -> now %r" % (k, was, is_now))
            if args.strict_config:
                raise SystemExit("refusing to resume with a different run_config; pass "
                                 "matching arguments, or train to a new --out")
            say("   (--strict-config 0: continuing anyway)")

        # S1: strict=False does NOT tolerate a shape mismatch, so a checkpoint from before
        # the <ask>/<ans> markers (8621 embedding rows) raised "size mismatch" here and the
        # comment claiming strict=False handled it was wrong. Copy the rows that exist and
        # leave the new ones at their init.
        cur = model.state_dict()
        migrated = []
        for k, v in list(sd.items()):
            if k not in cur:
                continue
            if cur[k].shape == v.shape:
                cur[k] = v
            elif v.dim() == 2 and cur[k].dim() == 2 and cur[k].shape[1] == v.shape[1]:
                merged = cur[k].clone()
                n = min(cur[k].shape[0], v.shape[0])
                merged[:n] = v[:n]
                cur[k] = merged
                migrated.append((k, v.shape[0], cur[k].shape[0]))
        missing, unexpected = model.load_state_dict(cur, strict=False)
        for k, old_n, new_n in migrated:
            say("   %s: kept %d of %d rows (vocabulary grew)" % (k, old_n, new_n))
        if missing or unexpected:
            say("   %d missing / %d unexpected tensors after migration"
                % (len(missing), len(unexpected)))

        if "opt" in blob:
            try:
                opt.load_state_dict(blob["opt"])
                # S2: load_state_dict overwrites param_groups INCLUDING lr, so an --lr given
                # on resume was silently ignored and the run kept the old rate.
                for g in opt.param_groups:
                    g["lr"] = args.lr
                say("   optimiser restored; lr forced to %g from --lr" % args.lr)
            except (ValueError, RuntimeError) as e:
                say("   optimiser state did not match (%s), starting it fresh"
                    % type(e).__name__)
        restore_rng_state(blob, resuming=True)
        start_step = int(blob.get("steps", 0))
        losses = list(blob.get("losses", []))
        say("resumed from %s at step %d" % (os.path.basename(args.resume), start_step))

    stream = mixed_corpus.CorpusWindow(enc, CORPUS, a, b,
                                       chars_per_window=(args.T + 1) * 4, seed=args.seed)
    say("training range %.0f..%.0f MB | data seed %d" % (a, b, args.seed))

    if args.qa_ratio > 0:
        # Mix in question-answering windows. n147 showed the prose-only model ignores a
        # question and continues the novel, so an OC-first pipeline cannot work until the
        # model learns to continue FROM a stated fact instead of from the prose.
        stream = mixed_corpus.MixedQASource(enc, stream, qa_ratio=args.qa_ratio,
                                            no_fact_ratio=0.05, seed=args.seed)
        say("mixed corpus: %.0f%% QA windows (%.0f%% of those carry their fact)"
            % (100 * args.qa_ratio, 100 * (1 - 0.05)))

    with io.open(CORPUS, "rb") as fh:
        fh.seek(int(ha * 1e6))
        raw = fh.read(int((hb - ha) * 1e6))
    for cut in range(4):
        try:
            hold_text = raw[:len(raw) - cut].decode("utf-8")
            break
        except UnicodeDecodeError:
            continue
    else:
        hold_text = raw.decode("utf-8", errors="replace")
    if len(hold_text) < 10_000:
        # the first version silently accepted 0 chars and then crashed inside the model
        # forward. Fail here, where the cause is obvious: the range is in MEGABYTES, and
        # the corpus is only ~1.1 GB, so "30000:30400" means nothing.
        size_mb = os.path.getsize(CORPUS) / 1e6
        raise SystemExit(
            "--holdout %.0f:%.0f MB gave %d chars, but the corpus is only %.0f MB.\n"
            "  The range is in MEGABYTES. Use something like --holdout 300:305 "
            % (ha, hb, len(hold_text), size_mb))
    say("holdout range %.0f..%.0f MB (%d chars)" % (ha, hb, len(hold_text)))

    ce = torch.nn.CrossEntropyLoss()
    model.train()
    t0 = time.time()
    last_eval = None
    nan_skips = 0
    eval_from = len(losses)      # where the current eval window starts in `losses`

    def run_config():
        return {"qa_ratio": args.qa_ratio, "T": args.T, "B": args.B,
                "train_mb": args.train_mb, "holdout": args.holdout, "seed": args.seed}

    def save(step):
        # F4: run_config travels with the checkpoint so --resume can refuse a changed
        # qa_ratio / holdout / T instead of silently training something else for days.
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "steps": step, "losses": losses[-5000:], "cfg": vars(cfg),
                    "vocab": V, "T": args.T, "B": args.B, "lr": args.lr,
                    "train_mb": args.train_mb,
                    # #1: the RNG streams. The data order needs no state (it is a pure
                    # function of seed/step), but torch's and python's global RNG do.
                    "rng": rng_state(), "data_key": data_key(args.seed),
                    "run_config": run_config()},
                   args.out)
        # M2: write the meta next to the .pt, in the same call, so a killed run does not
        # leave a fresh checkpoint with a stale meta from the previous session.
        try:
            json.dump({"steps": step, "T": args.T, "B": args.B, "lr": args.lr,
                       "bf16": bool(args.bf16), "qa_ratio": args.qa_ratio,
                       "seed": args.seed, "vocab": V,
                       "train_mb": args.train_mb, "holdout": args.holdout,
                       "train_loss_recent": (round(sum(losses[-100:]) / len(losses[-100:]),
                                                   4) if losses else None),
                       "q_windows": (stream.mix_report() if hasattr(stream, "mix_report")
                                     else None),
                       "ckpt": args.out},
                      io.open(args.out.replace(".pt", "_meta.json"), "w", encoding="utf-8"),
                      indent=1, ensure_ascii=False)
        except Exception:
            pass

    for step in range(start_step + 1, args.steps + 1):
        xs, ys = [], []
        # #1/#2: the window for (step, slot) is fixed, so a failed draw here cannot shift
        # any other step. The bound is not cosmetic: without it a corpus range that decodes
        # too short loops forever instead of failing.
        tries = 0
        while len(xs) < args.B:
            ids = stream.sample(args.T + 1, step=step, slot=len(xs))
            tries += 1
            if ids is None:
                if tries > args.B * 40:
                    raise SystemExit(
                        "step %d: %d consecutive unusable corpus reads in range %.0f..%.0f MB"
                        ". The range may be too small or not UTF-8 text."
                        % (step, tries, a, b))
                continue
            if len(ids) < args.T + 1:
                if tries > args.B * 40:
                    raise SystemExit(
                        "step %d: %d windows decoded shorter than T+1 chars"
                        % (step, tries))
                continue
            xs.append(torch.tensor(ids[:-1], dtype=torch.long))
            ys.append(torch.tensor(ids[1:], dtype=torch.long))
        x = torch.stack(xs).cuda()
        y = torch.stack(ys).cuda()

        ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if args.bf16
               else torch.autocast("cuda", enabled=False))
        with ctx:
            lg, _ = model(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        if not torch.isfinite(loss):
            # F5: skip the step. clip_grad_norm_ cannot rescue a non-finite gradient --
            # it scales by total/(total+eps) and NaN survives. Without this the first bf16
            # overflow poisons every weight and the checkpoint overwrites with NaN.
            nan_skips += 1
            say("   [skip] non-finite loss at step %d (%d so far)" % (step, nan_skips))
            opt.zero_grad()
            if nan_skips >= 20:
                raise SystemExit("20 non-finite losses; stopping rather than writing NaN "
                                 "into the checkpoint")
            continue
        opt.zero_grad()
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                                     error_if_nonfinite=False))
        opt.step()
        # S6: the readout centring EMA is no longer updated inside the forward (it was being
        # applied twice per step under grad_checkpoint, and it made "same input twice" drift).
        # It has to be folded in here, once per step.
        for c in getattr(model, "sea_cells", []):
            if hasattr(c, "update_readout_ema"):
                c.update_readout_ema()
        losses.append(float(loss.detach()))
        recent.append(losses[-1])

        if step % args.log_every == 0:
            el = time.time() - t0
            done = step - start_step
            # #4: divide by what is actually in the window. Dividing by args.log_every
            # fabricated a low number whenever the window was short (after a resume, or a
            # skipped step).
            avg = sum(recent) / len(recent)
            say("   step %6d  loss %.4f  |g| %.2f  %.0fs  %.0f tok/s  (avg over %d)"
                % (step, avg, gnorm, el, done * args.T * args.B / el, len(recent)))
            recent = []

        if step % args.eval_every == 0:
            hl, acc = heldout_eval(model, enc, hold_text, T=args.T, seed=args.seed)
            # #4: the eval average covers every step since the previous eval, whatever the
            # relationship between eval_every and log_every is.
            window = losses[eval_from:]
            if not window:
                window = losses[-1:]
            train_avg = sum(window) / len(window)
            last_eval = {"step": step, "train_loss": round(train_avg, 4),
                         "train_loss_n": len(window),
                         "holdout_loss": round(hl, 4),
                         "holdout_exact_acc": round(acc, 4)}
            eval_from = len(losses)
            say("   [eval] step %d  train %.4f (over %d)  holdout %.4f  exact-acc %.4f"
                % (step, train_avg, len(window), hl, acc))

        if step % args.ckpt_every == 0:
            save(step)
            say("   [ckpt] %s at step %d (%.1f MB)"
                % (os.path.basename(args.out), step,
                   os.path.getsize(args.out) / 1e6 if os.path.exists(args.out) else 0))

    save(args.steps)
    torch.cuda.synchronize()
    say("\ndone: %d steps in %.1f min, saved -> %s"
        % (args.steps - start_step, (time.time() - t0) / 60, args.out))
    if hasattr(stream, "mix_report"):
        say("qa mix actually produced: %s" % stream.mix_report())

    tail = losses[-args.log_every:] if losses else []
    meta = {"steps": args.steps, "T": args.T, "B": args.B, "lr": args.lr,
            "bf16": bool(args.bf16), "params_M": round(n_par / 1e6, 2),
            "seed": args.seed, "vocab": V,
            "train_loss_end": round(sum(tail) / len(tail), 4) if tail else None,
            "train_loss_end_n": len(tail),
            "last_eval": last_eval,
            "q_windows": (stream.mix_report() if hasattr(stream, "mix_report") else None),
            "ckpt": args.out}
    json.dump(meta, io.open(args.out.replace(".pt", "_meta.json"), "w",
                            encoding="utf-8"), indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
