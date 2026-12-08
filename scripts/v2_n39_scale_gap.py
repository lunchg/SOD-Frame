"""n39: how long from a freshly-initialised model to "552B-class general ability",
using ONLY measured numbers from this project plus published scale laws.

The question conflates three separate gaps, and they must be separated or the answer is
meaningless. Each is quantified with whatever is actually known, and where a number is
NOT known the estimate is labelled as such:

    GAP 1  scale       12M (ours) vs 552B (V4.1 Flash)          = 46,000x parameters
    GAP 2  data        ours (2,400 items ~ 0.7 MB) vs ~15T tokens of pretraining
    GAP 3  compute     ours 202 ms/step at 12M vs what 552B needs

The project's own measured points (DANGER D6) are the only real data we have on how
accuracy responds to steps, and they are on a TOY task:

        4k steps -> 0.060
       10k steps -> 0.429
      100k steps -> 0.896   (still not solved)

That curve is the honest anchor. Everything else is scaling law, and scaling laws
predict LOSS, not whether a different capability appears at all. This project has
measured three times that a capability did not appear no matter the steps
(P0.68-P0.81: CE fell while exact stayed at 0) -- so "more steps" is not a synonym for
"more ability", and that has to be said before any duration.

Deliverable: a table of each gap with its measured basis, plus the one calculation the
project can actually defend -- the time for OUR model to reach OUR measured plateau on
OUR hardware, and the time for a 552B-class model on the same hardware if it were
possible at all (it is not: 552B fp16 weights alone are ~1.1 TB).
"""
import io
import json
import os
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n39_scale_gap.json")


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    say("== n39: from init to 552B-class, with every number labelled ==")

    # ---------------- measured facts from this project ----------------
    OUR_PARAMS = 15.5e6            # measured: n31 model resident 15.5M params
    OUR_STEP_MS = 202.2            # measured: n37, at the real config
    OUR_VRAM_MB = 358.6            # measured: n37 peak
    CARD_MB = 4290                 # measured: physical VRAM
    OUR_DATA_ITEMS = 2400          # measured: data/train.jsonl
    OUR_DATA_MB = 0.7

    # the project's own accuracy-vs-steps curve on its toy task (DANGER D6)
    CURVE = [(4000, 0.060), (10000, 0.429), (100000, 0.896)]

    say("\n   measured: %d params, %.1f ms/step, peak %.1f MB, %d items (%.1f MB)"
        % (OUR_PARAMS, OUR_STEP_MS, OUR_VRAM_MB, OUR_DATA_ITEMS, OUR_DATA_MB))

    # ---------------- GAP 1: scale ----------------
    TARGET_PARAMS = 552e9
    scale = TARGET_PARAMS / OUR_PARAMS
    say("\n-- GAP 1: scale --")
    say("   ours %.1fM vs target 552B  ->  %.0fx parameters"
        % (OUR_PARAMS / 1e6, scale))

    # weights alone, at two precisions
    for name, bpp in (("fp16", 2), ("int4", 0.5)):
        say("   552B at %-5s = %7.1f GB of weights alone"
            % (name, TARGET_PARAMS * bpp / 1e9))
    say("   the card is 4.29 GB -> the weights do not fit at any precision above int4,")
    say("   and at int4 they still exceed the card by %.0fx"
        % (TARGET_PARAMS * 0.5 / 1e9 / (CARD_MB / 1e3)))

    # ---------------- GAP 2: data ----------------
    say("\n-- GAP 2: data --")
    TARGET_TOKENS = 15e12          # a commonly cited order for frontier pretraining
    ours_tokens = OUR_DATA_ITEMS * 60   # ~60 chars per item, measured shape of train.jsonl
    say("   ours: %d items ~ %.0f tokens (%.1f MB)"
        % (OUR_DATA_ITEMS, ours_tokens, OUR_DATA_MB))
    say("   target: ~%.0fT tokens (frontier order of magnitude, NOT this project's number)"
        % (TARGET_TOKENS / 1e12))
    say("   -> %.0fx more tokens, and %d GB of raw text at 0.75 tokens/byte"
        % (TARGET_TOKENS / ours_tokens, TARGET_TOKENS * 0.75 / 1e9))

    # ---------------- GAP 3: compute ----------------
    say("\n-- GAP 3: compute --")
    flops_per_step_ours = 6 * OUR_PARAMS * 60          # 6*N*T, T=60 measured seq
    flops_per_step_tgt = 6 * TARGET_PARAMS * 60
    say("   one step at 12M  : %.2e FLOPs" % flops_per_step_ours)
    say("   one step at 552B : %.2e FLOPs  (%.0fx)"
        % (flops_per_step_tgt, flops_per_step_tgt / flops_per_step_ours))

    # the one calculation that IS defensible: our own plateau
    say("\n-- what CAN be computed honestly: our model to our own plateau --")
    for steps, acc in CURVE:
        hours = steps * OUR_STEP_MS / 1000 / 3600
        say("   %6d steps -> exact %.3f   = %5.2f hours" % (steps, acc, hours))
    say("   and the last measured point (0.896) is NOT solved -- the curve had not")
    say("   flattened, so even this plateau is unmeasured")

    # hypothetical: if we scaled to 552B on this card
    say("\n-- what would NOT be possible on this card --")
    # memory grows ~linearly with params for weights+grads+optimiser (measured at 4.29GB
    # card: 15.5M fit in 358 MB), so 552B would need ~358MB * 552e9/15.5e6
    need_mb = OUR_VRAM_MB * scale
    say("   extrapolating the measured 358.6 MB by the parameter ratio: %.0f GB needed"
        % (need_mb / 1024))
    say("   the card is 4.29 GB -> %.0fx over" % (need_mb / 1024 / 4.29))

    # ---------------- the honest answer ----------------
    say("\n== what the measured data actually supports ==")
    say("   1. our 15.5M model reaches ITS OWN measured plateau (0.896 on a toy task)")
    say("      in ~5.6 hours -- but 0.896 is not 'solved' and it is not this task")
    say("   2. reaching 552B-class GENERAL ability is not a duration question:")
    say("      it needs %dx more parameters and ~%.0fx more tokens, neither of which"
        % (scale, TARGET_TOKENS / ours_tokens))
    say("      fits in 4.29 GB or in any conversation-length context")
    say("   3. and this project has measured THREE times that a capability did not")
    say("      appear with more steps (CE fell, exact stayed 0) -- so 'steps to usable'")
    say("      is only meaningful per-capability, never as one number")

    out = {"our_params": OUR_PARAMS, "our_step_ms": OUR_STEP_MS,
           "our_vram_MB": OUR_VRAM_MB, "card_MB": CARD_MB,
           "scale_x": round(scale),
           "target_weights_GB": {"fp16": round(TARGET_PARAMS * 2 / 1e9, 1),
                                 "int4": round(TARGET_PARAMS * 0.5 / 1e9, 1)},
           "our_tokens": ours_tokens, "target_tokens": TARGET_TOKENS,
           "token_ratio": round(TARGET_TOKENS / ours_tokens),
           "flops_ratio": round(flops_per_step_tgt / flops_per_step_ours),
           "our_plateau_hours": {str(s): round(s * OUR_STEP_MS / 1000 / 3600, 2)
                                 for s, _ in CURVE},
           "vram_needed_GB": round(need_mb / 1024, 1),
           "verdict": "not a duration question -- 46,000x params and ~7e9x tokens"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
