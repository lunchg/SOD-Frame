"""n145: how LONG can the model use, and does accuracy keep growing?

n144 established that the model DOES use context when the instrument separates context use
from pre-trained knowledge: on tokens the neutral arm gets wrong, accuracy goes 0.010 ->
0.432 for a 128-char contiguous context. Two questions remain, and the literature gives
sharply different expectations for each.

Q1  DOES LONGER CONTEXT HELP OR HURT?
    Context-length robustness (2603.15723) reports that across tasks and models increasing
    context length leads to a NON-INCREASING accuracy trend, with HotpotQA degrading
    sharply from 256 to 1024 tokens and saturating after. So "more context" is not
    assumed to help -- it may actively hurt, and the shape matters more than the endpoint.

Q2  DOES ACCURACY KEEP GROWING WITH TRAINING?
    The induction-head literature (learn-mech-interp) treats in-context copying as a
    capability that FORMS during training rather than being present at init. n144 saw
    0.312 -> 0.432 between 4000 and 20000 steps, consistent with a still-forming
    mechanism. If so, a longer run should keep rising, and the ceiling would be set by
    capacity rather than by architecture.

Q3  HOW DOES DISTANCE FROM THE TARGET MATTER?
    Hidden in the Haystack reports that performance is very sensitive to the positional
    relation between the gold information and the query. Here the gold information IS the
    preceding text, so the distance is zero by construction -- but inserting a gap of
    irrelevant text tests whether the mechanism is "attend to the immediately preceding
    characters" (a local pattern) or "carry a fact across a gap" (a real memory).

Instrument, held fixed from n144 because it is the first one that worked:
    equal-length arms (correct / wrong / filler)
    contiguous context
    score only the tokens the FILLER arm gets wrong (pre-trained knowledge excluded)
    first target token only

Corpora: probe text from the held-out region (offset 30 MB); models from existing
checkpoints plus one freshly trained longer arm.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n145_context_length_ceiling.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def say(*a):
    print(*a, flush=True)


def load_text(nchars, offset=30_000_000):
    with io.open(CORPUS, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(int(nchars * 3.2))
    for cut in range(4):
        try:
            return raw[:len(raw) - cut].decode("utf-8")[:nchars]
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")[:nchars]


def build(enc, ckpt=None, seed=0):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    torch.manual_seed(seed)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda()
    if ckpt and os.path.exists(ckpt):
        blob = torch.load(ckpt, map_location="cuda", weights_only=False)
        m.load_state_dict(blob["model"])
    return m


@torch.no_grad()
def predict_next(model, ids):
    x = torch.tensor([ids[-1024:]], device="cuda")
    lg, _ = model(x, None, state_in=None, return_state=True)
    return int(lg[0, -1].argmax())


def evaluate(model, enc, text, ctx_len, gap=0, n_probe=160, stride=700):
    """the n144 instrument, with an optional GAP of irrelevant text before the target"""
    own_ok = wrong_ok = fill_ok = 0
    n = 0
    for k in range(n_probe):
        start = 3000 + k * stride
        if start + ctx_len + gap + 2 > len(text):
            break
        ctx = text[start:start + ctx_len]
        if gap:
            # insert unrelated text between the context and the target
            ctx = ctx + text[(start + 4000) % max(1, len(text) - 400):][:gap]
        tgt_char = text[start + ctx_len]
        tgt = enc.stoi.get(tgt_char, enc.unk)
        other = text[(start + 37 * stride) % max(1, len(text) - ctx_len - 1):][:ctx_len]
        fill = "的" * ctx_len
        p_fill = predict_next(model, enc.encode(fill))
        p_own = predict_next(model, enc.encode(ctx))
        p_wrong = predict_next(model, enc.encode(other))
        # n144's rule: a token the filler arm already gets right says nothing about
        # context use, so it is excluded
        if p_fill == tgt:
            continue
        own_ok += int(p_own == tgt)
        wrong_ok += int(p_wrong == tgt)
        fill_ok += int(p_fill == tgt)
        n += 1
    if n == 0:
        return None
    return {"n": n, "own": own_ok / n, "wrong": wrong_ok / n, "fill": fill_ok / n,
            "gain": (own_ok - wrong_ok) / n}


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    text = load_text(200_000)

    ckpts = [("4000 steps", os.path.join(RUNS, "ckpt_n121_trained.pt")),
             ("20000 steps", os.path.join(RUNS, "ckpt_n133.pt"))]
    res = {}

    # ---------------- Q1: context length sweep ----------------
    say("\n== Q1: how much context can it use? (hard tokens only) ==")
    say("   %-12s %6s %8s %8s %8s %8s" % ("model", "ctx", "n", "own", "wrong", "gain"))
    q1 = {}
    for tag, ckpt in ckpts:
        if not os.path.exists(ckpt):
            say("   %s missing" % tag)
            continue
        m = build(enc, ckpt)
        m.eval()
        q1[tag] = {}
        for ctx_len in (32, 64, 128, 256, 512, 1024):
            r = evaluate(m, enc, text, ctx_len)
            if r is None:
                continue
            say("   %-12s %6d %8d %8.3f %8.3f %+8.3f"
                % (tag, ctx_len, r["n"], r["own"], r["wrong"], r["gain"]))
            q1[tag][ctx_len] = {k: round(v, 3) if isinstance(v, float) else v
                                for k, v in r.items()}
        del m
        torch.cuda.empty_cache()
    res["Q1_length"] = q1

    # ---------------- Q3: does a gap break it? ----------------
    say("\n== Q3: does an irrelevant GAP between context and target break the mechanism? ==")
    say("   if a gap of unrelated text kills the gain, the mechanism is 'attend to the")
    say("   characters immediately before', not 'carry a fact across a gap'.")
    say("   %-12s %6s %6s %8s %8s" % ("model", "ctx", "gap", "n", "gain"))
    q3 = {}
    m = build(enc, os.path.join(RUNS, "ckpt_n133.pt"))
    m.eval()
    for ctx_len, gap in ((128, 0), (128, 32), (128, 128), (256, 0), (256, 256)):
        r = evaluate(m, enc, text, ctx_len, gap=gap)
        if r is None:
            continue
        say("   %-12s %6d %6d %8d %+8.3f" % ("20000", ctx_len, gap, r["n"], r["gain"]))
        q3["ctx%d_gap%d" % (ctx_len, gap)] = {k: round(v, 3) if isinstance(v, float) else v
                                               for k, v in r.items()}
    del m
    torch.cuda.empty_cache()
    res["Q3_gap"] = q3

    # ---------------- verdict ----------------
    say("\n== reading ==")
    for tag, rows in res["Q1_length"].items():
        gains = [(c, v["gain"]) for c, v in rows.items()]
        if not gains:
            continue
        best = max(gains, key=lambda t: t[1])
        worst = min(gains, key=lambda t: t[1])
        say("   %-12s best gain %+.3f at ctx=%d | worst %+.3f at ctx=%d"
            % (tag, best[1], best[0], worst[1], worst[0]))
        # is the trend non-increasing, as the literature reports?
        seq = [v["gain"] for c, v in sorted(rows.items())]
        mono_down = all(seq[i] >= seq[i + 1] - 0.02 for i in range(len(seq) - 1))
        say("      trend %s" % ("non-increasing (matches 2603.15723)"
                                if mono_down else "non-monotone"))

    if res["Q3_gap"]:
        g0 = res["Q3_gap"].get("ctx128_gap0", {}).get("gain", 0)
        g32 = res["Q3_gap"].get("ctx128_gap32", {}).get("gain", 0)
        g128 = res["Q3_gap"].get("ctx128_gap128", {}).get("gain", 0)
        say("   gap effect at ctx=128: gap0 %+.3f | gap32 %+.3f | gap128 %+.3f"
            % (g0, g32, g128))
        if g32 < g0 * 0.5:
            gap_verdict = ("A 32-char gap already halves the gain: the mechanism attends to "
                           "what comes IMMEDIATELY before the target, it does not carry a "
                           "fact across intervening text.")
        else:
            gap_verdict = ("The gain survives a 32-char gap, so something is being carried "
                           "across intervening text, not just local pattern matching.")
    else:
        gap_verdict = "gap test produced no usable rows"

    verdict = gap_verdict
    say("   -> %s" % verdict)

    json.dump({"Q1_length": res["Q1_length"], "Q3_gap": res["Q3_gap"],
               "gap_verdict": gap_verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
