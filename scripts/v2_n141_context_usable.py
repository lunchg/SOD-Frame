"""n141: can the model actually USE context -- tested the way a user would use it.

n134 measured mean D, a paired log-probability statistic. It is a good instrument but it
is not an answer to "can I hand this model a passage and have it continue in a related
way". That question needs generation, judged against the real continuation.

This run does three things a user's request implies:

  1  GIVEN a real passage, does the model's greedy continuation match the actual text?
     scored as exact-token agreement over the first N generated tokens.
     Control: the same continuation produced with NO passage, only the last few tokens.

  2  does the passage help at several context lengths?
     16 / 64 / 256 tokens of lead-in. If only very short context helps, "using context"
     means "completing a phrase", not "using a document".

  3  what does the model actually output? Printed side by side so the answer is not
     only a number -- a metric can be right while the text is garbage.

Both checkpoints are compared (4000 and 20000 steps) because "can it" depends on how much
it was trained.

The honest failure mode to watch for: a char-level model that reproduces the passage's
STYLE without reproducing its CONTENT would still score above the no-context control on
loss while being useless. That is why the printed samples matter and why exact agreement
is reported alongside loss.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n141_context_usable.json")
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


def build(enc, ckpt):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    torch.manual_seed(0)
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
        say("   loaded %s (%d steps)" % (os.path.basename(ckpt), blob.get("steps", -1)))
    m.eval()
    return m


@torch.no_grad()
def greedy(model, prompt_ids, n_gen=24):
    ids = list(prompt_ids)
    out = []
    for _ in range(n_gen):
        x = torch.tensor([ids[-256:]], device="cuda")
        lg, _ = model(x, None, state_in=None, return_state=True)
        nxt = int(lg[0, -1].argmax())
        out.append(nxt)
        ids.append(nxt)
    return out


@torch.no_grad()
def logprob_of(model, prompt_ids, target_ids):
    seq = torch.tensor([list(prompt_ids) + list(target_ids)], device="cuda")
    lg, _ = model(seq, None, state_in=None, return_state=True)
    lp = torch.log_softmax(lg[0].float(), dim=-1)
    start = len(prompt_ids)
    vals = [float(lp[start + i - 1, t]) for i, t in enumerate(target_ids)]
    return sum(vals) / len(vals)


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))

    text = load_text(40_000)
    res = {}

    for tag, ckpt in (("4000 steps", os.path.join(RUNS, "ckpt_n121_trained.pt")),
                      ("20000 steps", os.path.join(RUNS, "ckpt_n133.pt"))):
        if not os.path.exists(ckpt):
            say("   %s: no checkpoint, skipped" % tag)
            continue
        say("\n== %s ==" % tag)
        model = build(enc, ckpt)

        row = {}
        for ctx_chars in (32, 96, 384):
            n_probe = 20
            agree_with = agree_without = 0
            lp_with = lp_without = 0.0
            samples = []
            for i in range(n_probe):
                # a window: [context][target]
                start = 2000 + i * 700
                seg = text[start:start + ctx_chars + 24]
                if len(seg) < ctx_chars + 24:
                    break
                ctx = enc.encode(seg[:ctx_chars])
                tgt = enc.encode(seg[ctx_chars:ctx_chars + 24])

                gen = greedy(model, ctx, n_gen=24)
                # how many generated tokens match the true continuation
                agree_with += sum(1 for a, b in zip(gen[:8], tgt[:8]) if a == b)

                # control: no context, start from the last 4 chars only
                bare = ctx[-4:] if len(ctx) >= 4 else ctx
                gen0 = greedy(model, bare, n_gen=24)
                agree_without += sum(1 for a, b in zip(gen0[:8], tgt[:8]) if a == b)

                lp_with += logprob_of(model, ctx, tgt)
                lp_without += logprob_of(model, bare, tgt)

                if i < 3:
                    samples.append({
                        "ctx": seg[:ctx_chars][-40:],
                        "true": seg[ctx_chars:ctx_chars + 16],
                        "gen_with": enc.decode(gen[:16]),
                        "gen_no_ctx": enc.decode(gen0[:16])})
            n = n_probe
            row["ctx_%d" % ctx_chars] = {
                "exact_match_with_ctx": round(agree_with / (n * 8), 3),
                "exact_match_no_ctx": round(agree_without / (n * 8), 3),
                "mean_lp_with_ctx": round(lp_with / n, 3),
                "mean_lp_no_ctx": round(lp_without / n, 3)}
            say("   context %3d chars | exact-match %.3f (no-ctx %.3f) | "
                "mean logprob %.2f (no-ctx %.2f)"
                % (ctx_chars,
                   agree_with / (n * 8), agree_without / (n * 8),
                   lp_with / n, lp_without / n))
            if ctx_chars == 384:
                say("\n   samples at 384-char context:")
                for s in samples:
                    say("      ...%s" % s["ctx"][-36:])
                    say("      TRUE   : %s" % s["true"])
                    say("      +ctx   : %s" % s["gen_with"])
                    say("      no-ctx : %s" % s["gen_no_ctx"])
                    say("")
        res[tag] = row
        del model
        torch.cuda.empty_cache()

    # ---------------- verdict ----------------
    say("== reading ==")
    say("   'exact-match' is the fraction of the first 8 generated tokens that equal the")
    say("   real continuation. A model that uses context should beat its own no-context")
    say("   control by a clear margin, and the margin should grow with context length.")
    best_gap = -1.0
    best_cfg = None
    for tag, row in res.items():
        for k, v in row.items():
            gap = v["exact_match_with_ctx"] - v["exact_match_no_ctx"]
            say("   %-12s %-9s gap %+.3f  (with %.3f vs without %.3f)"
                % (tag, k, gap, v["exact_match_with_ctx"], v["exact_match_no_ctx"]))
            if gap > best_gap:
                best_gap, best_cfg = gap, (tag, k)
    if best_gap > 0.15:
        verdict = ("CONTEXT IS USABLE -- at %s the model's continuation matches the real "
                   "text %+.0f%% more often when it is given the passage. The gap is what "
                   "a user would notice." % (best_cfg[1], 100 * best_gap))
    elif best_gap > 0.05:
        verdict = ("CONTEXT HELPS A LITTLE -- best gap %+.3f at %s. Measurable, but a "
                   "user would still see it wander." % (best_gap, best_cfg[1]))
    else:
        verdict = ("CONTEXT IS NOT USABLE YET -- best gap %+.3f. mean D (n134) is a real "
                   "signal but it has not turned into generated text that follows the "
                   "passage; at this size and budget the model tracks style, not content."
                   % best_gap)
    say("   -> %s" % verdict)

    json.dump({"results": res, "best_gap": round(best_gap, 3),
               "best_config": best_cfg, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
