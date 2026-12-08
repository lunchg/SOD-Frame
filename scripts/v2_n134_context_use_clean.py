"""n134: measure context use with a length- and scale-free statistic.

Why the previous instrument failed, stated plainly so the mistake is not repeated:

  n133's metric required own < wrong AND own < a filler of repeated characters. The
  filler arm had a perplexity five to six times LOWER than real Chinese, because
  "的的的的..." is trivially predictable. That made the conjunction impossible for any
  model and produced a flat 0.000 across 20000 steps -- an artefact of the arm, not a
  property of the model.

  n133's own perplexities also drifted upward (786 -> 1575) while training loss fell
  (4.99 -> 3.32), which means perplexity on the probe is confounded: it depends on how
  predictable the whole context is, not on whether that context is the RIGHT one.

The statistic used here removes both confounds:

    D(t) = log p(t | correct context) - log p(t | wrong context)

  same token, same position, same total length, two contexts. No absolute perplexity is
  compared anywhere. A model that uses context gives D(t) > 0 for most t; a model that
  ignores it gives D(t) distributed around 0.

Reported: mean D, the fraction of tokens with D > 0, and a per-probe sign test. Two
checkpoints are compared (4000 and 20000 steps) so the question is whether training
moves the statistic at all.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n134_context_use_clean.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DEV = "cuda"


def say(*a):
    print(*a, flush=True)


def read_ids(enc, nchars, offset):
    with io.open(CORPUS, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(int(nchars * 3.2))
    for cut in range(4):
        try:
            return enc.encode(raw[:len(raw) - cut].decode("utf-8"))
        except UnicodeDecodeError:
            continue
    return enc.encode(raw.decode("utf-8", errors="replace"))


def build(enc, ckpt):
    import sod_layer as SL
    from sod_v1_config import SODConfig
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
        m.eval()
        return m, blob.get("steps", -1)
    return m.eval(), 0


@torch.no_grad()
def token_logprobs(model, ctx, cont):
    """log p(t) for each token of cont, conditioned on ctx + the tokens before it"""
    seq = torch.tensor([list(ctx) + list(cont)], device=DEV)
    lg, _ = model(seq, None, state_in=None, return_state=True)
    lp = torch.log_softmax(lg[0].float(), dim=-1)
    out = []
    start = len(ctx)
    for i, tok in enumerate(cont):
        pos = start + i - 1          # logits at pos predict token pos+1
        out.append(float(lp[pos, tok]))
    return out


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))

    # probe text from a held-out region, away from the training slice
    ids = read_ids(enc, 600_000, 30_000_000)
    CTX, CONT, STRIDE = 96, 16, 257
    probes = []
    for start in range(0, len(ids) - (CTX + CONT), STRIDE):
        ctx = ids[start:start + CTX]
        cont = ids[start + CTX:start + CTX + CONT]
        probes.append((ctx, cont))
        if len(probes) >= 120:
            break
    say("probes %d (context %d tok, continuation %d tok from held-out text)"
        % (len(probes), CTX, CONT))

    results = {}
    for label, ckpt in (("4000 steps", os.path.join(RUNS, "ckpt_n121_trained.pt")),
                        ("20000 steps", os.path.join(RUNS, "ckpt_n133.pt"))):
        model, steps = build(enc, ckpt)
        say("\n== %s (checkpoint says %d steps) ==" % (label, steps))

        # build the wrong-context arm by shifting the context far away in the same text
        deltas = []
        per_probe = []
        for i, (ctx, cont) in enumerate(probes):
            j = (i + 53) % len(probes)
            other_ctx = probes[j][0]        # same length, unrelated content
            lp_own = token_logprobs(model, ctx, cont)
            lp_wrong = token_logprobs(model, other_ctx, cont)
            d = [a - b for a, b in zip(lp_own, lp_wrong)]
            deltas.extend(d)
            per_probe.append(sum(d) / len(d))

        n = len(deltas)
        pos = sum(1 for d in deltas if d > 0)
        mean_d = sum(deltas) / n
        probes_positive = sum(1 for p in per_probe if p > 0)
        say("   tokens %d | mean D %+0.4f | D>0 on %.3f of tokens | probes positive %.3f"
            % (n, mean_d, pos / n, probes_positive / len(per_probe)))
        say("   (a model that ignores context gives mean D ~= 0 and D>0 ~= 0.50)")
        results[label] = {"tokens": n, "mean_D": round(mean_d, 4),
                          "frac_positive": round(pos / n, 3),
                          "probes_positive": round(probes_positive / len(per_probe), 3),
                          "steps": steps}
        del model
        torch.cuda.empty_cache()

    # ---------------- verdict ----------------
    say("\n== reading ==")
    for k, v in results.items():
        say("   %-12s mean D %+0.4f  D>0 %.3f  probes+ %.3f"
            % (k, v["mean_D"], v["frac_positive"], v["probes_positive"]))
    best = max(results.values(), key=lambda v: v["mean_D"])
    if best["frac_positive"] >= 0.60 and best["mean_D"] > 0.05:
        verdict = ("CONTEXT IS USED -- mean D %+.3f with %.0f%% of tokens preferring the "
                   "correct context. The model distinguishes right from wrong context; "
                   "the store (n132: 0.82 MB, 0.850 retrieval) has a consumer."
                   % (best["mean_D"], 100 * best["frac_positive"]))
    elif best["frac_positive"] >= 0.55:
        verdict = ("WEAK BUT PRESENT -- D>0 on %.0f%% of tokens, mean D %+.3f. A real "
                   "but small effect; scaling training or model size is the lever."
                   % (100 * best["frac_positive"], best["mean_D"]))
    else:
        verdict = ("NOT USED -- mean D %+.3f, D>0 on %.0f%% of tokens, i.e. within noise "
                   "of a coin flip. Over 20000 steps the model never learns to prefer "
                   "the matching context. At this size the context pathway is absent."
                   % (best["mean_D"], 100 * best["frac_positive"]))
    say("   -> %s" % verdict)

    json.dump({"results": results, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
