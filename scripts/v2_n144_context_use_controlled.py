"""n144: stage 1 done properly -- separate "knows the word" from "uses the context".

n143's stage 1 said retrieved tokens do not help (own vs decoy +0.005 at top-5) and the
result could not be trusted for four reasons. Each has a name and a fix:

  FIX 1  PRE-TRAINED KNOWLEDGE
         A char-level model already predicts common characters correctly with no context
         at all -- those tokens say nothing about context USE. n143's top-5 of 0.55 across
         all three arms is the signature of exactly that. So score only the tokens the
         model gets WRONG with the neutral arm, and ask whether context fixes those.

         This is the distinction the Pop Quiz paper draws (context utilization vs
         pre-trained knowledge); a metric that mixes them cannot detect either.

  FIX 2  CONTIGUITY
         n143 spliced a page's FIRST 256 chars in front of its LAST 64. Those are not
         adjacent, so the "right" context was not actually the context of the target. Use
         the 128 characters immediately preceding the target, uncut.

  FIX 3  EQUAL LENGTH
         n132 was fooled comparing a 148-token context with a 20-token one. All three arms
         get exactly the same number of context tokens; the neutral arm gets a filler of
         the same length (a repeated common character), not nothing.

  FIX 4  CONTROLLED COUNTERFACTUAL
         Same probe, same length, only the context content differs:
             correct   the text that really precedes the target
             wrong     another page's text of the same length
             filler    one character repeated, same length
         Any difference is then attributable to content alone.

Instrument: for each probe position, the model reads [context][target prefix] and we score
only the FIRST target token, which is the one the context is supposed to inform. Scoring
only "hard" tokens (wrong under the filler arm) keeps pre-trained knowledge out of the
average.

Reported per arm: accuracy on all tokens AND on hard tokens only, for two checkpoints.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n144_context_use_controlled.json")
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
        say("   loaded %s (%d steps)"
            % (os.path.basename(ckpt), blob.get("steps", -1)))
    return m.eval()


@torch.no_grad()
def predict_next(model, ids):
    x = torch.tensor([ids[-512:]], device="cuda")
    lg, _ = model(x, None, state_in=None, return_state=True)
    row = lg[0, -1].float()
    return int(row.argmax()), row.topk(5).indices.tolist()


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))

    text = load_text(120_000)
    CTX = 128                      # context length in chars, identical in all arms
    n_probe = 200
    stride = 400

    probes = []
    for k in range(n_probe):
        start = 2000 + k * stride
        if start + CTX + 2 > len(text):
            break
        ctx = text[start:start + CTX]           # the text that really precedes the target
        tgt_char = text[start + CTX]            # the character to predict
        other_start = 2000 + ((k + 137) % n_probe) * stride
        wrong = text[other_start:other_start + CTX]
        filler = "的" * CTX
        probes.append({"own": ctx, "wrong": wrong, "fill": filler, "tgt": tgt_char})
    say("probes %d (context %d chars, all three arms equal length)" % (len(probes), CTX))

    results = {}
    for tag, ckpt in (("4000 steps", os.path.join(RUNS, "ckpt_n121_trained.pt")),
                      ("20000 steps", os.path.join(RUNS, "ckpt_n133.pt"))):
        if not os.path.exists(ckpt):
            say("   %s: missing, skipped" % tag)
            continue
        say("\n== %s ==" % tag)
        model = build(enc, ckpt)
        arms = {"own": [], "wrong": [], "fill": []}
        for p in probes:
            tgt = enc.stoi.get(p["tgt"], enc.unk)
            for arm in arms:
                pred, top5 = predict_next(model, enc.encode(p[arm]))
                arms[arm].append({"ok1": pred == tgt, "ok5": tgt in top5, "tgt": tgt})

        n = len(probes)
        acc1 = {a: sum(r["ok1"] for r in arms[a]) / n for a in arms}
        acc5 = {a: sum(r["ok5"] for r in arms[a]) / n for a in arms}

        # FIX 1: keep only tokens the model gets WRONG with the neutral filler arm.
        # Those are the ones pre-trained knowledge cannot explain, so any gain there is
        # context use.
        hard = [i for i, r in enumerate(arms["fill"]) if not r["ok1"]]
        hard_acc1 = ({a: sum(arms[a][i]["ok1"] for i in hard) / max(1, len(hard))
                      for a in arms} if hard else {})

        say("   all tokens (n=%d):" % n)
        say("      top-1  own %.3f | wrong %.3f | filler %.3f"
            % (acc1["own"], acc1["wrong"], acc1["fill"]))
        say("      top-5  own %.3f | wrong %.3f | filler %.3f"
            % (acc5["own"], acc5["wrong"], acc5["fill"]))
        if hard:
            say("   hard tokens only (filler got them wrong, n=%d = %.0f%% of all):"
                % (len(hard), 100 * len(hard) / n))
            say("      top-1  own %.3f | wrong %.3f | filler %.3f"
                % (hard_acc1["own"], hard_acc1["wrong"], hard_acc1["fill"]))
            say("      own - wrong = %+.3f | own - filler = %+.3f"
                % (hard_acc1["own"] - hard_acc1["wrong"],
                   hard_acc1["own"] - hard_acc1["fill"]))
        results[tag] = {"n": n, "all_top1": {k: round(v, 3) for k, v in acc1.items()},
                        "all_top5": {k: round(v, 3) for k, v in acc5.items()},
                        "n_hard": len(hard),
                        "hard_top1": {k: round(v, 3) for k, v in hard_acc1.items()}}
        del model
        torch.cuda.empty_cache()

    # ---------------- verdict ----------------
    say("\n== reading ==")
    say("   pre-trained knowledge explains the easy tokens; only the hard ones can show")
    say("   context use. The comparison that matters is own vs wrong on hard tokens.")
    best = -1.0
    for tag, r in results.items():
        if r.get("hard_top1"):
            g = r["hard_top1"]["own"] - r["hard_top1"]["wrong"]
            say("   %-12s hard top-1: own %.3f vs wrong %.3f -> %+.3f"
                % (tag, r["hard_top1"]["own"], r["hard_top1"]["wrong"], g))
            best = max(best, g)
    if best > 0.10:
        verdict = ("CONTEXT IS USED ON HARD TOKENS (%+.3f). n143's null result was the "
                   "instrument: it averaged over tokens the model already knows." % best)
    elif best > 0.03:
        verdict = ("WEAK BUT REAL (%+.3f on hard tokens). The model uses context for a "
                   "small slice of predictions." % best)
    else:
        verdict = ("NO CONTEXT USE EVEN ON HARD TOKENS (%+.3f). With equal lengths, "
                   "contiguous context, and pre-trained knowledge excluded, the model does "
                   "not exploit the passage. This is a model-capability limit, not a store "
                   "defect." % best)
    say("   -> %s" % verdict)

    json.dump({"results": results, "best_hard_gain": round(best, 3),
               "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
