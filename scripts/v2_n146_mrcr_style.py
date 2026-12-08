"""n146: the MRCR-style test -- can the model retrieve a fact across a DISTANCE?

The external comparison that matters is not Qwen-0.5B (whose window is short); it is the
large models that advertise 128k-1M. Their published numbers on MRCR-style retrieval are:

    128k context -> 84.9%
      1M context -> 26.3%      (Google's own technical report, via a secondary summary)

So a 1M-token window is not a 1M-token ability. Our architecture streams 1M tokens through a
384 KB state and puts only a small window in exact attention, which is a different trade:
the question is how far back a fact can be retrieved at all.

Design, following n144's fixes (equal-length arms, pre-trained knowledge excluded):

  PLANT   a rare identifier (a name that appears nowhere else in the probe text) at the
          head of a long filler passage.
  DISTANCE  the amount of unrelated text between the name and the query.
  QUERY   ask the model to produce the name, presented as the beginning of the sentence
          that originally contained it: "...那个名字是" + the first character of the name.
  SCORE   whether the planted name is the model's top-1 / top-5 next character.

CONTROL: the same query with the name REMOVED from the passage (replaced by filler). If the
model answers correctly in that arm it is guessing from prior knowledge or from the
sentence pattern, not retrieving.

If accuracy collapses as distance grows, that measures the retention profile -- the same
thing the large-model numbers express. If it stays flat at short distance but dies past a
few hundred characters, that matches n145's expectation from the local-attention
mechanism.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n146_mrcr_style.json")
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
def next_dist(model, ids):
    x = torch.tensor([ids[-1024:]], device="cuda")
    lg, _ = model(x, None, state_in=None, return_state=True)
    row = lg[0, -1].float()
    return int(row.argmax()), row.topk(5).indices.tolist()


# rare characters that stand in for a unique name. One character, so a single prediction
# decides the trial, and none of them is common enough to be guessed.
NAMES = list("邝邬郇鄢訾嵇仝芮贲逄郗闫隗眭蒯")


def make_trial(enc, filler, name, distance, plant=True):
    """build [planted name] + [distance chars of filler] + [query]"""
    gap = filler[:distance] if distance > 0 else ""
    head = ("他叫%s，" % name) if plant else ("他叫某人，")
    q = "后来大家又提起那个名字，他还是那个"
    return enc.encode(head + gap + q)


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    filler = load_text(200_000)

    distances = [0, 64, 256, 1024, 4096]
    n_trial_per_cell = 24
    res = {}

    for tag, ckpt in (("4000 steps", os.path.join(RUNS, "ckpt_n121_trained.pt")),
                      ("20000 steps", os.path.join(RUNS, "ckpt_n133.pt"))):
        if not os.path.exists(ckpt):
            say("   %s missing, skipped" % tag)
            continue
        say("\n== %s ==" % tag)
        model = build(enc, ckpt)
        row = {}
        for dist in distances:
            planted_ok = removed_ok = 0
            n = 0
            for k in range(n_trial_per_cell):
                name = NAMES[k % len(NAMES)]
                tgt = enc.stoi.get(name, enc.unk)
                offset = k * 37
                f = filler[offset:]
                ids_planted = make_trial(enc, f, name, dist, plant=True)
                ids_removed = make_trial(enc, f, name, dist, plant=False)
                p1, p5 = next_dist(model, ids_planted)
                p1r, _ = next_dist(model, ids_removed)
                planted_ok += int(p1 == tgt)
                removed_ok += int(p1r == tgt)
                n += 1
            acc = planted_ok / n
            ctrl = removed_ok / n
            row[dist] = {"planted": round(acc, 3), "removed": round(ctrl, 3),
                         "gain": round(acc - ctrl, 3), "n": n}
            say("   distance %5d chars | recalled %.3f | without the name %.3f | gain %+.3f"
                % (dist, acc, ctrl, acc - ctrl))
        res[tag] = row
        del model
        torch.cuda.empty_cache()

    # ---------------- verdict ----------------
    say("\n== reading ==")
    say("   'recalled' is how often the planted name is the model's next character;")
    say("   'without the name' is the same query with the name deleted -- if that arm also")
    say("   scores, the answer came from the sentence pattern, not from retrieval.")
    for tag, row in res.items():
        d0 = row.get(0, {}).get("gain", 0)
        far = [(d, v["gain"]) for d, v in row.items() if d >= 256]
        gap = min((g for _, g in far), default=0)
        say("   %-12s gain at distance 0: %+.3f | worst beyond 256 chars: %+.3f"
            % (tag, d0, gap))
        # where does it fall to half of the near value?
        half = None
        for d in sorted(row):
            if d0 > 0.05 and row[d]["gain"] < d0 * 0.5:
                half = d
                break
        say("      half-retention distance: %s"
            % (("%d chars" % half) if half else "not reached within the tested range"))

    def retention(tag):
        row = res.get(tag, {})
        if not row or row.get(0, {}).get("gain", 0) <= 0.05:
            return None
        d0 = row[0]["gain"]
        return [(d, row[d]["gain"] / d0) for d in sorted(row)]

    for tag in res:
        r = retention(tag)
        if r:
            say("   %-12s retention vs distance 0: %s"
                % (tag, ", ".join("%d:%.2f" % (d, v) for d, v in r)))

    best_tag = max(res, key=lambda t: res[t].get(0, {}).get("gain", 0)) if res else None
    if best_tag and res[best_tag].get(0, {}).get("gain", 0) > 0.3:
        verdict = ("RETRIEVAL WORKS AT SHORT DISTANCE -- %s recalls the planted name "
                   "%.0f%% of the time when it is adjacent. Retention beyond that is in "
                   "the per-distance rows." % (best_tag,
                                               100 * res[best_tag][0]["gain"]))
    else:
        verdict = ("NO RETRIEVAL EVEN AT DISTANCE 0 -- the model does not reproduce a name "
                   "it has just been shown. That is a capability result about this "
                   "checkpoint, not about the memory architecture.")
    say("   -> %s" % verdict)

    json.dump({"results": res, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
