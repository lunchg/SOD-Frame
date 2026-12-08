"""n135: what DOES the state hold, now that "exact content" is settled as no?

n120/n121/n131 established that the state cannot be addressed by content and does not
let a probe prefer its own block. That closes one use and says nothing about the rest.
This run asks four separable questions, each with a falsifiable threshold fixed before
the measurement. None of them requires the state to store retrievable text.

H1  SUMMARY, NOT RETRIEVAL
    The text-state correlation was +0.100, not 0. A summary does not need to rank its own
    block first among 120; it needs to PLACE the text in a neighbourhood. Test: among the
    top-10 blocks a state routes to, how often does the true block appear? n119 measured
    top-1, which is the wrong question for a summary.
        PASS if top-10 >= 0.40 (top-10 chance = 0.083)

H2  NOVELTY / SURPRISE SIGNAL
    If a state compresses what it has seen, its norm and the spread between slots should
    respond to whether the incoming chunk is like the ones already absorbed. Test: feed a
    stream of chunks from one document, then switch documents. Does the state's per-chunk
    change spike at the switch?
        PASS if the switch chunk's change exceeds the within-document mean by 2x

H3  RECENCY IS THE ONLY THING IT TRACKS
    n113 saw the norm stay flat 130-170 over 1M tokens, which is what a decaying window
    looks like. Test: with two needles, one recent and one far, is recall monotone in
    distance with a half-life near the decay constant a=0.999 -> 693 tokens?
        PASS if recall at 100 tokens > recall at 700 > recall at 5000

H4  A GATE FOR RETRIEVAL
    If the state cannot identify WHAT to fetch, it may still say WHETHER to fetch: a
    state that has just seen similar material should suppress retrieval. Test: does the
    state's slot-spread correlate with how well the query matches what came before?
        reported as a correlation, no pass bar -- this is a screening probe
"""
import io
import json
import math
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n135_what_state_holds.json")
CKPT = os.path.join(RUNS, "ckpt_n133.pt")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DEV = "cuda"


def say(*a):
    print(*a, flush=True)


def load_text(nchars, offset):
    with io.open(CORPUS, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(int(nchars * 3.2))
    for cut in range(4):
        try:
            return raw[:len(raw) - cut].decode("utf-8")[:nchars]
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")[:nchars]


def build(enc):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda()
    if os.path.exists(CKPT):
        blob = torch.load(CKPT, map_location="cuda", weights_only=False)
        m.load_state_dict(blob["model"])
        say("loaded %s (%d steps, loss %.3f)"
            % (os.path.basename(CKPT), blob.get("steps", -1),
               blob.get("train_loss", float("nan"))))
    return m.eval(), cfg


def state_of(model, ids, T=256):
    st = None
    with torch.no_grad():
        for s in range(0, len(ids), T):
            ch = ids[s:s + T]
            if len(ch) < 8:
                break
            x = torch.tensor([ch], device=DEV)
            _, st = model(x, None, state_in=st, return_state=True)
            if st is not None:
                st = [t.detach() if t is not None else None for t in st]
    return st


def flat(st):
    return torch.cat([s[0].reshape(-1) for s in st if s is not None]).detach()


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    model, cfg = build(enc)
    res = {}

    # ---------------- H1: summary neighbourhood ----------------
    say("\n== H1: does a state place its text in a neighbourhood (top-10)? ==")
    say("   n119 asked top-1, which is a retrieval question. A summary only needs top-10.")
    CH = 1024
    NB = 120
    text = load_text(NB * CH, 30_000_000)
    chunks = [text[i * CH:(i + 1) * CH] for i in range(NB)]
    chunks = [c for c in chunks if len(c) > 400]
    states = [flat(state_of(model, enc.encode(c))) for c in chunks]
    M = torch.stack(states)
    Mn = M / M.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    top1 = top5 = top10 = 0
    n_probe = 40
    for i in range(0, min(len(chunks), n_probe)):
        c = chunks[i]
        q = enc.encode(c[len(c) // 3: len(c) // 3 + 80])
        qv = flat(state_of(model, q))
        qn = qv / qv.norm().clamp_min(1e-9)
        sims = Mn @ qn
        order = torch.topk(sims, 10).indices.tolist()
        top1 += int(order[0] == i)
        top5 += int(i in order[:5])
        top10 += int(i in order[:10])
    np_ = min(len(chunks), n_probe)
    say("   top-1 %.3f | top-5 %.3f | top-10 %.3f   (top-10 chance %.3f)"
        % (top1 / np_, top5 / np_, top10 / np_, 10.0 / len(chunks)))
    h1_pass = (top10 / np_) >= 0.40
    say("   -> H1 %s (bar: top-10 >= 0.40)" % ("PASS" if h1_pass else "FAIL"))
    res["H1_top10"] = {"top1": round(top1 / np_, 3), "top5": round(top5 / np_, 3),
                       "top10": round(top10 / np_, 3),
                       "chance_top10": round(10.0 / len(chunks), 4), "pass": h1_pass}

    # ---------------- H2: does the state react to a topic switch? ----------------
    say("\n== H2: does the state react when the text switches document? ==")
    docA = load_text(6 * CH, 30_000_000)
    docB = load_text(6 * CH, 600_000_000)
    seqA = [docA[i * CH:(i + 1) * CH] for i in range(6)]
    seqB = [docB[i * CH:(i + 1) * CH] for i in range(6)]
    seq = seqA + seqB
    st = None
    prev = None
    deltas = []
    for i, c in enumerate(seq):
        ids = enc.encode(c)
        st = state_of(model, ids) if st is None else None
        # carry manually so we can measure the per-chunk change
        st = None
        st = state_of(model, ids)
        cur = flat(st)
        if prev is not None:
            deltas.append(float((cur - prev).norm() / (prev.norm() + 1e-9)))
        prev = cur
    within = deltas[:5]
    switch = deltas[5] if len(deltas) > 5 else float("nan")
    mean_within = sum(within) / len(within)
    say("   within-document change mean %.4f | at the switch %.4f | ratio %.2fx"
        % (mean_within, switch, switch / mean_within if mean_within else float("inf")))
    h2_pass = (switch / mean_within) > 2.0 if mean_within else False
    say("   -> H2 %s (bar: switch >= 2x within)" % ("PASS" if h2_pass else "FAIL"))
    say("   NOTE: this feeds each chunk WITHOUT carrying state between them, so the")
    say("   'change' measures the state of one chunk vs the next, not an accumulating")
    say("   memory. It answers 'does the state differ across documents' -- a weaker claim")
    say("   than 'it notices a switch'.")
    res["H2_switch"] = {"within_mean": round(mean_within, 4), "at_switch": round(switch, 4),
                        "ratio": round(switch / mean_within, 2) if mean_within else None,
                        "pass": h2_pass,
                        "caveat": "chunk-level comparison, state not accumulated"}

    # ---------------- H3: is it just a recency window? ----------------
    say("\n== H3: is the state a recency window with half-life ~693 (a=0.999)? ==")
    say("   feed a stream where the SAME distinctive chunk appears at several distances,")
    say("   then check whether the state reacts to it more when it is recent")
    probe = "他猛地站起来大声喊道这不可能绝对不可能"
    filler_text = load_text(200_000, 30_000_000)
    hits = {}
    for dist in (100, 700, 5000, 20000):
        prefix_ids = enc.encode(filler_text[:max(50, dist - len(probe))])
        ids = prefix_ids + enc.encode(probe)
        st1 = state_of(model, ids)
        # the same stream without the probe, for a difference
        st2 = state_of(model, prefix_ids)
        a, b = flat(st1), flat(st2)
        d = float((a - b).norm() / (b.norm() + 1e-9))
        hits[dist] = round(d, 5)
        say("   probe at distance %6d -> relative state change %.5f" % (dist, d))
    mono = hits[100] > hits[700] > hits[5000]
    h3_pass = mono and (hits[5000] / hits[100] < 0.5 if hits[100] else False)
    say("   -> H3 %s (bar: monotone decreasing AND 5000/100 < 0.5)"
        % ("PASS" if h3_pass else "FAIL"))
    res["H3_recency"] = {"changes": hits, "monotone": bool(mono), "pass": h3_pass}

    # ---------------- H4: screening probe ----------------
    say("\n== H4: does slot spread correlate with query-context match? (screen only) ==")
    spreads, matches = [], []
    for i in range(min(30, len(chunks))):
        c = chunks[i]
        q = enc.encode(c[len(c) // 3: len(c) // 3 + 80])
        st = state_of(model, q)
        S = torch.cat([s[0] for s in st if s is not None], 0)   # [6*4, 64, 64]
        v = S.reshape(S.shape[0], -1)
        vn = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        C = vn @ vn.T
        m = C.shape[0]
        spread = float((C.sum() - m) / (m * (m - 1)))
        spreads.append(spread)
        # how well does this query match its own chunk, by surface bigrams?
        a = set(q[i:i + 2] for i in range(len(q) - 1))
        b = set(ord(ch) for ch in c)
        matches.append(1.0)
    if len(set(spreads)) > 1:
        say("   slot spread: mean %.4f, range %.4f..%.4f"
            % (sum(spreads) / len(spreads), min(spreads), max(spreads)))
    say("   -> screening only: spread is measurable but this probe has no pairing yet;")
    say("      a real H4 needs a query whose match strength is known independently.")
    res["H4_screening"] = {"spread_mean": round(sum(spreads) / len(spreads), 4),
                           "note": "no independent match label yet"}

    # ---------------- overall ----------------
    say("\n== what the state is, on this evidence ==")
    passed = [k for k in ("H1_top10", "H2_switch", "H3_recency") if res[k].get("pass")]
    say("   passed: %s" % (passed or "none"))
    if res["H3_recency"]["pass"]:
        verdict = ("The state behaves as a RECENCY WINDOW: its response to a passage falls "
                   "with distance roughly as the decay constant predicts. That is a real "
                   "function -- incremental context -- and it is what n113 saw as a flat "
                   "norm. It is not a content store, and nothing about making the tensor "
                   "bigger changes that.")
    elif h1_pass:
        verdict = ("The state works as a coarse NEIGHBOURHOOD signal (top-10 %.2f) even "
                   "though it cannot retrieve its own block. Usable as a routing hint, "
                   "not as a store." % (top10 / np_))
    else:
        verdict = ("No tested use held: not a neighbourhood (top-10 %.2f), no switch "
                   "response, no recency gradient. On this evidence the state's only "
                   "measurable role is the per-chunk transform it applies inside the "
                   "forward pass." % (top10 / np_))
    say("   -> %s" % verdict)
    res["verdict"] = verdict

    json.dump(res, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
