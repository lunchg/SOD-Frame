"""n92: fix n91's grouping bug and measure whether similarity grouping actually helps.

n91 produced ZERO groups at every threshold, which is a bug, not a finding. Two defects:

    1  on a mismatch it did `cur = [(x, y, t)]`, discarding the accumulated batch whenever
       it was smaller than min_size -- so with interleaved topics every item mismatched and
       nothing was ever flushed
    2  it compared each item to a RUNNING centre of the current buffer, so as the buffer grew
       the centre drifted and the first items no longer matched it

The fix is the standard online-clustering shape:
    keep a buffer and its centre
    assign the item to the NEAREST EXISTING GROUP centre (not just the current one)
    create a new group when no centre is close enough
    flush at the end

That means groups can be re-opened, which is what makes interleaved topics survivable.

Measured on the same interleaved stream as n91:
    purity and fit for fixed-size batches
    purity and fit for similarity grouping, at several thresholds
    the number of groups formed

The comparison is what decides whether the user's proposal holds.
"""
import io
import json
import os
import sys
from collections import Counter

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n92_grouping_fixed.json")

D_IN = 64
N_CLASSES = 32
DS = 64


def say(*a):
    print(*a, flush=True)


def make_expert(width=128):
    return nn.Sequential(nn.Linear(D_IN, width), nn.Tanh(),
                         nn.Linear(width, width), nn.Tanh(),
                         nn.Linear(width, N_CLASSES))


def fit(net, X, y, steps=1500):
    opt = torch.optim.Adam(net.parameters(), lr=4e-3)
    ce = nn.CrossEntropyLoss()
    for _ in range(steps):
        loss = ce(net(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return net


def make_stream(seed=0, interleaved=True):
    g = torch.Generator().manual_seed(seed)
    bases = [torch.randn(D_IN, generator=g) for _ in range(6)]
    stream = []
    for step in range(384):
        t = step % 6 if interleaved else step // 64
        base = bases[t]
        x = base * 0.9 + 0.3 * torch.randn(D_IN, generator=g)
        y = (t * 5 + int((x * base).sum().item() * 10)) % N_CLASSES
        stream.append((x, y, t))
    return stream


def purity(items):
    if not items:
        return 0.0
    c = Counter(t for _, _, t in items)
    return c.most_common(1)[0][1] / len(items)


def eval_batches(batches, label, show=4):
    rows = []
    for i, b in enumerate(batches):
        if len(b) < 8:
            continue
        X = torch.stack([z[0] for z in b]).float()
        y = torch.tensor([z[1] for z in b])
        net = fit(make_expert(), X, y)
        with torch.no_grad():
            acc = float((net(X).argmax(-1) == y).float().mean())
        rows.append({"expert": i, "n": len(b), "purity": round(purity(b), 3),
                     "fit": round(acc, 3),
                     "topics": dict(Counter(t for _, _, t in b))})
    mp = sum(r["purity"] for r in rows) / len(rows) if rows else 0.0
    mf = sum(r["fit"] for r in rows) / len(rows) if rows else 0.0
    say("\n-- %s: %d experts --" % (label, len(rows)))
    for r in rows[:show]:
        say("   expert %-2d n=%-3d purity %.3f fit %.3f topics %s"
            % (r["expert"], r["n"], r["purity"], r["fit"], r["topics"]))
    if len(rows) > show:
        say("   ... %d more" % (len(rows) - show))
    say("   mean purity %.3f   mean fit %.3f" % (mp, mf))
    return rows, mp, mf


def group_by_similarity(stream, thr=0.8, min_size=8):
    """online clustering: assign to the nearest existing centre, or open a new group.

    The n91 version compared only against the CURRENT buffer centre, which drifted. This
    one keeps every centre alive, so interleaved topics can return to their group.
    """
    groups = []          # list of dicts: {items, centre}

    def unit(v):
        return v / v.norm().clamp_min(1e-9)

    for x, y, t in stream:
        xn = unit(x)
        if not groups:
            groups.append({"items": [(x, y, t)], "sum": xn.clone(), "n": 1})
            continue
        sims = [float(xn @ unit(g["sum"])) for g in groups]
        j = int(torch.tensor(sims).argmax())
        if sims[j] >= thr:
            groups[j]["items"].append((x, y, t))
            groups[j]["sum"] += xn
            groups[j]["n"] += 1
        else:
            groups.append({"items": [(x, y, t)], "sum": xn.clone(), "n": 1})

    return [g["items"] for g in groups if len(g["items"]) >= min_size]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n92: similarity grouping, fixed ==")
    say("bug in n91: batch discarded on every mismatch; centre drifted. both fixed.")

    stream = make_stream(interleaved=True)
    say("\nstream: %d items, 6 topics round-robin (worst case for any batching)"
        % len(stream))

    # baseline
    fixed = [stream[i:i + DS] for i in range(0, len(stream), DS)]
    fr, fp, ff = eval_batches(fixed, "fixed-size batches")

    # grouping at several thresholds
    best = None
    results = {}
    for thr in (0.5, 0.7, 0.85, 0.95):
        gb = group_by_similarity(stream, thr=thr)
        gr, gp, gf = eval_batches(gb, "similarity grouping (thr=%.2f)" % thr)
        results[thr] = {"n_groups": len(gb),
                        "mean_purity": round(gp, 4),
                        "mean_fit": round(gf, 4),
                        "sizes": [len(b) for b in gb]}
        if gp > (best["purity"] if best else -1):
            best = {"thr": thr, "purity": gp, "fit": gf, "n": len(gb)}

    say("\n== comparison on the SAME interleaved stream ==")
    say("   %-12s %-10s %-10s %-10s" % ("policy", "groups", "purity", "fit"))
    say("   %-12s %-10d %-10.3f %-10.3f" % ("fixed-size", len(fr), fp, ff))
    for thr, r in results.items():
        say("   %-12s %-10d %-10.3f %-10.3f"
            % ("grouped %.2f" % thr, r["n_groups"], r["mean_purity"], r["mean_fit"]))

    gain = best["purity"] - fp if best else 0
    say("\n   best grouping: thr=%.2f, purity %.3f vs fixed %.3f  (delta %+.3f)"
        % (best["thr"] if best else 0, best["purity"] if best else 0, fp, gain))

    if gain > 0.10:
        verdict = ("similarity grouping DOES raise purity (%+.3f) -- the proposal holds"
                   % gain)
    elif gain > 0:
        verdict = "a small gain (%+.3f); not decisive" % gain
    else:
        verdict = "no gain -- grouping did not beat fixed-size batches on this stream"
    say("   -> %s" % verdict)

    # ---- the ordered-stream control ----
    say("\n== control: the SAME grouping on a topic-ordered stream ==")
    ordered = make_stream(interleaved=False)
    ob = group_by_similarity(ordered, thr=best["thr"] if best else 0.85)
    orow, op, of = eval_batches(ob, "grouped, ordered stream", show=3)
    say("   ordered+purity %.3f vs interleaved+grouped %.3f"
        % (op, best["purity"] if best else 0))
    say("   -> order matters: %s"
        % ("grouping recovers most of what ordering gives"
           if best and best["purity"] >= op * 0.9 else
           "grouping does not recover what ordering gives"))

    out = {"fixed": {"n": len(fr), "purity": round(fp, 4), "fit": round(ff, 4)},
           "grouped": {str(k): v for k, v in results.items()},
           "best": {"thr": best["thr"], "purity": round(best["purity"], 4),
                    "fit": round(best["fit"], 4)} if best else None,
           "ordered_control": {"purity": round(op, 4), "fit": round(of, 4)},
           "verdict": verdict}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
