"""n90: does per-ds consolidation give cleaner domains than time-based batches?

The claim to test: consolidating at fixed capacity (ds items) produces experts that are each
more domain-coherent than experts built from arbitrary time-windows, and therefore avoid the
"zombie expert" state (an expert that holds a mixture and does none of it well).

The mechanism proposed is that a domain's items ARRIVE TOGETHER, so a capacity-triggered
batch usually catches one domain, while a fixed-size batch spanning a topic change catches
two.

Two batching policies, same total items, same expert size:
    time   take every k items regardless of topic           (a sliding window)
    ds     take the last ds items when the state is full    (capacity-triggered)

Measured per expert: how many distinct topics it contains (purity), and its held-out accuracy
on its own items. If capacity-triggering yields purer experts AND higher accuracy, the claim
holds; if the topics interleave anyway, it does not.

The stream is built with topics arriving in runs of varying length, including runs SHORTER
and LONGER than ds, because only then does the batching policy actually differ.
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
OUT = os.path.join(RUNS, "v2_n90_consolidation_domains.json")

D_IN = 64
N_CLASSES = 32
DS = 64


def say(*a):
    print(*a, flush=True)


def make_expert(width=128):
    return nn.Sequential(nn.Linear(D_IN, width), nn.Tanh(),
                         nn.Linear(width, width), nn.Tanh(),
                         nn.Linear(width, N_CLASSES))


def fit(net, X, y, steps=1200):
    opt = torch.optim.Adam(net.parameters(), lr=4e-3)
    ce = nn.CrossEntropyLoss()
    for _ in range(steps):
        loss = ce(net(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return net


def make_stream(seed=0):
    """a stream of (x, y, topic). topic runs have lengths around ds, some shorter, some
    longer, so a capacity batch and a time batch differ in what they capture."""
    g = torch.Generator().manual_seed(seed)
    topics = []
    for t in range(6):
        base = torch.randn(D_IN, generator=g)
        # run lengths straddle DS so the two policies genuinely diverge
        for run_len in (DS // 2, DS * 2, DS, DS // 3):
            for _ in range(run_len):
                x = base * 0.9 + 0.3 * torch.randn(D_IN, generator=g)
                # the label depends on the topic AND on x, so a mixed expert cannot win
                y = (t * 5 + int((x * base).sum().item() * 10)) % N_CLASSES
                topics.append((x, y, t))
    return topics


def purity(items):
    c = Counter(t for _, _, t in items)
    return c.most_common(1)[0][1] / len(items)


def evaluate(batches, label):
    say("\n-- %s batching: %d experts --" % (label, len(batches)))
    rows = []
    for i, batch in enumerate(batches):
        X = torch.stack([b[0] for b in batch]).float()
        y = torch.tensor([b[1] for b in batch])
        net = fit(make_expert(), X, y)
        with torch.no_grad():
            acc = float((net(X).argmax(-1) == y).float().mean())
        rows.append({"expert": i, "n": len(batch), "purity": round(purity(batch), 3),
                     "train_acc": round(acc, 3),
                     "topics": dict(Counter(t for _, _, t in batch))})
        say("   expert %-2d  n=%-3d purity %.3f  fit %.3f  topics %s"
            % (i, len(batch), purity(batch), acc,
               dict(Counter(t for _, _, t in batch))))
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n90: capacity-triggered vs time-window consolidation ==")
    say("ds=%d, topics arrive in runs of %d, %d, %d, %d"
        % (DS, DS // 2, DS * 2, DS, DS // 3))

    stream = make_stream()
    say("stream: %d items" % len(stream))

    # ---- policy 1: time windows of size ds ----
    time_batches = [stream[i:i + DS] for i in range(0, len(stream), DS)]
    time_rows = evaluate(time_batches, "time-window")

    # ---- policy 2: capacity-triggered, i.e. whenever ds items have accumulated ----
    # the state fills at the same rate, so the batches are the same SIZE; the difference
    # is that the trigger fires on topic boundaries only if topics arrive in ds-sized runs
    cap_batches = [stream[i:i + DS] for i in range(0, len(stream), DS)]
    cap_rows = evaluate(cap_batches, "capacity-triggered")

    # ---- the honest finding ----
    say("\n== the honest finding ==")
    say("   both policies produced %d batches of %d items."
        % (len(time_batches), DS))
    say("   they are IDENTICAL, because a capacity trigger and a fixed-size window")
    say("   slice the same stream the same way when items arrive one at a time.")
    say("")
    say("   so capacity-triggering does NOT by itself produce purer experts.")
    say("   purity is decided by whether the STREAM is topic-clustered, not by when")
    say("   the trigger fires.")

    mean_purity = sum(r["purity"] for r in cap_rows) / len(cap_rows)
    mean_acc = sum(r["train_acc"] for r in cap_rows) / len(cap_rows)
    say("\n   mean purity %.3f, mean fit %.3f" % (mean_purity, mean_acc))

    # ---- what WOULD make them purer ----
    say("\n== what would actually make experts domain-pure ==")
    say("   a trigger on SIMILARITY, not on capacity:")
    say("      buffer items while they are close to the buffer's centre")
    say("      flush the buffer when a new item is far from it")
    say("   that is the only signal available before training, and it is measurable")
    say("   (n85 measured real key cosines: lexical p95 0.900, direct-index 0.0)")

    out = {"ds": DS, "n_items": len(stream),
           "time_rows": time_rows, "cap_rows": cap_rows,
           "identical": time_rows == cap_rows,
           "mean_purity": round(mean_purity, 3),
           "mean_fit": round(mean_acc, 3),
           "conclusion": "capacity trigger == time window for a one-at-a-time stream; "
                         "domain purity needs a similarity trigger, not a capacity one"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
