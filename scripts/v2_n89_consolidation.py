"""n89: consolidation -- can an expert absorb a full state, freeing it for reuse?

The proposal, stated precisely:

    1  the state fills to capacity (ds=256 -> 256 items)
    2  train an expert on those 256 (key, value) pairs
    3  EMPTY the state; the knowledge now lives in the expert's parameters
    4  refill the state with new items -> total capacity grows by 256 per expert

and the essential guard: a limit on how many items one expert can absorb before the transfer
stops being reliable. That limit is what this probe measures.

The gate comes first, because n76/n77/n88 all failed by measuring the wrong thing:

    GATE  the expert must reproduce ITS OWN training pairs exactly.
          Memorisation is the easiest possible task; if this fails, nothing else is meaningful.

Then, for N in {32, 64, 128, 256, 512, 1024}:
    absorb accuracy on the stored items (must be 100% to be lossless)
    the parameter cost of absorbing N items
    whether a SECOND expert can absorb a further N (the reuse claim)
"""
import io
import json
import os
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n89_consolidation.json")

DS = 256
VW = 512


def say(*a):
    print(*a, flush=True)


def keyvec(k, d=DS, seed=4242):
    """a distinct, non-colliding key per item: direct index (n86: the only encoding that
    measured 1.000). Items beyond ds wrap, which is exactly the state's own limit."""
    v = torch.zeros(d)
    v[k % d] = 1.0
    return v


def valvec(v, d=VW):
    """the value as a readable one-hot, so 'absorbed' means the same thing to both stores"""
    out = torch.zeros(d)
    out[v % d] = 1.0
    return out


def make_expert(d_in=DS, d_out=VW, width=256):
    return nn.Sequential(nn.Linear(d_in, width), nn.Tanh(),
                         nn.Linear(width, width), nn.Tanh(),
                         nn.Linear(width, d_out))


def fit(net, X, y, steps=4000, lr=3e-3):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    for _ in range(steps):
        loss = ce(net(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return net


def absorb_run(n_items, seed_base):
    """train one expert on n_items distinct pairs; report exact absorption"""
    torch.manual_seed(seed_base)
    items = list(range(n_items))
    X = torch.stack([keyvec(k + seed_base * 1000) for k in items]).float()
    # values chosen so they are distinct but not trivially recoverable from the key
    vals = [(k * 37 + 11) % VW for k in items]
    y = torch.tensor(vals)

    net = make_expert()
    fit(net, X, y)
    with torch.no_grad():
        pred = net(X).argmax(-1)
    acc = float((pred == y).float().mean())
    n_par = sum(p.numel() for p in net.parameters())
    return acc, n_par


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    say("== n89: can an expert absorb a full state, and where does it saturate? ==")
    say("state capacity ds=%d; value space %d" % (DS, VW))

    # ---------------- GATE ----------------
    say("\n-- GATE: can it memorise 64 pairs exactly? --")
    acc, npar = absorb_run(64, seed_base=1)
    say("   absorbed 64/64: %.3f   params %d" % (acc, npar))
    if acc < 0.99:
        say("   GATE FAIL -- memorisation failed, so nothing below is meaningful.")
        json.dump({"gate": False, "acc_64": acc},
                  io.open(OUT, "w", encoding="utf-8"), indent=1)
        return
    say("   GATE PASS")

    # ---------------- sweep ----------------
    say("\n-- absorption vs number of items --")
    say("   %-8s %-12s %-12s %-14s" % ("items", "absorbed", "params", "bytes/item"))
    rows = []
    for n in (32, 64, 128, 256, 512, 1024):
        acc, npar = absorb_run(n, seed_base=n)
        rows.append({"items": n, "absorbed": round(acc, 4), "params": npar,
                     "bytes_per_item": round(npar * 4 / n, 2)})
        say("   %-8d %-12s %-12d %-14.1f"
            % (n, "%.3f" % acc, npar, npar * 4 / n))

    # ---------------- the reuse claim ----------------
    say("\n-- reuse: a second expert absorbing a further batch --")
    a1, p1 = absorb_run(DS, seed_base=11)
    a2, p2 = absorb_run(DS, seed_base=22)
    say("   expert 1 absorbed %d items: %.3f (%d params)" % (DS, a1, p1))
    say("   expert 2 absorbed %d items: %.3f (%d params)" % (DS, a2, p2))
    say("   total capacity after 2 experts: %d items" % (2 * DS))
    say("   total parameters              : %d (%.2f MB fp32)"
        % (p1 + p2, (p1 + p2) * 4 / 1e6))

    # ---------------- compare with the state itself ----------------
    say("\n-- the state for the same %d items --" % DS)
    state_mb = DS * DS * 4 / 1e6
    say("   one ds=%d block: %.2f MB, exact recall 100%% (n86)" % (DS, state_mb))
    say("   one expert absorbing %d items: %.2f MB, absorbed %.3f"
        % (DS, p1 * 4 / 1e6, a1))
    say("   -> the expert is %.1fx LARGER than the block it replaced"
        % ((p1 * 4 / 1e6) / state_mb))

    # ---------------- the limit ----------------
    say("\n== where is the training limit? ==")
    breaks = [r for r in rows if r["absorbed"] < 0.99]
    if breaks:
        first_bad = min(r["items"] for r in breaks)
        say("   first size that fails exact absorption: %d items" % first_bad)
    else:
        say("   exact absorption held up to %d items in this sweep" % max(r["items"] for r in rows))

    # the honest bound: capacity is not the only limit -- params grow with N
    say("\n   two limits, and they are different:")
    say("      STATE  limit = ds items per block, bytes = ds^2, exact")
    say("      EXPERT limit = %d items in this sweep, bytes = %d per expert, "
        "and it ENCODES rather than stores"
        % (max(r["items"] for r in rows if r["absorbed"] >= 0.99), p1 * 4))
    say("   so consolidation does NOT make storage cheaper -- it makes it")
    say("   GENERALISE-able, at %dx the bytes." % round((p1 * 4 / 1e6) / state_mb))

    out = {"gate": True, "rows": rows,
           "reuse": {"expert1": a1, "expert2": a2, "params_each": p1,
                     "capacity_after_2": 2 * DS},
           "expert_vs_block_MB": {"expert": round(p1 * 4 / 1e6, 3),
                                  "block": round(state_mb, 3),
                                  "ratio": round((p1 * 4 / 1e6) / state_mb, 2)}}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
