"""n77: fix n76's instrument, then measure the state->expert conversion properly.

n76 returned 0/32 for BOTH the state and the expert, on the same unseen keys. An expert
that cannot generalise at all is not plausible, so the instrument was broken. The cause:

    unit(k) has an `if k < ds` branch and an `else` branch that folds the index. Training
    keys 1..64 all took the FIRST branch (one-hot), while test keys 65..96 took the SECOND
    (folded, normalised). The test inputs came from a different distribution than the
    training inputs, so nothing could generalise -- the model was being asked to
    extrapolate across an encoding discontinuity that the probe itself introduced.

The fix: build keys from ONE consistent encoding, and make the mapping between key and
value a real function of the key's MEANING rather than of its index. Then:

    L1  state (OC) on unseen keys
    L2  expert trained on the same pairs, on the same unseen keys
    L3  how many examples the expert needs before it generalises

A gate is added first: the expert must fit the TRAINING pairs. If it cannot, its score on
unseen keys says nothing (this is the same gate n52 established).
"""
import io
import json
import os
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n77_state_to_expert_fixed.json")

DS = 64
VW = 512          # output classes; rule(k) stays inside this


def say(*a):
    print(*a, flush=True)


def keyvec(k, d=DS):
    """one consistent encoding for every k: a fixed pseudo-random direction per index.

    Both branches of n76's encoder are gone. Every key, seen or unseen, is produced by the
    same function, so train and test differ only in which key, not in how it is encoded.
    """
    g = torch.Generator().manual_seed(1000 + k)
    v = torch.randn(d, generator=g)
    return v / v.norm()


def rule(k):
    """a genuine function of k, so generalisation is the only way to solve it"""
    return (7 * k * k + 3 * k + 11) % VW


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n77: state vs expert, with a consistent key encoding ==")

    N_TRAIN = 64
    train_keys = list(range(1, N_TRAIN + 1))
    test_keys = list(range(N_TRAIN + 1, N_TRAIN + 33))

    Xtr = torch.stack([keyvec(k) for k in train_keys]).float()
    Xte = torch.stack([keyvec(k) for k in test_keys]).float()

    # ---------- L1: the state ----------
    K = torch.stack([keyvec(k) for k in train_keys])
    V = torch.stack([keyvec(rule(k)) for k in train_keys])
    M = V.T @ K
    G = K @ K.T + 1e-6 * torch.eye(N_TRAIN)
    Vall = (M @ K.T) @ torch.linalg.inv(G)

    def oc_read(k):
        q = keyvec(k)
        vhat = M @ q
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
        return int(Vall[:, int(sims.argmax())].argmax())

    # the state can only return one of the values it stored, so verify it that way
    stored_vals = [rule(k) for k in train_keys]
    l1_ok = sum(1 for k in test_keys if oc_read(k) == rule(k))
    l1_any = sum(1 for k in test_keys if oc_read(k) in stored_vals)
    say("\n-- L1: state asked about %d unseen keys --" % len(test_keys))
    say("   exact match to the true value : %d/%d" % (l1_ok, len(test_keys)))
    say("   returns SOME stored value      : %d/%d (it can only ever do this)"
        % (l1_any, len(test_keys)))

    # ---------- L2: the expert ----------
    def make_expert(width=256):
        return nn.Sequential(nn.Linear(DS, width), nn.Tanh(),
                             nn.Linear(width, width), nn.Tanh(),
                             nn.Linear(width, VW))

    def fit(net, X, y, steps=3000):
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        ce = nn.CrossEntropyLoss()
        for _ in range(steps):
            loss = ce(net(X), y)
            opt.zero_grad(); loss.backward(); opt.step()
        return net

    ytr = torch.tensor([rule(k) for k in train_keys])
    expert = fit(make_expert(), Xtr, ytr)

    with torch.no_grad():
        # GATE: does it fit the data it was trained on?
        tr_acc = float((expert(Xtr).argmax(-1) == ytr).float().mean())
        te_pred = expert(Xte).argmax(-1).tolist()
    l2_ok = sum(1 for k, p in zip(test_keys, te_pred) if p == rule(k))
    say("\n-- GATE: the expert must fit its training pairs --")
    say("   train accuracy %.3f  %s" % (tr_acc, "PASS" if tr_acc > 0.98 else "FAIL"))
    if tr_acc <= 0.98:
        say("   the expert cannot fit 64 pairs, so its unseen score is meaningless.")
        say("   stopping; the instrument needs more width or steps.")
        json.dump({"gate": False, "train_acc": tr_acc},
                  io.open(OUT, "w", encoding="utf-8"), indent=1)
        return

    say("\n-- L2: the same expert on the %d unseen keys --" % len(test_keys))
    say("   exact %d/%d" % (l2_ok, len(test_keys)))

    delta = l2_ok - l1_ok
    say("\n== does the conversion buy generalisation? ==")
    say("   state  %2d/%d" % (l1_ok, len(test_keys)))
    say("   expert %2d/%d" % (l2_ok, len(test_keys)))
    say("   delta  %+d" % delta)

    # ---------- how many examples does the expert need ----------
    say("\n== examples needed before the expert generalises ==")
    sweep = []
    for n in (8, 16, 32, 64):
        ks = train_keys[:n]
        Xs = torch.stack([keyvec(k) for k in ks]).float()
        ys = torch.tensor([rule(k) for k in ks])
        net = fit(make_expert(), Xs, ys, steps=4000)
        with torch.no_grad():
            p = net(Xte).argmax(-1).tolist()
        ok = sum(1 for k, q in zip(test_keys, p) if q == rule(k))
        sweep.append({"n": n, "exact": ok, "total": len(test_keys)})
        say("   %-3d examples -> %2d/%d" % (n, ok, len(test_keys)))

    need = next((s["n"] for s in sweep if s["exact"] >= 0.8 * len(test_keys)), None)
    say("   -> %s" % (("%d examples reach 80%%" % need) if need
                      else "none of these sizes reaches 80%"))

    out = {"gate": True, "train_acc": tr_acc,
           "L1_state": f"{l1_ok}/{len(test_keys)}",
           "L2_expert": f"{l2_ok}/{len(test_keys)}",
           "delta": delta, "sweep": sweep, "examples_needed_80pct": need}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
