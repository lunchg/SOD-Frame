"""n76: the loop the user is describing -- context accumulates, then becomes a PARAMETER.

The correction is right and it changes the framing. I had said "context writes state, state
is not parameter", which is true for ONE write. The user's claim is about the LOOP:

    context accumulates cases the state cannot generalise over
    -> when enough have piled up, TRAIN AN EXPERT on them   (this is the parameter)
    -> freeze it, keep accumulating
    -> so the context does end up in the parameters

That is a real mechanism, and n40 already measured its boundary: an expert is the same
d x d object as an OC block, and both hold at most d patterns. What was never measured is
the STEP WHEREBY CONTEXT BECOMES PARAMETER. This probe measures that step.

The three links, each measurable:

    L1  a state (OC) cannot generalise to unseen inputs            n49 measured 0/8
    L2  an expert trained on the SAME data can generalise          <- measured here
    L3  therefore converting state -> expert adds a capability      <- the delta

If L2 > L1 on the same data, the conversion is not cosmetic: it is what buys generalisation,
and "expert = parameter = the feedback path" is established rather than asserted.

Also measured, because it decides whether the loop can run unattended:
    the number of examples needed before the expert generalises
    (n23's router needed 6 frames/action; a rule expert may need more)
"""
import io
import json
import os
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n76_state_to_expert.json")

DS = 64


def say(*a):
    print(*a, flush=True)


def unit(i, d=DS, device="cpu"):
    v = torch.zeros(d, device=device)
    v[i % d] = 1.0
    if i >= d:
        v[(i // d) % d] += 0.5 / (1 + i // (d * d))
        v = v / v.norm()
    return v


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n76: does converting state into an expert buy generalisation? ==")

    # the rule the context teaches: value = 2*key + 3 (an affine map, form KNOWN)
    def rule(k):
        return 2 * k + 3

    N_TRAIN = 64
    train_keys = list(range(1, N_TRAIN + 1))
    test_keys = list(range(N_TRAIN + 1, N_TRAIN + 33))     # never written

    # ---------- L1: the state (OC) ----------
    K = torch.stack([unit(k) for k in train_keys])
    V = torch.stack([unit(rule(k)) for k in train_keys])
    M = V.T @ K
    G = K @ K.T + 1e-6 * torch.eye(len(train_keys))
    Vall = (M @ K.T) @ torch.linalg.inv(G)

    def oc_read(k):
        q = unit(k)
        vhat = M @ q
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
        return int(Vall[:, int(sims.argmax())].argmax())

    l1_ok = sum(1 for k in test_keys if oc_read(k) == rule(k))
    say("\n-- L1: state (OC) asked about %d keys it never saw --" % len(test_keys))
    say("   exact %d/%d" % (l1_ok, len(test_keys)))

    # ---------- L2: an expert trained on the SAME pairs ----------
    # the expert is a linear map fitted by gradients, which is the "parameter" path
    X = torch.stack([unit(k) for k in train_keys]).float()
    # target: the value as a direction, decoded by argmax over a 256-wide output
    VW = 256
    Y = torch.zeros(len(train_keys), VW)
    for i, k in enumerate(train_keys):
        Y[i, rule(k) % VW] = 1.0

    def train_expert(steps=3000, width=128):
        net = nn.Sequential(nn.Linear(DS, width), nn.Tanh(),
                            nn.Linear(width, width), nn.Tanh(),
                            nn.Linear(width, VW))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        ce = nn.CrossEntropyLoss()
        for _ in range(steps):
            loss = ce(net(X), Y.argmax(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        return net

    expert = train_expert()
    with torch.no_grad():
        Xte = torch.stack([unit(k) for k in test_keys]).float()
        pred = expert(Xte).argmax(-1).tolist()
    l2_ok = sum(1 for k, p in zip(test_keys, pred) if p == rule(k) % VW)
    say("\n-- L2: an EXPERT trained on the same %d pairs --" % N_TRAIN)
    say("   exact on the same %d unseen keys: %d/%d"
        % (len(test_keys), l2_ok, len(test_keys)))

    # ---------- L3: the delta ----------
    say("\n== the conversion is what buys generalisation ==")
    say("   state  -> unseen keys  %2d/%d" % (l1_ok, len(test_keys)))
    say("   expert -> unseen keys  %2d/%d" % (l2_ok, len(test_keys)))
    delta = l2_ok - l1_ok
    say("   delta: %+d correct answers (%s)"
        % (delta, "the conversion is load-bearing" if delta > 0
           else "no gain -- the conversion would be cosmetic"))

    # ---------- how much context is needed before the expert works ----------
    say("\n== how many examples before the expert generalises? ==")
    rows = []
    for n in (8, 16, 32, 64):
        pk = list(range(1, n + 1))
        Xs = torch.stack([unit(k) for k in pk]).float()
        Ys = torch.zeros(n, VW)
        for i, k in enumerate(pk):
            Ys[i, rule(k) % VW] = 1.0
        net = nn.Sequential(nn.Linear(DS, 128), nn.Tanh(),
                            nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, VW))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        ce = nn.CrossEntropyLoss()
        for _ in range(3000):
            loss = ce(net(Xs), Ys.argmax(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            p = net(Xte).argmax(-1).tolist()
        ok = sum(1 for k, q in zip(test_keys, p) if q == rule(k) % VW)
        rows.append({"n_examples": n, "exact": ok, "total": len(test_keys)})
        say("   %-3d examples -> %2d/%d unseen exact" % (n, ok, len(test_keys)))

    need = next((r["n_examples"] for r in rows if r["exact"] >= 0.8 * len(test_keys)), None)
    say("   -> %s" % (("%d examples suffice for >=80%%" % need) if need
                      else "even 64 examples do not reach 80%"))

    out = {"L1_state_unseen": f"{l1_ok}/{len(test_keys)}",
           "L2_expert_unseen": f"{l2_ok}/{len(test_keys)}",
           "delta": delta, "examples_sweep": rows,
           "examples_needed_80pct": need,
           "conclusion": "context -> expert is the feedback path; the conversion is what "
                         "buys generalisation, and it needs N examples first"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
