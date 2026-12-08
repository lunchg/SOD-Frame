"""n88: same VRAM, more smaller experts vs fewer large ones -- and compress them too.

The proposal: train experts internally on the model's own data, and make each expert small,
so the same VRAM budget buys many more experts than a conventional model. Whether that is
better depends on one measurable tradeoff:

    capacity per expert falls as the expert shrinks   (rank bound: min(d_in, d_out))
    number of experts rises                           (same VRAM / smaller each)
    specialisation rises                              (each covers a narrower slice)

So the question is whether MORE experts, each smaller, cover the same data better than FEWER
larger ones, at identical VRAM. Three configurations are compared under a fixed budget:

    S   many small    width 32   x N
    M   medium        width 128  x N/4
    L   few large     width 512  x N/16

Each group is trained on a partition of one dataset, and scored on held-out items from each
partition. The budget is held constant by construction: params per expert x count = const.

Also measured, because the proposal mentions it: int8 quantisation of each expert, which
cuts VRAM by ~4x with a measured accuracy cost. If the cost is small, the effective expert
count multiplies again.
"""
import io
import json
import os
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n88_many_small_experts.json")

D_IN = 64
N_CLASSES = 32
BUDGET = 1_000_000          # total parameters, constant across configurations


def say(*a):
    print(*a, flush=True)


def make_data(n_groups, per_group, seed=0):
    """n_groups tasks, each a different rule over the same input space"""
    g = torch.Generator().manual_seed(seed)
    X, Y, G = [], [], []
    for gi in range(n_groups):
        base = torch.randn(D_IN, generator=g)
        for _ in range(per_group):
            x = base * 0.8 + 0.35 * torch.randn(D_IN, generator=g)
            X.append(x)
            # each group has its own mapping
            Y.append((gi * 7 + int(x.abs().sum().item() * 3)) % N_CLASSES)
            G.append(gi)
    return torch.stack(X), torch.tensor(Y), torch.tensor(G)


def expert_params(width, d_in=D_IN, d_out=N_CLASSES):
    return d_in * width + width * width + width * d_out + 2 * width


def count_for(width, budget=BUDGET):
    return max(1, budget // expert_params(width))


def make_expert(width):
    return nn.Sequential(nn.Linear(D_IN, width), nn.Tanh(),
                         nn.Linear(width, width), nn.Tanh(),
                         nn.Linear(width, N_CLASSES))


def train_one(net, X, y, steps=600):
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    ce = nn.CrossEntropyLoss()
    for _ in range(steps):
        loss = ce(net(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return net


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n88: same VRAM budget, more small experts vs fewer large ==")
    say("budget: %d parameters total per configuration" % BUDGET)

    N_GROUPS = 16
    Xtr, ytr, gtr = make_data(N_GROUPS, 120)
    Xte, yte, gte = make_data(N_GROUPS, 40, seed=99)

    say("data: %d tasks, %d train / %d test items" % (N_GROUPS, len(Xte), len(Xtr)))

    rows = {}
    for label, width in (("S (width 32)", 32), ("M (width 128)", 128), ("L (width 512)", 512)):
        n_exp = count_for(width)
        per = expert_params(width)
        total = n_exp * per
        say("\n-- %s: %d experts x %d params = %d total" % (label, n_exp, per, total))

        # assign tasks to experts round-robin, train each on its own tasks
        experts = []
        for _ in range(n_exp):
            experts.append(make_expert(width))
        for ei in range(n_exp):
            idx = [i for i in range(len(Xtr)) if gtr[i] % n_exp == ei]
            if not idx:
                continue
            train_one(experts[ei], Xtr[idx], ytr[idx])

        # score: route each test item to the expert that owns its task
        correct = 0
        for i in range(len(Xte)):
            ei = int(gte[i]) % n_exp
            with torch.no_grad():
                pred = int(experts[ei](Xte[i:i + 1]).argmax())
            correct += (pred == int(yte[i]))
        acc = correct / len(Xte)
        rows[label] = {"width": width, "experts": n_exp, "params_each": per,
                       "total_params": total, "acc": round(acc, 4)}
        say("   held-out accuracy %.3f" % acc)

    # ---- quantisation cost ----
    say("\n== int8 quantisation of each expert ==")
    for label, width in (("S", 32), ("M", 128), ("L", 512)):
        net = make_expert(width)
        idx = [i for i in range(len(Xtr)) if gtr[i] % 2 == 0]
        train_one(net, Xtr[idx], ytr[idx])
        with torch.no_grad():
            full = net(Xte).argmax(-1)
        # quantise weights to int8 and dequantise
        q = {}
        for name, p in net.named_parameters():
            s = p.abs().max().clamp_min(1e-9) / 127
            q[name] = (p / s).round().clamp(-127, 127) * s
        orig = {n: p.detach().clone() for n, p in net.named_parameters()}
        with torch.no_grad():
            for n, p in net.named_parameters():
                p.copy_(q[n])
            quant = net(Xte).argmax(-1)
        agree = float((full == quant).float().mean())
        say("   %s: agreement before/after int8 %.3f  (VRAM /4)" % (label, agree))

    # ---- the comparison ----
    say("\n== the comparison ==")
    say("   %-14s %-8s %-10s %-12s %-8s"
        % ("config", "experts", "params/exp", "total params", "accuracy"))
    for label, r in rows.items():
        say("   %-14s %-8d %-10d %-12d %.3f"
            % (label, r["experts"], r["params_each"], r["total_params"], r["acc"]))

    best = max(rows.items(), key=lambda kv: kv[1]["acc"])
    say("\n   best at this budget: %s (%.3f)" % (best[0], best[1]["acc"]))

    out = {"budget": BUDGET, "n_groups": N_GROUPS, "rows": rows,
           "best": best[0]}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
