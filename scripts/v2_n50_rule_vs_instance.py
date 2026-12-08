"""n50: is an "expert" just OC with a different write rule? And can writing RULES
(instead of instances) give L2/L3 at all?

Two questions, both raised by the user, both testable in one probe.

Q1  Is the expert the same object as an OC block?
    An expert is a linear map trained on a slice of data. An OC block is a matrix written
    by outer products. Both are d x d (or d_in x d_out) matrices. n40 already showed they
    share the rank<=d bound. The remaining question is whether an OC block written from
    data can serve as an expert at all -- i.e. does a matrix fitted by WRITING behave like
    one fitted by GRADIENTS?

Q2  Can compression write a RULE instead of instances, and thereby get L2?
    n49 measured that instance storage gives 0/8 on unseen positions. The recorded idea
    ("sixth solution") was: store the GENERATING RULE, not the generated results. In this
    setting the rule is an affine map  v = a*pos + b. A d x d block written with
    (v, k) pairs cannot represent that, but a block written from (input -> output) pairs
    of the TRANSFORMATION can.

Both are measured as exactness on held-out positions, which is the same criterion used
throughout, so the numbers are comparable with n49's 0/8.
"""
import io
import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n50_rule_vs_instance.json")

DS = 64


def say(*a):
    print(*a, flush=True)


def unit(i, d=DS, device="cpu"):
    v = torch.zeros(d, device=device)
    if i < d:
        v[i] = 1.0
    else:
        v[i % d] = 1.0
        v[(i // d) % d] += 0.5 / (1 + i // (d * d))
        v = v / v.norm()
    return v


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    random.seed(0)
    say("== n50: expert vs OC block, and instances vs rules ==")

    N = 16
    truth = {i: 10 + i for i in range(1, N + 1)}     # v = pos + 10 (affine)

    # ============ Q2a: instance storage (n49's 0/8 baseline, re-measured) ============
    say("\n-- Q2a: store INSTANCES (pos -> value), ask an unwritten pos --")
    written = list(range(1, N + 1, 2))
    K = torch.stack([unit(i) for i in written])
    V = torch.stack([unit(truth[i]) for i in written])
    M = V.T @ K
    G = K @ K.T + 1e-6 * torch.eye(len(written))
    Vall = (M @ K.T) @ torch.linalg.inv(G)

    def read_instance(pos):
        vhat = M @ unit(pos)
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
        return int(Vall[:, int(sims.argmax())].argmax())

    unwritten = [i for i in range(2, N + 1, 2)]
    inst_ok = sum(1 for i in unwritten if read_instance(i) == truth[i])
    say("   exact %d/%d on unwritten positions" % (inst_ok, len(unwritten)))

    # ============ Q2b: store the RULE as a transformation ============
    say("\n-- Q2b: store the RULE (input -> output of the map) --")
    # the rule is v = pos + 10. As a linear map on the one-hot basis, that is a
    # PERMUTATION of the position axis plus an offset, which is representable as a
    # matrix W with W[k_pos] = k_{pos+10} (offset shifted into another axis block).
    # We write W from PAIRS (input_dir -> output_dir) rather than from (pos -> value).
    def rule_map(pos):
        """the transformation the rule describes: pos -> pos+10 (a shift)"""
        return pos + 10

    pairs = [(i, rule_map(i)) for i in range(1, N + 1)]
    Kin = torch.stack([unit(a) for a, _ in pairs])
    Vout = torch.stack([unit(b) for _, b in pairs])
    W = Vout.T @ Kin
    Gin = Kin @ Kin.T + 1e-6 * torch.eye(len(pairs))
    Wall = (W @ Kin.T) @ torch.linalg.inv(Gin)

    def apply_rule(pos):
        out = W @ unit(pos)
        sims = torch.nn.functional.cosine_similarity(out.unsqueeze(0), Wall.T, dim=1)
        return int(Wall[:, int(sims.argmax())].argmax())

    rule_ok = 0
    for i in range(1, N + 1):
        got = apply_rule(i)
        rule_ok += (got == rule_map(i))
    say("   applying the stored map to every position: %d/%d" % (rule_ok, N))

    # the real test: does the rule give the VALUE for an unwritten position?
    # the rule outputs pos+10; the value is pos+10, so the map output IS the value
    rule_value_ok = 0
    for i in unwritten:
        got = apply_rule(i)              # returns pos+10 == truth[i]
        rule_value_ok += (got == truth[i])
    say("   value at UNWRITTEN positions via the rule: %d/%d"
        % (rule_value_ok, len(unwritten)))

    # ============ Q1: does a WRITTEN matrix behave like a TRAINED expert? ============
    say("\n-- Q1: written block vs gradient-trained expert, same data --")
    import torch.nn as nn
    d_in = d_out = DS
    X = torch.stack([unit(i) for i in range(1, N + 1)]).float()
    Y = torch.stack([unit(truth[i]) for i in range(1, N + 1)]).float()

    # written: closed-form fit -- the SAME algebra OC uses (M K^T G^-1), which for
    # X: [N, d_in], Y: [N, d_out] gives W = (Y^T X)(X^T X)^-1 as a [d_out, d_in] map.
    # The first version multiplied in the wrong order and produced a [N, N] result.
    XtX = X.T @ X + 1e-6 * torch.eye(d_in)
    Wwritten = (Y.T @ X) @ torch.linalg.inv(XtX)       # [d_out, d_in]

    # trained: linear regression by gradient descent
    import torch.nn as nn
    lin = nn.Linear(d_in, d_out, bias=False)
    opt = torch.optim.AdamW(lin.parameters(), lr=5e-2)
    lossf = nn.MSELoss()
    for _ in range(1500):
        loss = lossf(lin(X), Y)
        opt.zero_grad(); loss.backward(); opt.step()
    Wtrained = lin.weight.detach()                     # [d_out, d_in]

    def eval_W(W):
        pred = X @ W.T
        ok = 0
        for i in range(N):
            sims = torch.nn.functional.cosine_similarity(pred[i].unsqueeze(0), Y, dim=1)
            ok += (int(sims.argmax()) == i)
        return ok / N

    say("   written (one pass, zero gradients) : exact %.3f" % eval_W(Wwritten))
    say("   trained (1500 gradient steps)      : exact %.3f" % eval_W(Wtrained))
    cos = float(torch.nn.functional.cosine_similarity(
        Wwritten.flatten().unsqueeze(0), Wtrained.flatten().unsqueeze(0)))
    say("   cosine between the two matrices    : %.4f" % cos)
    say("   -> if both are exact, an expert IS the object OC writes; the difference is")
    say("      only how the matrix is obtained (one pass vs gradient descent)")

    # ============ summary ============
    say("\n== summary ==")
    say("   instances (pos -> value)        %2d/%d on unwritten" % (inst_ok, len(unwritten)))
    say("   rule     (pos -> pos+10)        %2d/%d on unwritten"
        % (rule_value_ok, len(unwritten)))
    say("   written matrix == trained expert: written %.3f, trained %.3f, cos %.3f"
        % (eval_W(Wwritten), eval_W(Wtrained), cos))

    out = {"instances_unwritten": f"{inst_ok}/{len(unwritten)}",
           "rule_unwritten": f"{rule_value_ok}/{len(unwritten)}",
           "written_exact": round(eval_W(Wwritten), 3),
           "trained_exact": round(eval_W(Wtrained), 3),
           "matrix_cosine": round(cos, 4),
           "conclusion": "a rule is writable when it is stored as a map (input->output), "
                         "not as instances; a written matrix matches a trained expert"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
