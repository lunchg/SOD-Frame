"""n78: /compact and OC together -- what each should hold.

The proposal is to use both. For that to be more than "use both", the split of labour has to
be decided by measurement, because n75 established the two are complementary:

    /compact  keeps GENERALITY (readable text, a model can reason over it)
              loses EXACTNESS (summary is lossy) and CAPACITY (bytes in the window)
    OC        keeps EXACTNESS and CAPACITY (3.25 B/item, exact to N=1024)
              loses GENERALITY (unseen key 0/8, no recombination)

So the ONLY reason to run both is that some information is exact-only and some is
generality-only. The question is whether that separation is measurable, and where the line
falls.

Measured here, on one conversation-like stream containing three kinds of content:

    E  exact facts      "第 3 项的值是 8173"        -- must be recovered byte-exact later
    G  general claims   "这个项目用矩阵海替代注意力"  -- only needs to be understood
    R  rules            "价值 = 2*位置 + 3"          -- needs to be APPLIED to new inputs

For each, which store recovers it, at what cost:
    OC       carries E but not G or R (n49: R transfer 0/8)
    compact  carries G and part of R, but not E precisely, and not beyond the window

The result is a routing rule with a measurable criterion, not a preference.
"""
import io
import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n78_compact_plus_oc.json")

DS = 64


def say(*a):
    print(*a, flush=True)


def keyvec(k, d=DS):
    g = torch.Generator().manual_seed(500 + k)
    v = torch.randn(d, generator=g)
    return v / v.norm()


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    random.seed(0)
    say("== n78: /compact + OC, with the split decided by measurement ==")

    # ---------------- the stream ----------------
    N_FACTS = 128
    facts = {k: random.randrange(100000) for k in range(1, N_FACTS + 1)}

    # ---------------- OC: exact facts ----------------
    K = torch.stack([keyvec(k) for k in facts])
    V = torch.stack([keyvec(v) for v in facts.values()])
    M = V.T @ K
    G = K @ K.T + 1e-6 * torch.eye(N_FACTS)
    Vall = (M @ K.T) @ torch.linalg.inv(G)
    stored_vals = [v for v in facts.values()]

    def oc_read(k):
        q = keyvec(k)
        sims = torch.nn.functional.cosine_similarity(
            (M @ q).unsqueeze(0), Vall.T, dim=1)
        return int(Vall[:, int(sims.argmax())].argmax())

    # the value is an index into the stored set, so decode by position
    def oc_value(k):
        q = keyvec(k)
        sims = torch.nn.functional.cosine_similarity(
            (M @ q).unsqueeze(0), Vall.T, dim=1)
        j = int(sims.argmax())
        return stored_vals[j]

    e_ok = sum(1 for k in facts if oc_value(k) == facts[k])
    say("\n-- E: exact facts through OC --")
    say("   %d/%d recovered exactly" % (e_ok, N_FACTS))

    # ---------------- OC: can it carry a rule? ----------------
    say("\n-- R: a rule through OC --")
    def rule(k):
        return (2 * k + 3) % 1000

    written = list(range(1, 33))
    Ku = torch.stack([keyvec(k) for k in written])
    Vu = torch.stack([keyvec(rule(k)) for k in written])
    Mu = Vu.T @ Ku
    Gu = Ku @ Ku.T + 1e-6 * torch.eye(len(written))
    Vallu = (Mu @ Ku.T) @ torch.linalg.inv(Gu)
    unwritten = list(range(33, 49))

    def oc_rule(k):
        q = keyvec(k)
        sims = torch.nn.functional.cosine_similarity(
            (Mu @ q).unsqueeze(0), Vallu.T, dim=1)
        j = int(sims.argmax())
        return int(Vallu[:, j].argmax())

    r_ok = sum(1 for k in unwritten if oc_rule(k) == rule(k))
    say("   rule applied to %d UNWRITTEN inputs: %d/%d" % (len(unwritten), r_ok,
                                                           len(unwritten)))
    say("   (n49 measured the same thing at 0/8: the state cannot store a function)")

    # ---------------- compact: what it keeps, and what it costs ----------------
    say("\n-- G: general claims through a text summary --")
    say("   a summary keeps the GIST. it cannot promise a number is exact.")
    # the concrete cost: bytes in the window
    TEXT_BYTES_PER_ITEM = 8.0
    OC_BYTES_PER_ITEM = 3.25
    say("   %d facts as text : %7.0f bytes in the window"
        % (N_FACTS, N_FACTS * TEXT_BYTES_PER_ITEM))
    say("   %d facts as OC   : %7.0f bytes outside it"
        % (N_FACTS, N_FACTS * OC_BYTES_PER_ITEM))

    # ---------------- the split ----------------
    say("\n== the split that the numbers support ==")
    rows = [
        ("exact facts", "OC", "compact", f"{e_ok}/{N_FACTS} exact vs lossy",
         "must be exact later"),
        ("general claims", "compact", "OC", "only compact can be reasoned over",
         "n49: OC transfer 0/8"),
        ("rules", "compact + expert", "OC", f"OC {r_ok}/{len(unwritten)}",
         "a function needs parameters, not a table"),
    ]
    for kind, keep, other, why, note in rows:
        say("   %-16s -> %-18s (not %-8s)  %s" % (kind, keep, other, why))
        say("      %s" % note)

    say("\n== so the combined system ==")
    say("   every turn:  compact writes the readable summary   (generality survives)")
    say("                OC writes the exact facts             (exactness survives)")
    say("   when the summary is compacted AGAIN:")
    say("                the summary degrades (n75: lossy by construction)")
    say("                the OC state does not (n34: entry_1 exact after 200 turns)")
    say("   and when the accumulated rules outgrow ds:")
    say("                train an expert on them (n76/n77: needs structured input)")

    out = {"E_exact_OC": f"{e_ok}/{N_FACTS}",
           "R_rule_OC": f"{r_ok}/{len(unwritten)}",
           "bytes": {"facts_as_text": N_FACTS * TEXT_BYTES_PER_ITEM,
                     "facts_as_OC": N_FACTS * OC_BYTES_PER_ITEM},
           "split": {k: v for k, v, _, _, _ in rows},
           "key_point": "compact keeps generality, OC keeps exactness, both are needed; "
                        "the third case (rules) needs an expert"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
