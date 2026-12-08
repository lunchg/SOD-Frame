"""n19: does the two-layer mix survive a NATURAL-LANGUAGE key?

n18 got 1.000 with integer keys, but only because the cold layer could look the key up
directly (ptr[k]). A real query is "第 3 个的价格" or "第三个多少钱" -- there is no integer
to look up. So the hot layer's content match is the ONLY way in, and its capacity C is
8..32. That makes C the real limit, and it was never measured.

What is measured here, with no training anywhere:

  T1  can a query phrasing be matched to its stored item by TEXT similarity alone?
      Each stored item gets a canonical description; queries are paraphrases built from
      the vocabulary (word order changes, synonyms, filler). The match is cosine over
      the token-embedding projection of the whole string, which is what a
      no-training content address can do.

  T2  how does that degrade as the hot layer fills up?  C = 8, 16, 32, 64 items.
      If accuracy falls as C grows, the hot layer has a capacity problem, not a
      phrasing problem.

  T3  paraphrase count: for each item, how many DIFFERENT phrasings resolve correctly.
      A mix that only handles the canonical string is useless in practice.

  T4  the one thing that MUST fail for the mix to be honest: a query about an item that
      was never stored must be refused, not silently routed to the nearest stored item.
      Reported as a refusal rate with the threshold calibrated from within-item spread.

No training: the address is a sum of token vectors. If this cannot work, then the
natural-language key needs the router (which is trained), and that is a different
architecture question.
"""
import io
import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n19_nl_key.json")

DS = 64
CS = [8, 16, 32, 64]


def say(*a):
    print(*a, flush=True)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    V = len(enc)
    cfg = SODConfig(vocab_size=V, d_model=384, n_layers=6, n_heads=6,
                    d_state=DS, slots=4, K=4, sea_every_n=3)
    torch.manual_seed(0)
    m = SL.SODModel(cfg).cuda()
    E = m.emb.weight.detach().clone()
    torch.manual_seed(1)
    P = torch.randn(384, DS, device=dev) / (384 ** 0.5)
    Ed = E @ P
    Ed = Ed / Ed.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    def text_vec(s):
        """A string -> one ds vector: mean of its token directions. No training."""
        ids = enc.encode(s)
        if not ids:
            return torch.zeros(DS, device=dev)
        v = Ed[ids].sum(0) / len(ids)
        return v / v.norm().clamp_min(1e-9)

    say("== n19: natural-language key, zero training ==")
    say("address = mean of token directions; no router, no gradients")

    # ---- items and their phrasings, built from the connected vocabulary ----
    # three templated descriptions per slot, so paraphrases are real word-order and
    # synonym changes rather than random noise
    def phrasings(k):
        return [
            "第 %d 个的值是什么" % k,
            "%d 号是多少" % k,
            "查询编号 %d" % k,
            "%d 对应的值" % k,
            "给我第 %d 项" % k,
        ]

    # check every phrasing encodes with no UNK, otherwise the test is unfair
    bad = 0
    for k in range(1, CS[-1] + 1):
        for p in phrasings(k):
            bad += enc.unk_count(p)
    say("UNK across all phrasings: %d (must be 0 for the test to mean anything)" % bad)

    rows = []
    for C in CS:
        canon = [text_vec("第 %d 个的值是什么" % k) for k in range(1, C + 1)]
        Ke = torch.stack(canon)
        Ke = Ke / Ke.norm(dim=-1, keepdim=True).clamp_min(1e-9)

        # threshold: within-item spread of the paraphrases vs between-item
        within, between = [], []
        for i, k in enumerate(range(1, C + 1)):
            for p in phrasings(k):
                q = text_vec(p)
                sims = Ke @ q
                within.append(float(sims[i]))
                for j in range(C):
                    if j != i:
                        between.append(float(sims[j]))
        thr = (min(within) + max(between)) / 2

        # T1/T3: how often does each phrasing resolve to its own item
        ok_total = n_total = 0
        per_item = []
        for i, k in enumerate(range(1, C + 1)):
            hit_i = 0
            for p in phrasings(k):
                q = text_vec(p)
                sims = Ke @ q
                j = int(sims.argmax())
                hit_i += (j == i)
                n_total += 1
            ok_total += hit_i
            per_item.append(hit_i / len(phrasings(k)))

        # T4: refusal on a never-stored item
        unseen = list(range(C + 1, C + 33))
        refused = 0
        for k in unseen:
            q = text_vec("第 %d 个的值是什么" % k)
            sims = Ke @ q
            if float(sims.max()) < thr:
                refused += 1

        row = {"C": C, "exact": round(ok_total / n_total, 3),
               "phrasings_per_item": len(phrasings(1)),
               "min_within_sim": round(min(within), 4),
               "max_between_sim": round(max(between), 4),
               "threshold": round(thr, 4),
               "refuse_unseen": round(refused / len(unseen), 3),
               "items_fully_correct": sum(1 for x in per_item if x == 1.0)}
        rows.append(row)
        say("   C=%-3d exact %.3f (%d/%d phrasings)  within_min %.3f between_max %.3f  "
            "refuse %.3f"
            % (C, row["exact"], ok_total, n_total, row["min_within_sim"],
               row["max_between_sim"], row["refuse_unseen"]))

    json.dump({"rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    for r in rows:
        say("   C=%-3d %5.1f%% of paraphrases resolve; %d/%d items perfect; refusal %.3f"
            % (r["C"], 100 * r["exact"], r["items_fully_correct"], r["C"],
               r["refuse_unseen"]))
    best = max(rows, key=lambda r: r["exact"])
    say("\n   best: C=%d exact %.3f" % (best["C"], best["exact"]))
    if best["exact"] < 0.9:
        say("   -> zero-training NL addressing is NOT enough; the router is required")
    else:
        say("   -> zero-training NL addressing is enough at this C")
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
