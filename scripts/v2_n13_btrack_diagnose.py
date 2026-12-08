"""n13: locate the cross-talk in route B before changing anything.

n12 measured B (per-position matrices) at exact 0.531 while the task looks trivial:
32 stored pairs, 3 digit positions, only 10 possible tokens per position. If each
position had its own independent state, each position would need to distinguish 10
symbols among 32 stored items -- well inside ds=64. So 0.531 means interference, and
this probe finds which of four places it comes from instead of guessing:

    L1  KEY  the three per-position matrices are queried with the SAME key code, so
             the three coefficient vectors are identical by construction. If position
             identity is not encoded anywhere, position 2 cannot know it is position 2.
             Test: how often do two positions return the same coefficient index?
    L2  STATE  each per-position matrix is rank <= min(K, ds); check its rank and
             whether the three matrices are (nearly) the same matrix.
             Test: pairwise cosine between the three M matrices, and their ranks.
    L3  READ   the Gram solve is exact when G is invertible (K=32 < ds=64). Check the
             read-out against the ORACLE (write the answer's position vector directly
             and read it back) to separate "the math is wrong" from "the encoding is".
    L4  EMIT   the final map vector -> digit token is a nearest neighbour in Ed; check
             how often the top-1 token is among the top-3 to see if the failure is a
             close call or a wrong direction.
             Test: rank of the true digit in the similarity list.

Each level reports a number. The level whose number is catastrophic is the answer.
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
OUT = os.path.join(RUNS, "v2_n13_btrack_diagnose.json")

DS = 64
K_STORE = 32
NDIG = 3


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
    digit_ids = [enc.stoi[d] for d in "0123456789"]

    keys = random.sample(range(1, 400), K_STORE)
    vals = ["".join(random.choice("0123456789") for _ in range(NDIG)) for _ in range(K_STORE)]
    say("== n13: where is route B's cross-talk? ==")
    say("K=%d stored, %d digits, ds=%d" % (K_STORE, NDIG, DS))

    cfg = SODConfig(vocab_size=len(enc), d_model=384, n_layers=6, n_heads=6,
                    d_state=DS, slots=4, K=4, sea_every_n=3)
    torch.manual_seed(0)
    m = SL.SODModel(cfg).cuda()
    E = m.emb.weight.detach().clone()
    torch.manual_seed(1)
    P = torch.randn(384, DS, device=dev) / (384 ** 0.5)
    Ed = E @ P
    Ed = Ed / Ed.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    def key_code(i):
        v = torch.zeros(DS, device=dev)
        v[i % DS] = 1.0
        if i >= DS:
            v[(i // DS) % DS] += 0.5 / (1 + i // (DS * DS))
            v = v / v.norm()
        return v

    Kt = torch.stack([key_code(k) for k in keys])
    G = Kt @ Kt.T + 1e-6 * torch.eye(K_STORE, device=dev)
    out = {}

    # ---- L1: do positions return the same coefficient index? ----
    say("\n-- L1: do the three positions pick the same stored item? --")
    Ms, Valls = [], []
    for pos in range(NDIG):
        Vpos = torch.stack([Ed[enc.stoi[s[pos]]] for s in vals])
        Mp = Vpos.T @ Kt
        Vp = (Mp @ Kt.T) @ torch.linalg.inv(G)
        Ms.append(Mp); Valls.append(Vp)

    same_count = 0
    picks = []
    for i, k in enumerate(keys):
        q = key_code(k)
        idxs = []
        for pos in range(NDIG):
            vhat = Ms[pos] @ q
            sims = torch.nn.functional.cosine_similarity(
                vhat.unsqueeze(0), Valls[pos].T, dim=1)
            idxs.append(int(sims.argmax()))
        picks.append(idxs)
        same_count += (len(set(idxs)) == 1)
    say("   positions agree on the SAME item: %d/%d = %.3f"
        % (same_count, len(keys), same_count / len(keys)))
    say("   sample picks (should all equal the query index): %s" % picks[:6])
    correct_pick = sum(1 for i, p in enumerate(picks) if p[0] == i)
    say("   position0 picks the right item: %d/%d = %.3f"
        % (correct_pick, len(keys), correct_pick / len(keys)))
    out["L1"] = {"positions_agree": round(same_count / len(keys), 3),
                 "pos0_correct": round(correct_pick / len(keys), 3)}

    # ---- L2: are the three matrices different at all? ----
    say("\n-- L2: are the per-position matrices actually different? --")
    for a in range(NDIG):
        for b in range(a + 1, NDIG):
            ca = torch.nn.functional.cosine_similarity(
                Ms[a].flatten().unsqueeze(0), Ms[b].flatten().unsqueeze(0))
            say("   cos(M%d, M%d) = %.4f" % (a, b, float(ca)))
    ranks = []
    for pos in range(NDIG):
        S = torch.linalg.svdvals(Ms[pos])
        ranks.append(int((S / (S[0] + 1e-12) > 1e-6).sum()))
    say("   ranks of M0/M1/M2: %s (cap is %d)" % (ranks, min(K_STORE, DS)))
    out["L2"] = {"ranks": ranks,
                 "cos_M0_M1": round(float(torch.nn.functional.cosine_similarity(
                     Ms[0].flatten().unsqueeze(0), Ms[1].flatten().unsqueeze(0))), 4)}

    # ---- L3: oracle -- give the read-out the exact coefficients ----
    say("\n-- L3: oracle read-out (does the algebra recover the right item?) --")
    ok_oracle = 0
    for i, k in enumerate(keys):
        for pos in range(NDIG):
            target = Valls[pos][:, i]         # what the read-out SHOULD produce
            ts = torch.nn.functional.cosine_similarity(target.unsqueeze(0), Ed, dim=1)
            dsims = ts[digit_ids]
            pred = "".join([enc.tokens[digit_ids[int(dsims.argmax())]]])
            ok_oracle += (pred == vals[i][pos])
    say("   per-digit accuracy using the TRUE coefficient: %d/%d = %.3f"
        % (ok_oracle, len(keys) * NDIG, ok_oracle / (len(keys) * NDIG)))
    out["L3_oracle_per_digit"] = round(ok_oracle / (len(keys) * NDIG), 3)

    # ---- L4: how close is the wrong digit? ----
    say("\n-- L4: is the emitted digit a close call or a wrong direction? --")
    ranks_true = []
    for i, k in enumerate(keys):
        q = key_code(k)
        for pos in range(NDIG):
            vhat = Ms[pos] @ q
            sims = torch.nn.functional.cosine_similarity(
                vhat.unsqueeze(0), Valls[pos].T, dim=1)
            j = int(sims.argmax())
            tv = Valls[pos][:, j]
            ts = torch.nn.functional.cosine_similarity(tv.unsqueeze(0), Ed, dim=1)
            true_tok = enc.stoi[vals[i][pos]]
            dsims = ts[digit_ids]
            order = torch.argsort(dsims, descending=True).tolist()
            true_pos_in_digits = digit_ids.index(true_tok)
            ranks_true.append(order.index(true_pos_in_digits) + 1)
    top1 = sum(1 for r in ranks_true if r == 1) / len(ranks_true)
    top3 = sum(1 for r in ranks_true if r <= 3) / len(ranks_true)
    say("   true digit is rank1 %.3f  rank<=3 %.3f" % (top1, top3))
    out["L4"] = {"rank1": round(top1, 3), "rank_le3": round(top3, 3)}

    # ---- L5: the decisive fix test -- tag the key with the position ----
    say("\n-- L5: tag each key with its position (the 'tagged' scheme) --")
    # key code, position tag: two orthogonal blocks in the ds space
    half = DS // 2

    def tagged_key(i, pos):
        v = torch.zeros(DS, device=dev)
        v[i % half] = 1.0                       # identity block
        v[half + pos] = 1.0                     # position block
        return v / v.norm()

    # with tagged keys, ONE matrix can hold all positions at once.
    # NOTE: the loop must index values by POSITION IN THE LIST, not by the key value --
    # the previous version used vals[k] where k is a key id, which is out of range.
    Ktag = torch.stack([tagged_key(keys[i], pos)
                        for i in range(K_STORE) for pos in range(NDIG)])
    Vtag = torch.stack([Ed[enc.stoi[vals[i][pos]]]
                        for i in range(K_STORE) for pos in range(NDIG)])
    Mtag = Vtag.T @ Ktag
    Gt = Ktag @ Ktag.T + 1e-6 * torch.eye(Ktag.shape[0], device=dev)
    Vtag_all = (Mtag @ Ktag.T) @ torch.linalg.inv(Gt)

    ok_tag = 0
    preds_tag = []
    for i in range(K_STORE):
        s = []
        for pos in range(NDIG):
            q = tagged_key(keys[i], pos)
            vhat = Mtag @ q
            sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vtag_all.T, dim=1)
            j = int(sims.argmax())
            tv = Vtag_all[:, j]
            ts = torch.nn.functional.cosine_similarity(tv.unsqueeze(0), Ed, dim=1)
            dsims = ts[digit_ids]
            s.append(enc.tokens[digit_ids[int(dsims.argmax())]])
        pred = "".join(s)
        preds_tag.append(pred)
        ok_tag += (pred == vals[i])
    say("   tagged single-matrix exact %d/%d = %.3f"
        % (ok_tag, K_STORE, ok_tag / K_STORE))
    say("   preds %s" % preds_tag[:5])
    say("   truth %s" % vals[:5])
    out["L5_tagged"] = {"exact": round(ok_tag / K_STORE, 3),
                        "keys_in_matrix": int(Ktag.shape[0])}

    # ---- L6: the real question -- does the rank come from the VALUE side? ----
    say("\n-- L6: why is rank only ~10? check the value-direction span --")
    for pos in range(NDIG):
        Vpos = torch.stack([Ed[enc.stoi[vals[i][pos]]] for i in range(K_STORE)])
        S = torch.linalg.svdvals(Vpos)
        r = int((S / (S[0] + 1e-12) > 1e-6).sum())
        say("   position %d: distinct value directions = %d (only 10 digits exist)"
            % (pos, r))
    alldig = Ed[digit_ids]
    S = torch.linalg.svdvals(alldig)
    r_dig = int((S / (S[0] + 1e-12) > 1e-6).sum())
    say("   all 10 digit directions span rank %d -> the state can hold at most that many"
        % r_dig)
    out["L6"] = {"digit_span_rank": r_dig,
                 "note": "rank(M) <= rank(value side); 10 digit tokens cap the state"}

    # ---- L7: control -- give each stored item a UNIQUE value direction ----
    say("\n-- L7: control -- unique value direction per item (should restore rank) --")
    torch.manual_seed(7)
    Vuni = torch.randn(K_STORE, DS, device=dev)
    Vuni = Vuni / Vuni.norm(dim=-1, keepdim=True)
    Muni = Vuni.T @ Kt
    S = torch.linalg.svdvals(Muni)
    r_uni = int((S / (S[0] + 1e-12) > 1e-6).sum())
    G2 = Kt @ Kt.T + 1e-6 * torch.eye(K_STORE, device=dev)
    Vuni_all = (Muni @ Kt.T) @ torch.linalg.inv(G2)
    ok_uni = 0
    for i in range(K_STORE):
        vhat = Muni @ Kt[i]
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vuni_all.T, dim=1)
        ok_uni += (int(sims.argmax()) == i)
    say("   rank(M) with unique values = %d, item-exact %.3f"
        % (r_uni, ok_uni / K_STORE))
    out["L7_unique_values"] = {"rank": r_uni, "exact": round(ok_uni / K_STORE, 3)}

    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
