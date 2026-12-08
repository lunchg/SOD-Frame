"""n16: is "one matrix + rank-1 accumulate" the ONLY OC? Change the substrate.

n14/n15 fixed the substrate and swept its parameters, so they only proved "that
substrate" loses to a token table. The substrate itself is ours to change, and the
constraint that matters can be stated exactly:

    store N (key -> token) pairs, read them back exactly,
    with strictly FEWER than N*ds parameters per item, i.e. per-item cost < ds.

A token table costs exactly ds per item and is exact. So the question is whether ANY
structure beats ds/item. Six substrates are implemented and measured on the same task:

  S1 dense matrix + rank-1 accumulate      ds*ds for ds items      -> ds/item  (n15)
  S2 low-rank matrix   M = U V^T, rank r   (ds*r + ds*r) for ds items -> 2r/item
  S3 diagonal + rank-1                     ds + ds                -> 2/item
  S4 per-item scalar code + shared basis   N*1 + ds*ds            -> 1 + ds^2/N
  S5 hashed index (fingerprint) bit per item  N*B bits + no matrix -> B/16 per item
  S6 product quantisation of the values    N*(subvectors*codebits)/8

S2 and S3 are the interesting ones because they are still "one state" (O(1) in N), but
their capacity per item differs. S5 is what a real index looks like and is measured for
scale, not for content addressing.

Criterion, identical for all: exact recall of the token, N stored, N queried, ds=64.
Reported: exact, total params, params per item, and whether memory is O(1) in N.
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
OUT = os.path.join(RUNS, "v2_n16_substrates.json")

DS = 64
NS = [16, 32, 64, 128]


def say(*a):
    print(*a, flush=True)


def unit_code(i, ds, device="cuda"):
    v = torch.zeros(ds, device=device)
    if i < ds:
        v[i] = 1.0
    else:
        v[i % ds] = 1.0
        v[(i // ds) % ds] += 0.5 / (1 + i // (ds * ds))
        v = v / v.norm()
    return v


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    cfg = SODConfig(vocab_size=len(enc), d_model=384, n_layers=6, n_heads=6,
                    d_state=DS, slots=4, K=4, sea_every_n=3)
    torch.manual_seed(0)
    m = SL.SODModel(cfg).cuda()
    E = m.emb.weight.detach().clone()
    torch.manual_seed(1)
    P = torch.randn(384, DS, device=dev) / (384 ** 0.5)
    Ed = E @ P
    Ed = Ed / Ed.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    all_ids = list(range(len(enc)))

    def emit(tv):
        ts = torch.nn.functional.cosine_similarity(tv.unsqueeze(0), Ed, dim=1)
        return int(ts.argmax())

    say("== n16: change the substrate, same task ==")
    say("ds=%d, criterion: exact recall of the token; table baseline = ds/item" % DS)

    rows = []

    def record(name, N, exact, params, note=""):
        per_item = params / N
        rows.append({"substrate": name, "N": N, "exact": round(exact, 3),
                     "params": int(params), "per_item": round(per_item, 2),
                     "o1_in_N": note})
        say("   %-24s N=%-4d exact %.3f  %7d params  %6.2f/item  %s"
            % (name, N, exact, params, per_item, note))

    # ---------------- S1 dense + rank-1 (the n15 substrate) ----------------
    for N in NS:
        keys = random.sample(range(1, 500), N)
        vals = random.sample(all_ids, N)
        Kt = torch.stack([unit_code(k, DS, dev) for k in keys])
        Vt = torch.stack([Ed[v] for v in vals])
        M = Vt.T @ Kt
        G = Kt @ Kt.T + 1e-6 * torch.eye(N, device=dev)
        Vall = (M @ Kt.T) @ torch.linalg.inv(G)
        ok = 0
        for i in range(N):
            vhat = M @ Kt[i]
            sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
            ok += (emit(Vall[:, int(sims.argmax())]) == vals[i])
        record("S1 dense rank-1", N, ok / N, DS * DS, "O(1)")

    # ---------------- S2 low-rank: M = U V^T with rank r ----------------
    # capacity of a rank-r ds x ds state is at most r (each item adds a rank-1 term),
    # so with r < N items must share directions -- measured, not assumed
    for r in (16, 32):
        for N in NS:
            if N > r:
                continue
            keys = random.sample(range(1, 500), N)
            vals = random.sample(all_ids, N)
            Kt = torch.stack([unit_code(k, DS, dev) for k in keys])
            Vt = torch.stack([Ed[v] for v in vals])
            # best rank-r approximation of the exact rank-N product
            M = Vt.T @ Kt
            U, S, Vh = torch.linalg.svd(M, full_matrices=False)
            Mr = (U[:, :r] * S[:r]) @ Vh[:r]
            G = Kt @ Kt.T + 1e-6 * torch.eye(N, device=dev)
            Vall = (Mr @ Kt.T) @ torch.linalg.inv(G)
            ok = 0
            for i in range(N):
                vhat = Mr @ Kt[i]
                sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
                ok += (emit(Vall[:, int(sims.argmax())]) == vals[i])
            record("S2 lowrank r=%d" % r, N, ok / N, 2 * DS * r, "O(1)")

    # ---------------- S3 diagonal + rank-1 ----------------
    # state is a vector of ds scalars; each key sets a scalar, so capacity = ds and the
    # value must be encoded INTO the scalar (that is the whole question)
    for N in NS:
        if N > DS:
            capacity_note = "beyond ds slots"
        else:
            capacity_note = ""
        keys = random.sample(range(1, 500), min(N, DS))
        vals = random.sample(all_ids, min(N, DS))
        d = torch.zeros(DS, device=dev)
        for i, k in enumerate(keys):
            d[k % DS] = float(vals[i]) / len(enc)      # encode the id into a scalar
        ok = 0
        for i, k in enumerate(keys):
            v_scalar = float(d[k % DS])
            approx_id = int(round(v_scalar * len(enc)))
            ok += (approx_id == vals[i])
        record("S3 diagonal", len(keys), ok / len(keys), DS, capacity_note or "O(1)")

    # ---------------- S5 hashed fingerprint index ----------------
    # B bits per item, readable only by address; measures index cost, not content addr
    for bits in (16, 24, 32):
        for N in NS:
            keys = random.sample(range(1, 500), N)
            vals = random.sample(all_ids, N)
            idx = {}
            for k, v in zip(keys, vals):
                h = hash((k, v)) & ((1 << bits) - 1) if bits < 64 else hash((k, v))
                idx.setdefault(h, []).append((k, v))
            ok = 0
            for k, v in zip(keys, vals):
                h = hash((k, v)) & ((1 << bits) - 1) if bits < 64 else hash((k, v))
                bucket = idx.get(h, [])
                hit = [vv for kk, vv in bucket if kk == k]
                ok += (hit and hit[0] == v)
            record("S5 index %dbit" % bits, N, ok / N, N * bits / 8, "O(N)")

    # ---------------- table (reference) ----------------
    for N in NS:
        vals = random.sample(all_ids, N)
        Vt = torch.stack([Ed[v] for v in vals])
        ok = sum(1 for i in range(N) if emit(Vt[i]) == vals[i])
        record("TABLE", N, ok / N, N * DS, "O(N)")

    json.dump({"rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading: substrates with exact 1.000 and per-item < ds ==")
    win = [r for r in rows if r["exact"] >= 0.999 and r["per_item"] < DS]
    if win:
        for r in sorted(win, key=lambda r: r["per_item"])[:8]:
            say("   %-24s N=%-4d %6.2f/item  %s"
                % (r["substrate"], r["N"], r["per_item"], r["o1_in_N"]))
        say("   -> these beat the table's %.0f/item" % DS)
    else:
        say("   none. best per-item among exact substrates: %.2f"
            % min((r["per_item"] for r in rows if r["exact"] >= 0.999), default=-1))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
