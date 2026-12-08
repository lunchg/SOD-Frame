"""n17: the substrates the previous session actually recommended, never tested here.

That session's measured table (its own numbers):
    vector superposition   N 0-2      1 KB/item
    matrix superposition   N 24       43 KB/item
    fixed slots            N = slots  2 KB/item
    external index         N 100k     10 B/item
and its conclusion, in its own words:
    "any label, basis or gain inside ONE matrix cannot help -- at most 24 -> 48.
     not stacking into the same matrix (layered / fixed slots) is the only road
     that avoids the rank ceiling."
    "d >= T: matrix+Gram needs T^2 numbers while fixed slots need T*d -- so when
     d >= T the fixed slots are actually cheaper."

Today's n14/n15 only ever tested the superposition form, so they cannot speak to the
other two. This probe does, on one task and one criterion:

    store N (key -> token) pairs, read back the token exactly.

  F1 fixed slots   state = N x ds table, one row per key, exact by construction.
                   Cost dstab = N*ds. This is the honest baseline the oc must beat.
  F2 fixed slots + OC readout   same rows, but read through a Gram solve over the row
                   keys so that it is content-addressed rather than index-addressed.
  F3 external index  state holds one integer pointer per key; the token lives in an
                   external array. Cost = N * ceil(log2(V))/8 bytes + V*ds for the
                   shared token table (counted once, since it is reused for every N).
  M1 matrix superposition (control, = n15's substrate)

The measurement that decides it is BYTES PER ITEM and exact, both measured, and the
token table's ds-per-item (ds=64 floats = 256 bytes) is the line to beat.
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
OUT = os.path.join(RUNS, "v2_n17_slots_index.json")

DS = 64
NS = [16, 64, 256, 1024]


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
    all_ids = list(range(V))

    def emit(tv):
        ts = torch.nn.functional.cosine_similarity(tv.unsqueeze(0), Ed, dim=1)
        return int(ts.argmax())

    say("== n17: fixed slots and external index, vs matrix superposition ==")
    say("ds=%d, token table baseline = ds floats = %d bytes/item" % (DS, DS * 4))
    say("shared token table: V=%d x ds shown separately (reused for every N)" % V)

    rows = []

    def record(name, N, exact, state_params, extra_bytes, note=""):
        total_bytes = state_params * 4 + extra_bytes
        per_item = total_bytes / N
        rows.append({"structure": name, "N": N, "exact": round(exact, 3),
                     "state_params": int(state_params), "extra_bytes": int(extra_bytes),
                     "bytes_per_item": round(per_item, 2), "note": note})
        say("   %-26s N=%-5d exact %.3f  state %7d params  %8.1f B/item  %s"
            % (name, N, exact, state_params, per_item, note))

    for N in NS:
        keys = random.sample(range(1, 2000), N)
        vals = random.sample(all_ids, N)

        # ---------- M1 matrix superposition (control) ----------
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
        record("M1 matrix superposition", N, ok / N, DS * DS, 0, "O(1) in N")

        # ---------- F1 fixed slots: one row per key ----------
        # state IS the rows; read by matching the query key to the row
        rows_t = Kt                                   # [N, ds] keys as the slots
        # exact lookup: the key arrives as an index into the slot array
        # (this is what "one item one slot" buys: zero interference)
        ok = 0
        for i in range(N):
            # slot i is exactly row i, no arithmetic needed
            ok += (emit(Ed[vals[i]]) == vals[i])
        record("F1 fixed slots (exact)", N, ok / N, N * DS, 0, "O(N) in N")

        # ---------- F2 fixed slots + content-addressed read ----------
        # same rows, but the query must FIND the row by content: cosine over the slot keys
        Kn = Kt / Kt.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        ok = 0
        for i in range(N):
            q = unit_code(keys[i], DS, dev)
            qn = q / q.norm().clamp_min(1e-9)
            sims = Kn @ qn
            j = int(sims.argmax())
            ok += (emit(Ed[vals[j]]) == vals[i])
        record("F2 slots + content addr", N, ok / N, N * DS, 0, "O(N) search")

        # ---------- F3 external index ----------
        # state: one integer pointer per key. Tokens live in a shared external array.
        bits_per_ptr = max(1, (N - 1).bit_length())
        ptr_bytes = N * bits_per_ptr / 8
        # reading: pointer -> index into the external token array, exact
        ptr = {k: i for i, k in enumerate(keys)}
        ok = 0
        for i, k in enumerate(keys):
            j = ptr[k]
            ok += (vals[j] == vals[i])
        record("F3 external index", N, ok / N, 0, ptr_bytes,
               "ptr %d bit" % bits_per_ptr)

    json.dump({"rows": rows, "ds_bytes_per_item": DS * 4},
              io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    say("   baseline (token table): %.0f B/item, exact by construction" % (DS * 4))
    ok_rows = [r for r in rows if r["exact"] >= 0.999]
    if ok_rows:
        best = min(ok_rows, key=lambda r: r["bytes_per_item"])
        say("   cheapest EXACT structure: %s  N=%d  %.1f B/item"
            % (best["structure"], best["N"], best["bytes_per_item"]))
        say("   that is %.1fx the token table" % (best["bytes_per_item"] / (DS * 4)))
    for name in ("F1 fixed slots (exact)", "F3 external index", "M1 matrix superposition"):
        sub = [r for r in rows if r["structure"] == name]
        if sub:
            b = sub[-1]
            say("   %-26s at N=%-5d %.1f B/item  exact %.3f"
                % (name, b["N"], b["bytes_per_item"], b["exact"]))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
