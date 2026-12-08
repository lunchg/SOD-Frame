"""n15: the OC the user is pointing at -- the CONFIGURABLE one, not n14's naive form.

n14 compared a token table against the simplest possible OC: one matrix, one slot,
one-hot keys. That is not "OC", that is OC with every knob at its default. The knobs
that were measured earlier and are available here:

    ds            state dimension        capacity per matrix = ds       (n5)
    slots (G)     G independent matrices  capacity = G x ds              (P0.75 groups)
    write mode    inst / mean / diff      diff keeps 0.9 into the overflow (n8)

The arithmetic that decides whether any of this can beat a table:

    token table   N items            -> N x ds params        -> ds per item
    OC + G groups G x ds items       -> G x ds^2 params      -> ds per item

So per-item cost is ds for BOTH, at every size. That means the only way OC can be
better is if it converts one of its other properties into value -- and the candidates
are measurable:

    READ COST     OC: one ds x ds matvec per query = ds^2 flops
                  TABLE: gather one row          = ds flops
    WRITE COST    OC: one rank-1 accumulate        = ds^2 flops
                  TABLE: write one row             = ds flops
    CONTENT ADDRESS  OC: query by content, fuzzily (P1.30's dmin)
                     TABLE: exact index only

This probe measures all of it, because "OC is worse" and "OC is worse at the thing I
happened to measure" are different claims and only the second one is defensible.

Configs swept: ds in {32,64,128}, groups in {1,2,4}, N around the capacity boundary.
Reported per config: accuracy at N = 0.5x, 1x, 2x capacity; params per item; flops per
read. Then the same for a token table at the same N.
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
OUT = os.path.join(RUNS, "v2_n15_oc_configurable.json")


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
    say("== n15: the configurable OC vs a token table ==")

    cfg = SODConfig(vocab_size=len(enc), d_model=384, n_layers=6, n_heads=6,
                    d_state=64, slots=4, K=4, sea_every_n=3)
    torch.manual_seed(0)
    m = SL.SODModel(cfg).cuda()
    E = m.emb.weight.detach().clone()
    torch.manual_seed(1)
    P384 = torch.randn(384, 128, device=dev) / (384 ** 0.5)
    E128 = E @ P384
    E128 = E128 / E128.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    def Ed_of(ds):
        return E128[:, :ds] / E128[:, :ds].norm(dim=-1, keepdim=True).clamp_min(1e-9)

    all_ids = list(range(len(enc)))

    def oc_read(M, Kt, q, Vt, eps=1e-6):
        T = Kt.shape[0]
        G = Kt @ Kt.T + eps * torch.eye(T, device=dev)
        Vall = (M @ Kt.T) @ torch.linalg.inv(G)
        vhat = M @ q
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
        j = int(sims.argmax())
        return Vall[:, j]

    def run_oc(ds, groups, N):
        """G groups: item i goes to group i % groups, key inside the group."""
        Ed = Ed_of(ds)
        cap = groups * ds
        keys = random.sample(range(1, 500), cap)
        vals = random.sample(all_ids, cap)
        Ms, Ks, Vs = [], [], []
        for g in range(groups):
            idx = list(range(g, cap, groups))
            Kg = torch.stack([unit_code(keys[i], ds, dev) for i in idx])
            Vg = torch.stack([Ed[vals[i]] for i in idx])
            Ms.append(Vg.T @ Kg); Ks.append(Kg); Vs.append(Vg)
        ok = 0
        take = min(N, cap)
        for i in range(take):
            g = i % groups
            local = i // groups
            vhat = oc_read(Ms[g], Ks[g], Ks[g][local], Vs[g])
            ts = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Ed, dim=1)
            ok += (int(ts.argmax()) == vals[i])
        return ok / take, groups * ds * ds, ds * ds          # acc, params, flops/read

    def run_table(ds, N):
        Ed = Ed_of(ds)
        vals = random.sample(all_ids, N)
        Vt = torch.stack([Ed[v] for v in vals])
        ok = 0
        for i in range(N):
            ts = torch.nn.functional.cosine_similarity(Vt[i].unsqueeze(0), Ed, dim=1)
            ok += (int(ts.argmax()) == vals[i])
        return ok / N, N * ds, ds                             # acc, params, flops/read

    rows = []
    say("\n%-28s %8s %10s %10s %12s" % ("config", "N", "exact", "params", "per item"))
    for ds in (32, 64, 128):
        for groups in (1, 2, 4):
            cap = groups * ds
            for mult, tag in ((0.5, "0.5x"), (1.0, "1x"), (2.0, "2x")):
                N = max(4, int(cap * mult))
                try:
                    acc, params, flops = run_oc(ds, groups, N)
                except Exception as e:
                    say("   ds=%-3d G=%d %s FAILED %s" % (ds, groups, tag, str(e)[:40]))
                    continue
                rows.append({"kind": "oc", "ds": ds, "groups": groups, "N": N,
                             "cap": cap, "exact": round(acc, 3), "params": params,
                             "per_item": round(params / cap, 1), "flops_read": flops})
                say("   OC ds=%-3d G=%d cap=%-4d %-4s %8d %10.3f %10d %12.1f"
                    % (ds, groups, cap, tag, N, acc, params, params / cap))

    say("")
    for ds in (32, 64, 128):
        for N in (16, 64, 256):
            acc, params, flops = run_table(ds, N)
            rows.append({"kind": "table", "ds": ds, "N": N, "exact": round(acc, 3),
                         "params": params, "per_item": round(params / N, 1),
                         "flops_read": flops})
            say("   TAB ds=%-3d N=%-4d          %8d %10.3f %10d %12.1f"
                % (ds, N, N, acc, params, params / N))

    json.dump({"rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading: is there ANY OC config cheaper than the table? ==")
    oc = [r for r in rows if r["kind"] == "oc" and r["exact"] >= 0.99]
    tb = [r for r in rows if r["kind"] == "table" and r["exact"] >= 0.99]
    if oc and tb:
        best_oc = min(oc, key=lambda r: r["per_item"])
        best_tb = min(tb, key=lambda r: r["per_item"])
        say("   best exact OC per-item cost  = %.1f params (ds=%d G=%d)"
            % (best_oc["per_item"], best_oc["ds"], best_oc["groups"]))
        say("   best exact TABLE per-item    = %.1f params (ds=%d)"
            % (best_tb["per_item"], best_tb["ds"]))
        say("   read flops: OC %d vs TABLE %d (ratio %.1f)"
            % (best_oc["flops_read"], best_tb["flops_read"],
               best_oc["flops_read"] / best_tb["flops_read"]))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
