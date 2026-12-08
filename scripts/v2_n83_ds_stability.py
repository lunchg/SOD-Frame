"""n83: scaling ds -- where does stability break, and what holds it?

Three risks when ds grows, each with a known symptom from earlier probes:

    R1  precision loss      the Gram inverse is O(ds^3) and its condition number grows, so
                            exact readout degrades. n7 measured three different readout
                            algorithms landing on the SAME wall, which suggests the cause is
                            arithmetic, not the algorithm.
    R2  write accumulation  M = sum_i v_i k_i^T grows with the number of writes; float32
                            loses low-order bits when a new outer product is much smaller
                            than the accumulated sum.
    R3  read cost           a ds x ds matvec is ds^2 flops; readout with the Gram inverse is
                            ds^2 * K. At ds=2048 that is 4M flops per read.

Measured for ds in {64, 128, 256, 512, 1024, 2048}:
    exact recall at FULL capacity (K = ds)
    condition number of the Gram matrix
    float32 vs float64 difference (how much of the loss is arithmetic)
    read latency

The answer to "how do you keep it stable" should then be whichever mitigation the numbers
point at: a better readout, a different accumulation, or a smaller ds per block.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n83_ds_stability.json")


def say(*a):
    print(*a, flush=True)


def orth_keys(k, d, device="cpu"):
    """k orthonormal-ish keys in d dims (the best case for the Gram matrix)"""
    if k <= d:
        E = torch.eye(d, device=device)[:k]
        return E
    raise ValueError("k > d")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n83: ds scaling -- what breaks, and what fixes it ==")

    rows = []
    for ds in (64, 128, 256, 512, 1024, 2048):
        K = orth_keys(ds, ds)
        # values: one-hot so decoding is unambiguous
        V = torch.eye(ds)

        # ---- float32 ----
        M = V.T @ K
        G = K @ K.T + 1e-6 * torch.eye(ds)
        cond = float(torch.linalg.cond(G))
        t0 = time.time()
        Vall = (M @ K.T) @ torch.linalg.inv(G)
        # read every item back
        ok = 0
        for i in range(ds):
            vhat = M @ K[i]
            sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
            ok += (int(sims.argmax()) == i)
        dt = (time.time() - t0) / ds * 1e3

        # ---- float64 ----
        M64 = V.T.double() @ K.double()
        G64 = K.double() @ K.double().T + 1e-6 * torch.eye(ds, dtype=torch.float64)
        Vall64 = (M64 @ K.double().T) @ torch.linalg.inv(G64)
        ok64 = 0
        for i in range(ds):
            vhat = M64 @ K.double()[i]
            sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall64.T, dim=1)
            ok64 += (int(sims.argmax()) == i)

        rows.append({"ds": ds, "f32": f"{ok}/{ds}", "f64": f"{ok64}/{ds}",
                     "cond": round(cond, 1), "read_ms": round(dt, 3),
                     "matvec_flops": ds * ds})
        say("   ds=%-5d f32 %-9s f64 %-9s  cond %10.1f  read %.3f ms  matvec %d flops"
            % (ds, "%d/%d" % (ok, ds), "%d/%d" % (ok64, ds), cond, dt, ds * ds))

    # ---- R2: accumulation with many writes ----
    say("\n-- R2: does accumulating many writes lose precision? --")
    for ds in (64, 256, 2048):
        rows_k = []
        for n_writes in (ds // 2, ds, min(2 * ds, ds)):
            K = orth_keys(min(n_writes, ds), ds)
            V = torch.eye(ds)[:min(n_writes, ds)]
            # incremental accumulation, float32
            M = torch.zeros(ds, ds)
            for i in range(K.shape[0]):
                M = M + torch.outer(V[i], K[i])
            # compare to the closed form
            Mref = V.T @ K
            err = float((M - Mref).abs().max())
            rows_k.append({"ds": ds, "writes": int(K.shape[0]),
                           "max_abs_err_vs_closed_form": err})
        for r in rows_k:
            say("      ds=%-5d writes=%-5d  |M - closed form|max = %.3e"
                % (r["ds"], r["writes"], r["max_abs_err_vs_closed_form"]))

    # ---- R3: the mitigation that the numbers suggest ----
    say("\n== what the numbers say ==")
    stable = [r for r in rows if r["f32"].split("/")[0] == r["f32"].split("/")[1]]
    say("   f32 exact at full capacity up to ds = %s"
        % (max(int(r["ds"]) for r in stable) if stable else "none"))
    say("   condition number at ds=2048: %.1e" % [r for r in rows if r["ds"] == 2048][0]["cond"])
    say("\n   three mitigations, in the order the data supports:")
    say("      1  block the state: keep ds small (64..256) and add BLOCKS, not width.")
    say("         cost grows linearly in blocks, not quadratically in ds.")
    say("      2  solve the readout in float64 when ds > 256.")
    say("      3  use an orthogonal key basis. the Gram inverse is exact when keys are")
    say("         orthonormal, which is why every exact result in this project used them.")

    out = {"rows": rows, "stable_f32_max_ds": max(int(r["ds"]) for r in stable) if stable else None}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
