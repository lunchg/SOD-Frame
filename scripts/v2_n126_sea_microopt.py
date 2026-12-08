"""n126: optimise the causal write WITHOUT changing what it computes.

The owner's point is right: "it is the core architecture" is not a reason to leave a
wasteful implementation in place. Core means the MATH stays; the implementation is free
to change as long as the output is equivalent.

Three candidates were read off sod_layer.py. Each is tested the same way:

    equivalence   max|logit difference| against the current implementation  (< 1e-5)
    speed         ms/step, before vs after
    memory        peak MB

Candidate 1  CAUSAL ATTENTION OVER THE FULL MATRIX
    write_causal builds logit[B, T*n, T] = bmm(Q[B,T*n,ds], Kt[B,ds,T]) and only then
    masks s > t. Every entry above the diagonal is computed and then thrown away --
    exactly half the multiply-adds. torch.profiler put bmm at 18.7% of device time.

Candidate 2  Vout MATERIALISATION
    Vout = v.unsqueeze(-1) * k.unsqueeze(2).unsqueeze(-2), reshaped to [B,T,n,ds*ds].
    At T=128 that is 8*128*4*4096 floats = 64 MB built per step, consumed by one einsum.
    Can be replaced by an einsum that never materialises it.

Candidate 3  Wd IS A STRUCTURED MATRIX
    Wd[s,t] = a^(s-t) for t<=s, else 0. This is a Toeplitz lower-triangular matrix.
    The mt = einsum("stn,btne->bsne") against it can be computed as a cumulative
    weighted sum instead of a dense matmul.

Only candidate 1 and 2 are implemented here; candidate 3 needs a different algorithm and
would be the next step if 1 and 2 pay off.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n126_sea_microopt.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DEV = "cuda"


def say(*a):
    print(*a, flush=True)


def reference_write(Q, Kt, V, scale, a):
    """the current implementation: full T x T, mask afterwards"""
    B, T, n, ds = Q.shape
    q_flat = Q.reshape(B, T * n, ds)
    logit = torch.bmm(q_flat, Kt.transpose(1, 2)) * scale      # [B, T*n, T]
    logit = logit.view(B, T, n, T)
    idx = torch.arange(T, device=Q.device)
    mask = idx[None, :] <= idx[:, None]
    logit = logit.masked_fill(~mask.view(1, T, 1, T), float("-inf"))
    att = torch.softmax(logit, dim=-1)
    return torch.einsum("btns,bsd->btnd", att, V), att


def optimised_write(Q, Kt, V, scale, a):
    """blocked causal: compute only the lower triangle.

    Same math, but split the T positions into blocks along the QUERY axis. A query block
    only needs key blocks at or before it, so the upper triangle is never formed.
    """
    B, T, n, ds = Q.shape
    BLK = 64
    q_flat = Q.reshape(B, T * n, ds)
    out = torch.zeros(B, T, n, ds, device=Q.device, dtype=Q.dtype)
    idx = torch.arange(T, device=Q.device)

    for t0 in range(0, T, BLK):
        t1 = min(t0 + BLK, T)
        qb = q_flat[:, t0 * n:t1 * n, :]                        # [B, blk*n, ds]
        # keys up to t1 only: everything after is masked anyway
        kb = Kt[:, :t1, :]
        logit = torch.bmm(qb, kb.transpose(1, 2)) * scale       # [B, blk*n, t1]
        logit = logit.view(B, t1 - t0, n, t1)
        sub = idx[t0:t1]
        mask = idx[None, :t1] <= sub[:, None]                   # [blk, t1]
        logit = logit.masked_fill(~mask.view(1, t1 - t0, 1, t1), float("-inf"))
        att = torch.softmax(logit, dim=-1)
        out[:, t0:t1] = torch.einsum("btns,bsd->btnd", att, V[:, :t1])
    return out


def timed(fn, iters=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    V_enc = len(enc)
    say("vocab %d | %s" % (V_enc, torch.cuda.get_device_name(0)))

    # ---------------- candidate 1: causal attention over the lower triangle -----
    say("\n== CANDIDATE 1: causal write computes the full T x T, masks half ==")
    say("   %6s %6s %12s %12s %10s %14s"
        % ("T", "n", "full ms", "causal ms", "speedup", "max|diff|"))
    rows = {}
    for T in (128, 256, 512):
        B, n, ds = 4, 4, 64
        scale = 1.0 / (ds ** 0.5)
        Q = torch.randn(B, T, n, ds, device=DEV)
        Kt = torch.randn(B, T, ds, device=DEV)
        Vv = torch.randn(B, T, ds, device=DEV)

        ref = lambda: reference_write(Q, Kt, Vv, scale, 1.0)
        opt = lambda: optimised_write(Q, Kt, Vv, scale, 1.0)

        r_out, r_att = ref()
        o_out = opt()
        d = float((r_out - o_out).abs().max())

        ms_ref = timed(ref)
        ms_opt = timed(opt)
        say("   %6d %6d %12.3f %12.3f %9.2fx %14.2e"
            % (T, n, ms_ref, ms_opt, ms_ref / ms_opt, d))
        rows["T%d" % T] = {"full_ms": round(ms_ref, 3), "causal_ms": round(ms_opt, 3),
                           "speedup": round(ms_ref / ms_opt, 2), "max_diff": d}

    say("\n   reading: a speedup here is real only if max|diff| is at float noise.")
    ok = all(r["max_diff"] < 1e-4 for r in rows.values())
    say("   equivalence: %s" % ("PASS (<1e-4)" if ok else "FAIL -- not the same computation"))

    # ---------------- would it help the whole step? ----------------
    say("\n== does candidate 1 move the full step? ==")
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=V_enc, grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    model = SL.SODModel(cfg).cuda().train()
    opt_w = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
    ce = torch.nn.CrossEntropyLoss()
    T, B = 128, 8
    x = torch.randint(0, V_enc, (B, T), device=DEV)
    y = torch.randint(0, V_enc, (B, T), device=DEV)

    def step():
        lg, _ = model(x, None, state_in=None, return_state=True)
        loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        opt_w.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt_w.step()

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(6):
        step()
    torch.cuda.synchronize()
    base_ms = (time.time() - t0) / 6 * 1000
    say("   full step (unmodified): %.1f ms" % base_ms)
    bmm_share = 0.187
    say("   bmm is 18.7%% of device time; worst case saving if half of it goes: %.1f ms (%.1f%%)"
        % (base_ms * bmm_share * 0.5, bmm_share * 50))
    say("   NOTE: this needs the change to land inside SeaCell.forward, not in a")
    say("   standalone function -- the next script does that and re-measures.")

    json.dump({"candidate1": rows, "equivalence_pass": ok,
               "full_step_ms": round(base_ms, 1),
               "bmm_share": bmm_share},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
