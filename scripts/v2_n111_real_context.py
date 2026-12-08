"""n111: what is the REAL context limit, and what does it scale with?

The owner's objection is right and changes what has to be measured. "The design
intends long-range memory to live in OC, not in the state" is not an answer to
"the state forgets after 1000 tokens and long tasks get compacted constantly".
So measure three ceilings properly.

A. EXACT-ATTENTION WINDOW. This architecture's "context window" in the mainstream
   sense is the chunk length T: inside a chunk, all tokens attend to each other
   causally. There is no KV cache, so the cost is the [B,heads,T,T] score matrix.
   Find the largest T that actually trains on 4096 MiB (with and without
   gradient checkpointing), and report it as a real number.

B. STATE RETENTION vs `a`. n110 probed only D in {1k,10k,100k,1M} and reported
   0/3 almost everywhere -- a probe that mostly returns 0 has not located the
   boundary, it has only shown the boundary is below the first sample. Sweep D
   finely from 64 upward to find where retrieval actually stops working, for
   several `a`. The useful output is the DISTANCE, not a verdict.

C. RANK under CORRELATED keys. n110 wrote random keys and got exact=1.000 even at
   K=2ds, contradicting n5's hard step. n84 showed correlated keys are the case
   that breaks. Redo it with a correlation knob so the contradiction is resolved
   rather than repeated.
"""
import io
import json
import math
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n111_real_context.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

VRAM = 4096.0


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- A: exact window
def build(vocab, grad_ckpt=False):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=vocab, grad_checkpoint=grad_ckpt, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    return SL.SODModel(cfg).cuda()


def try_T(T, B=1, grad_ckpt=False, iters=2):
    import oc_enc
    enc = oc_enc.OCEncoder()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        m = build(len(enc), grad_ckpt).train()
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, foreach=False)
        ce = torch.nn.CrossEntropyLoss()
        x = torch.randint(0, len(enc), (B, T), device="cuda")
        y = torch.randint(0, len(enc), (B, T), device="cuda")
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(iters):
            lg, _ = m(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        ms = (time.time() - t0) / iters * 1000
        peak = torch.cuda.max_memory_allocated() / 1e6
        del m, opt, x, y
        torch.cuda.empty_cache()
        return {"T": T, "B": B, "grad_ckpt": grad_ckpt,
                "peak_MB": round(peak, 1), "ms_step": round(ms, 1),
                "fits": peak < VRAM}
    except RuntimeError as e:
        torch.cuda.empty_cache()
        return {"T": T, "B": B, "grad_ckpt": grad_ckpt,
                "error": str(e).split("\n")[0][:70]}


def part_A():
    say("== A. EXACT-ATTENTION WINDOW: largest chunk T that trains ==")
    say("   (this is what a mainstream model calls its context window)")
    say("   %7s %3s %9s %10s %9s %s"
        % ("T", "B", "gradckpt", "peak MB", "ms/step", "verdict"))
    rows = []
    for ck in (False, True):
        for T in (512, 1024, 2048, 4096, 8192, 16384):
            r = try_T(T, 1, ck)
            rows.append(r)
            if "error" in r:
                say("   %7d %3d %9s %10s %9s %s"
                    % (T, 1, ck, "-", "-", "does not fit: " + r["error"]))
                break
            say("   %7d %3d %9s %10.1f %9.1f %s"
                % (T, 1, ck, r["peak_MB"], r["ms_step"],
                   "fits" if r["fits"] else "SPILLS past 4096"))
    fit = [r for r in rows if r.get("fits")]
    if fit:
        best = max(fit, key=lambda r: r["T"])
        say("\n   largest T that fits in real VRAM: %d tokens (B=1, grad_ckpt=%s, %.0f MB)"
            % (best["T"], best["grad_ckpt"], best["peak_MB"]))
    return rows


# ---------------------------------------------------------------- B: retention vs a
def state_after(D, ds, a, device="cuda", block=100_000):
    """M for a needle at position 0 followed by D-1 random fillers."""
    g = torch.Generator(device=device).manual_seed(0)
    k0 = torch.zeros(ds, device=device); k0[0] = 1.0
    v0 = torch.zeros(ds, device=device); v0[1] = 1.0
    M = (a ** (D - 1)) * torch.outer(v0, k0)
    s = 1
    while s < D:
        n = min(block, D - s)
        K = torch.randn(n, ds, device=device, generator=g)
        K = K / K.norm(dim=-1, keepdim=True)
        V = torch.randn(n, ds, device=device, generator=g)
        V = V / V.norm(dim=-1, keepdim=True)
        e = (D - 1 - torch.arange(s, s + n, device=device)).float()
        w = torch.pow(torch.tensor(a, device=device), e)
        M = M + (V * w[:, None]).T @ K
        s += n
    return M, k0, v0


def part_B():
    say("\n== B. STATE RETENTION: at what distance does an item stop coming back ==")
    say("   needle written at position 0, then D filler items, then query its key")
    say("   'ok' = needle's own value beats 32 random values under cosine\n")
    ds = 64
    dists = [128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000]
    out = {}
    for a in (0.999, 0.9999, 0.99999, 0.999999):
        hl = math.log(0.5) / math.log(a)
        line = []
        for D in dists:
            hits = 0
            trials = 3
            for t in range(trials):
                M, k0, v0 = state_after(D, ds, a)
                vhat = M @ k0
                g = torch.Generator(device="cuda").manual_seed(500 + t)
                neg = torch.randn(32, ds, device="cuda", generator=g)
                neg = neg / neg.norm(dim=-1, keepdim=True)
                cp = torch.nn.functional.cosine_similarity(vhat[None], v0[None])
                cn = torch.nn.functional.cosine_similarity(vhat[None], neg)
                hits += int((cp > cn).all())
            line.append("%d/%d" % (hits, trials))
            out["a%g_D%d" % (a, D)] = hits
        say("   a=%-9g half-life %7.0f tok" % (a, hl))
        say("      D:  " + "  ".join("%6d" % d for d in dists))
        say("      ok: " + "  ".join("%6s" % x for x in line))
        # last distance that still worked on every trial
        last = None
        for D in dists:
            if out["a%g_D%d" % (a, D)] == 3:
                last = D
        say("      -> fully retrievable up to D=%s tokens\n" % (last if last else "none"))
        out["a%g_max_full" % a] = last
    return out


# ---------------------------------------------------------------- C: rank, correlated keys
def part_C():
    say("== C. RANK vs KEY CORRELATION (resolves the n110/n5 contradiction) ==")
    say("   keys share a common component rho; rho=0 should stay exact, rho->1 should collapse")
    say("   %5s %5s %6s %10s %10s" % ("ds", "K", "rho", "rank(M)", "exact"))
    out = {}
    ds = 64
    device = "cuda"
    for rho in (0.0, 0.5, 0.9, 0.99):
        for K in (32, 64, 96):
            g = torch.Generator(device=device).manual_seed(11)
            common = torch.randn(ds, device=device)
            common = common / common.norm()
            Ks = torch.randn(K, ds, device=device, generator=g)
            Ks = Ks / Ks.norm(dim=-1, keepdim=True)
            keys = (1 - rho) * Ks + rho * common[None]
            keys = keys / keys.norm(dim=-1, keepdim=True)
            vals = torch.randn(K, ds, device=device, generator=g)
            vals = vals / vals.norm(dim=-1, keepdim=True)
            M = vals.T @ keys
            sv = torch.linalg.svdvals(M)
            rank = int((sv / (sv[0] + 1e-12) > 1e-6).sum())
            G = keys @ keys.T + 1e-6 * torch.eye(K, device=device)
            try:
                Vall = (M @ keys.T) @ torch.linalg.inv(G)
            except Exception:
                Vall = (M @ keys.T) @ torch.linalg.pinv(G)
            hit = 0
            for i in range(K):
                vhat = M @ keys[i]
                sims = torch.nn.functional.cosine_similarity(vhat[None], Vall.T, dim=1)
                hit += int(int(sims.argmax()) == i)
            say("   %5d %5d %6.2f %10d %10.3f" % (ds, K, rho, rank, hit / K))
            out["ds%d_K%d_rho%g" % (ds, K, rho)] = {"rank": rank, "exact": round(hit / K, 3)}
        say("")
    return out


def main():
    r = {"exact_window": part_A(), "retention": part_B(), "rank_correlated": part_C()}
    json.dump(r, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("DONE -> %s" % OUT)


if __name__ == "__main__":
    main()
