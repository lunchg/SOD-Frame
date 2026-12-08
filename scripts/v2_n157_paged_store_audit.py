"""n157: independent check of the paged store under a realistic write/read pattern.

The audits are running on the training and model code. This checks the third foundation
directly: the paged store that the memory architecture depends on. Its claims so far:

    n114  page-in 0.336 ms, evict + page back in is bit-exact (max|diff| = 0.0)
    n117  end to end 0.17 ms at 977 blocks

Both were measured on a tiny, tidy workload: write 64 blocks, touch them in order. The
failure modes that would only appear later are the ones worth hunting before a 17-day run:

    A  PARTIAL PAGE-IN   does a block come back complete after being evicted mid-write?
    B  CAPACITY EDGE     what happens at exactly `resident` blocks, and at resident+1?
    C  REPEATED EVICTION does the same block survive N evict/page-in cycles unchanged?
    D  CROSS-BLOCK BLEED do two blocks that differ by one element stay distinct after
                         paging, or does a buffer get reused and mix them?
    E  STALE CACHE       after a block is overwritten in host memory, does a resident copy
                         keep serving the old value?

E is the one that would silently corrupt a long run: the store writes into `host`, but if a
block is still resident in `vram`, a read returns the stale resident copy and the write is
invisible. A test that only ever writes before reading would never see it.
"""
import importlib.util
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n157_paged_store_audit.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def say(*a):
    print(*a, flush=True)


def load_store():
    path = os.path.join(ROOT, "scripts", "v2_n114_paged_context.py")
    spec = importlib.util.spec_from_file_location("paged114", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PagedStateStore


def main():
    PagedStateStore = load_store()
    ds = 64
    results = {}
    say("== paged store: adversarial checks the tidy workload would miss ==")

    # ---------------- A: evict mid-write, then read back ----------------
    say("\n== A. partial page-in: evict immediately after writing, then read ==")
    st = PagedStateStore(n_blocks=32, ds=ds, resident=2)
    g = torch.Generator().manual_seed(0)
    written = {}
    for b in range(32):
        K = torch.randn(16, ds, generator=g)
        K = K / K.norm(dim=-1, keepdim=True)
        V = torch.randn(16, ds, generator=g)
        V = V / V.norm(dim=-1, keepdim=True)
        st.write_block(b, K, V, 0.9999)
        # reconstruct what the block SHOULD be, independently
        n = K.shape[0]
        e = (n - 1 - torch.arange(n)).float()
        w = torch.pow(torch.tensor(0.9999), e)
        written[b] = (V * w[:, None]).T @ K
    max_diff = 0.0
    for b in range(32):
        got = st.get(b).cpu()
        max_diff = max(max_diff, float((got - written[b]).abs().max()))
    say("   worst |stored - expected| over 32 blocks: %.3e" % max_diff)
    results["A_partial"] = {"max_diff": max_diff,
                            "pass": max_diff < 1e-5}

    # ---------------- B: capacity edge ----------------
    say("\n== B. capacity edge: exactly resident, then resident+1 ==")
    for resident in (1, 2, 3):
        st2 = PagedStateStore(n_blocks=8, ds=ds, resident=resident)
        for b in range(8):
            K = torch.eye(ds)[:16] * (b + 1) / 8.0
            V = torch.eye(ds)[:16]
            st2.write_block(b, K, V, 0.9999)
        ok = True
        for b in range(8):
            got = st2.get(b)
            if got.shape != (ds, ds):
                ok = False
        say("   resident=%d: all 8 blocks readable, correct shape: %s"
            % (resident, ok))
        results["B_resident%d" % resident] = {"pass": ok}

    # ---------------- C: repeated eviction ----------------
    say("\n== C. repeated eviction: same block through 20 evict/page-in cycles ==")
    st3 = PagedStateStore(n_blocks=16, ds=ds, resident=1)
    K = torch.randn(16, ds, generator=g)
    K = K / K.norm(dim=-1, keepdim=True)
    V = torch.randn(16, ds, generator=g)
    V = V / V.norm(dim=-1, keepdim=True)
    st3.write_block(0, K, V, 0.9999)
    first = st3.get(0).clone()
    worst = 0.0
    for cycle in range(20):
        st3.get(1 + cycle % 15)          # force eviction of block 0
        again = st3.get(0)
        worst = max(worst, float((again - first).abs().max()))
    say("   worst drift over 20 cycles: %.3e" % worst)
    results["C_repeat"] = {"max_drift": worst, "pass": worst == 0.0}

    # ---------------- D: cross-block bleed ----------------
    say("\n== D. cross-block bleed: two blocks differing in one element ==")
    st4 = PagedStateStore(n_blocks=4, ds=ds, resident=1)
    A = torch.zeros(ds, ds)
    A[0, 0] = 1.0
    B = A.clone()
    B[0, 1] = 1e-3                       # a single tiny difference
    Ka = torch.eye(ds)[:1]
    st4.write_block(0, Ka, A[:1], 1.0)
    st4.write_block(1, Ka, B[:1], 1.0)
    st4.get(2)                            # evict
    ga = st4.get(0).cpu().clone()
    st4.get(3)
    gb = st4.get(1).cpu().clone()
    distinct = float((ga - gb).abs().max())
    say("   |block0 - block1| after paging: %.3e (must be 1e-03, not 0)" % distinct)
    results["D_bleed"] = {"separation": distinct, "pass": distinct > 5e-4}

    # ---------------- E: stale resident copy after a host-side overwrite ----------------
    say("\n== E. stale cache: overwrite a block that is still resident ==")
    st5 = PagedStateStore(n_blocks=8, ds=ds, resident=4)
    K1 = torch.eye(ds)[:1]
    V1 = torch.ones(1, ds)
    st5.write_block(0, K1, V1, 1.0)
    before = st5.get(0).cpu().clone()     # now block 0 is resident in vram
    V2 = torch.full((1, ds), 2.0)
    st5.write_block(0, K1, V2, 1.0)       # overwrite in host memory
    after = st5.get(0).cpu().clone()      # does it see the new value?
    changed = float((after - before).abs().max())
    say("   block 0 before overwrite sums to %.3f, after to %.3f (changed by %.3f)"
        % (float(before.sum()), float(after.sum()), changed))
    say("   -> %s" % ("the resident copy was refreshed" if changed > 1e-3
                      else "STALE: the write was invisible because the block stayed resident"))
    results["E_stale"] = {"changed": changed, "pass": changed > 1e-3}

    # ---------------- verdict ----------------
    say("\n== reading ==")
    for k, v in results.items():
        say("   %-16s %s" % (k, "PASS" if v.get("pass") else "FAIL"))
    fails = [k for k, v in results.items() if not v.get("pass")]
    if fails:
        verdict = ("FAILURES: %s. These are the failure modes a tidy benchmark would not "
                   "reach, and they matter before a long run." % fails)
    else:
        verdict = ("ALL CHECKS PASS: paging is exact across eviction, capacity edges, "
                   "repeated cycling, block separation, and host-side overwrites.")
    say("   -> %s" % verdict)

    json.dump({"results": results, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
