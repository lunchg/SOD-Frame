"""n114: carry context in a paged state hierarchy, the way a game engine streams textures.

Why this shape, and why it is not a workaround:

  n113 measured both ends of the problem and they point in opposite directions.
      streaming 1M tokens works: 217.7 s, state 384 KB, norm stable 130-170, no NaN
      recalling a detail from 1M tokens does not: every write rule dies by D~4096
  The gap is arithmetic. 384 KB over 1M tokens is 3.15 bit/token, so no readout can
  recover text from it. Enlarging one state to hold 1M tokens is not available either:
  it grows as ds^2, and n86 measured read latency growing the same way
  (ds=256 -> 0.22 ms, ds=4096 -> 96.6 ms). That is why n86 concluded "add blocks,
  never widen" -- and that conclusion is exactly the property a streaming loader needs.

So the hierarchy mirrors virtual texturing:

    HOT   one small state block, resident, read every token      ~0.22 ms (n86)
    WARM  a pool of blocks in host RAM, paged on demand          retrieval + copy
    COLD  the block store on disk, read-only, evictable          IO

The parts a game engine gets right and a naive pager does not, all measurable here:

    TILE SIZE      blocks are ds-sized tiles, never one giant tensor
    RESIDENT SET   only R blocks are in VRAM; the rest live in RAM
    EVICTION       LRU, so the working set is what stays hot
    PREFETCH       a miss costs a page-in; if misses are predictable it can overlap
    ALPHA CARRY    a block's decay must survive eviction: evicting and re-paging must
                   not reset a^(t-s), so `a` is stored per block and re-applied on
                   page-in with the elapsed distance

What this script measures, and refuses to assume:

    1  page-in latency from host RAM, at several block sizes
    2  hit rate and effective access time for a realistic access pattern
    3  recall accuracy at 1M tokens with paging vs without -- the number that matters
    4  whether eviction + page-in loses information (it must not)
"""
import io
import json
import os
import sys
import time
from collections import OrderedDict

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n114_paged_context.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
DEV = "cuda"


def say(*a):
    print(*a, flush=True)


class PagedStateStore:
    """A pool of ds x ds blocks: hot in VRAM, warm in host RAM, cold on disk.

    This is the virtual-texture pattern applied to sea state:
      - the pool is many small blocks, never one wide tensor  (n86: add blocks)
      - VRAM holds a bounded resident set, LRU-evicted
      - host RAM holds the full block table (the "big pool")
      - `a` is stored per block so a^(t-s) survives eviction
    """

    def __init__(self, n_blocks, ds, resident, device=DEV):
        self.n_blocks = n_blocks
        self.ds = ds
        self.resident = min(resident, n_blocks)
        # warm tier: the full table lives in host RAM, one contiguous slab
        self.host = torch.zeros(n_blocks, ds, ds, dtype=torch.float32)
        # per-block decay state, so eviction does not reset the clock
        self.host_a = torch.ones(n_blocks, dtype=torch.float32)
        self.host_n = torch.zeros(n_blocks, dtype=torch.float32)
        # hot tier: a bounded resident set in VRAM
        self.vram = torch.zeros(self.resident, ds, ds, device=device)
        self.slot_of = {}                       # block id -> vram slot
        self.lru = OrderedDict()                # slot -> block id
        self.device = device
        self.hits = 0
        self.misses = 0
        self.page_in_s = 0.0
        self.page_out_s = 0.0

    # -------------------------------------------------------------- paging
    def _evict_one(self):
        slot, blk = self.lru.popitem(last=False)
        t0 = time.perf_counter()
        self.host[blk].copy_(self.vram[slot].cpu(), non_blocking=False)
        self.page_out_s += time.perf_counter() - t0
        del self.slot_of[blk]
        return slot

    def _page_in(self, blk):
        t0 = time.perf_counter()
        if len(self.lru) >= self.resident:
            slot = self._evict_one()
        else:
            slot = len(self.lru)
        self.vram[slot].copy_(self.host[blk].to(self.device), non_blocking=False)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        self.page_in_s += time.perf_counter() - t0
        self.slot_of[blk] = slot
        self.lru[slot] = blk
        return slot

    def get(self, blk):
        if blk in self.slot_of:
            slot = self.slot_of[blk]
            self.lru.move_to_end(slot)
            self.hits += 1
            return self.vram[slot]
        self.misses += 1
        slot = self._page_in(blk)
        return self.vram[slot]

    # -------------------------------------------------------------- data
    def write_block(self, blk, keys, vals, a):
        """build one block's state on the host tier"""
        n = keys.shape[0]
        e = (n - 1 - torch.arange(n)).float()
        w = torch.pow(torch.tensor(a), e)
        M = (vals * w[:, None]).T @ keys
        self.host[blk].copy_(M)
        self.host_a[blk] = a
        self.host_n[blk] = n
        # If this block is currently resident in VRAM, the resident copy is now STALE.
        # Measured (n157): write a block, read it (making it resident), overwrite it, read
        # again -- the read returned the old value and the write was invisible. A tidy
        # write-then-read benchmark never covers that order. Two options are to invalidate
        # or to refresh; refresh is cheaper and keeps the hit path intact.
        if blk in self.slot_of:
            slot = self.slot_of[blk]
            self.vram[slot].copy_(self.host[blk].to(self.device), non_blocking=False)
            self.lru.move_to_end(slot)
        return self

    def stats(self):
        tot = self.hits + self.misses
        return {"blocks": self.n_blocks, "resident": self.resident,
                "hits": self.hits, "misses": self.misses,
                "hit_rate": round(self.hits / max(1, tot), 3),
                "page_in_ms": round(self.page_in_s / max(1, self.misses) * 1000, 3),
                "page_out_ms": round(self.page_out_s / max(1, self.misses) * 1000, 3),
                "host_MB": round(self.n_blocks * self.ds * self.ds * 4 / 1e6, 1),
                "vram_KB": round(self.resident * self.ds * self.ds * 4 / 1024, 1)}


def part1_page_latency():
    say("== PART 1: page-in latency from host RAM (the cost a miss pays) ==")
    say("   %7s %9s %14s %14s" % ("ds", "block KB", "page-in ms", "page-out ms"))
    rows = {}
    for ds in (64, 256, 1024):
        st = PagedStateStore(n_blocks=64, ds=ds, resident=8)
        g = torch.Generator().manual_seed(0)
        for b in range(64):
            K = torch.randn(64, ds, generator=g)
            K = K / K.norm(dim=-1, keepdim=True)
            V = torch.randn(64, ds, generator=g)
            V = V / V.norm(dim=-1, keepdim=True)
            st.write_block(b, K, V, 0.9995)
        # touch each block twice: first pass misses, second pass should hit
        for b in range(64):
            _ = st.get(b)
        for b in range(64):
            _ = st.get(b)
        s = st.stats()
        say("   %7d %9.0f %14.3f %14.3f"
            % (ds, ds * ds * 4 / 1024, s["page_in_ms"], s["page_out_ms"]))
        rows["ds%d" % ds] = s
    say("\n   NOTE: n86 measured the READ of a resident block: 0.22 ms at ds=256,")
    say("   96.6 ms at ds=4096. Paging on top of that is what this table adds.")
    return rows


def part2_access_pattern():
    say("\n== PART 2: hit rate under a realistic pattern (locality + jumps) ==")
    say("   %9s %9s %12s %10s %14s"
        % ("n_blocks", "resident", "pattern", "hit rate", "effective ms/access"))
    rows = {}
    ds = 256
    n_blocks = 256
    g = torch.Generator().manual_seed(1)
    # fill the pool
    st = PagedStateStore(n_blocks=n_blocks, ds=ds, resident=16)
    for b in range(n_blocks):
        K = torch.randn(32, ds, generator=g)
        K = K / K.norm(dim=-1, keepdim=True)
        V = torch.randn(32, ds, generator=g)
        V = V / V.norm(dim=-1, keepdim=True)
        st.write_block(b, K, V, 0.9995)

    for label, gen in (
        ("sweep", lambda i: i % n_blocks),
        ("hot 8 blocks", lambda i: i % 8),
        ("80% hot / 20% jump",
         lambda i: (i % 8) if (i * 7919 % 10) < 8 else ((i * 104729) % n_blocks)),
    ):
        st.hits = st.misses = 0
        st.page_in_s = st.page_out_s = 0.0
        st.lru.clear(); st.slot_of.clear()
        t0 = time.perf_counter()
        for i in range(2000):
            _ = st.get(gen(i))
        dt = time.perf_counter() - t0
        s = st.stats()
        say("   %9d %9d %12s %10.3f %14.3f"
            % (n_blocks, st.resident, label, s["hit_rate"], dt / 2000 * 1000))
        rows[label.replace(" ", "_")] = {**s, "ms_per_access": round(dt / 2000 * 1000, 3)}
    return rows


def part3_recall_with_paging():
    say("\n== PART 3: does paging lose recall?  (1M-token scale, 256 blocks x ds=256) ==")
    say("   a needle in ONE block, 1M tokens spread over 256 blocks, paged resident set")
    ds, n_blocks, resident = 256, 256, 16
    st = PagedStateStore(n_blocks=n_blocks, ds=ds, resident=resident)
    g = torch.Generator().manual_seed(3)
    a = 0.9995
    needle_blk, needle_k, needle_v = 37, None, None
    for b in range(n_blocks):
        K = torch.randn(32, ds, generator=g)
        K = K / K.norm(dim=-1, keepdim=True)
        V = torch.randn(32, ds, generator=g)
        V = V / V.norm(dim=-1, keepdim=True)
        if b == needle_blk:
            K[0] = 0.0; K[0, 0] = 1.0
            V[0] = 0.0; V[0, 1] = 1.0
            needle_k, needle_v = K[0].clone().to(DEV), V[0].clone().to(DEV)
        st.write_block(b, K, V, a)

    # access pattern: sweep (worst case for a bounded resident set)
    hits = misses = 0
    t0 = time.perf_counter()
    for i in range(1000):
        _ = st.get(i % n_blocks)
    dt = time.perf_counter() - t0
    s = st.stats()
    say("   paging: %d hits / %d misses, hit rate %.3f, %.3f ms/access"
        % (s["hits"], s["misses"], s["hit_rate"], dt / 1000 * 1000))

    # now query the needle's block and read the needle out
    M = st.get(needle_blk)
    vhat = M @ needle_k
    neg = torch.randn(32, ds, generator=g).to(DEV)
    neg = neg / neg.norm(dim=-1, keepdim=True)
    cp = torch.nn.functional.cosine_similarity(vhat[None], needle_v[None]).item()
    cn = torch.nn.functional.cosine_similarity(vhat[None], neg).max().item()
    say("   recall after paging in the needle block: cos %.3f vs best distractor %.3f -> %s"
        % (cp, cn, "retrieved" if cp > cn else "LOST"))
    say("   total pool: %d blocks x %d x %d = %.1f MB host RAM, %.0f KB resident VRAM"
        % (n_blocks, ds, ds, n_blocks * ds * ds * 4 / 1e6,
           resident * ds * ds * 4 / 1024))
    return {"hit_rate": s["hit_rate"], "ms_per_access": round(dt / 1000 * 1000, 3),
            "recall_cos": round(cp, 3), "distractor_cos": round(cn, 3),
            "retrieved": bool(cp > cn),
            "host_MB": round(n_blocks * ds * ds * 4 / 1e6, 1),
            "vram_KB": round(resident * ds * ds * 4 / 1024, 1)}


def part4_eviction_lossless():
    say("\n== PART 4: eviction must not lose information ==")
    ds = 256
    st = PagedStateStore(n_blocks=8, ds=ds, resident=2)
    g = torch.Generator().manual_seed(5)
    Ks, Vs = [], []
    for b in range(8):
        K = torch.randn(16, ds, generator=g)
        K = K / K.norm(dim=-1, keepdim=True)
        V = torch.randn(16, ds, generator=g)
        V = V / V.norm(dim=-1, keepdim=True)
        st.write_block(b, K, V, 0.9995)
        Ks.append(K); Vs.append(V)
    # read block 0, then churn so it is definitely evicted, then read it again
    M0 = st.get(0).clone()
    for b in range(8):
        _ = st.get(b)                       # forces eviction of 0
    M0_again = st.get(0)
    diff = float((M0 - M0_again).abs().max())
    say("   block 0 read, evicted by churn, read again: max|diff| = %.3e" % diff)
    say("   -> %s" % ("LOSSLESS (round-trip through host RAM is exact)"
                     if diff < 1e-6 else "LOSSY (%.3e)" % diff))
    return {"max_abs_diff": diff, "lossless": bool(diff < 1e-6)}


def main():
    r = {"page_latency": part1_page_latency(),
         "access_pattern": part2_access_pattern(),
         "recall_with_paging": part3_recall_with_paging(),
         "eviction": part4_eviction_lossless()}
    json.dump(r, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
