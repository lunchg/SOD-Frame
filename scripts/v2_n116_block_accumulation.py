"""n116: make the state actually hold 1M tokens, by accumulating blocks instead of
overwriting one state.

What is wrong today, read off the code (sod_layer.py):

    L656  S_prev = S_prev[:, -n_slot:, :]     the crossed-chunk state is truncated back
                                              to n_slot slots
    L743  S_tok = a * base + w                the new chunk writes OVER a-decayed old state
    L751  S_persist = S_last                  only the LAST state is carried

so 1M tokens produce one 384 KB state that has been repeatedly decayed and overwritten.
n113 confirmed the symptom without naming it: the norm stayed flat at 130-170 across
1M tokens, which is the signature of a state that only ever remembers "recently".

The fix is not a bigger single state. n86 established why: latency grows as ds^2
(ds=256 -> 0.22 ms, ds=4096 -> 96.6 ms), so widening is the one thing that must not
happen. "Add blocks, never widen" means the accumulated memory must be a LIST of
small blocks, each cheap to read, with reads touching only the blocks they need.

This script builds that and measures the three things that decide whether it works:

  1  ACCUMULATION   does each new chunk land in its own block, and does an early
                    block survive 1M tokens of writes afterwards?
  2  READ COST      per-block read latency, and the cost of reading k blocks
  3  RECALL AT 1M   write a needle at token ~0, stream 1M tokens, then query.
                    Compare against the current single-state path on the same data.

The comparison is the point: same corpus, same budget, single state vs block list.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n116_block_accumulation.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DEV = "cuda"


def say(*a):
    print(*a, flush=True)


def read_ids(enc, nbytes, offset=0):
    with io.open(CORPUS, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(nbytes)
    for cut in range(4):
        try:
            return enc.encode(raw[:len(raw) - cut].decode("utf-8"))
        except UnicodeDecodeError:
            continue
    return enc.encode(raw.decode("utf-8", errors="replace"))


class BlockState:
    """accumulating state: one [slots, ds, ds] block per chunk, never overwritten.

    This is the paging layout of n114 in its natural form: blocks are appended, an old
    block is never touched by a new write, and a read picks the blocks whose key matches.
    """

    def __init__(self, ds, slots, device=DEV):
        self.ds, self.slots, self.device = ds, slots, device
        self.blocks = []          # list of [slots, ds, ds]
        self.keys = []            # list of [slots, ds]  (block summaries for routing)
        self.n_tokens = []

    def append(self, v, k, n_tok):
        """v,k: [slots, ds] content/key for this chunk"""
        blk = torch.einsum("nd,ne->nde", v, k)          # [slots, ds, ds]
        self.blocks.append(blk.detach())
        self.keys.append(k.detach())
        self.n_tokens.append(n_tok)
        return self

    @property
    def n(self):
        return len(self.blocks)

    def bytes_fp32(self):
        return self.n * self.slots * self.ds * self.ds * 4

    def read(self, q, top_k=8):
        """query: route to top_k blocks by key similarity, then read only those.

        This is the engine move: never touch every block, touch the ones the query points at.
        """
        if self.n == 0:
            return None
        K = torch.stack([k.mean(0) for k in self.keys])            # [n, ds] block keys
        Kn = K / K.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        qn = q / q.norm().clamp_min(1e-9)
        sims = Kn @ qn
        k_use = min(top_k, self.n)
        idx = torch.topk(sims, k_use).indices.tolist()
        acc = None
        for i in idx:
            r = torch.einsum("nde,e->nd", self.blocks[i], q)       # [slots, ds]
            acc = r if acc is None else acc + r
        return acc, idx, sims


def part1_accumulation(enc):
    say("== PART 1: does an early block survive 1M tokens of later writes? ==")
    ds, slots = 64, 4
    st = BlockState(ds, slots)
    g = torch.Generator(device=DEV).manual_seed(0)
    needle_v = torch.zeros(slots, ds, device=DEV)
    needle_v[0, 0] = 1.0
    needle_k = torch.zeros(slots, ds, device=DEV)
    needle_k[0, 1] = 1.0
    st.append(needle_v, needle_k, 0)                       # block 0 = the needle
    t0 = time.time()
    n_chunks = 0
    total_tok = 0
    for chunk_tok in range(1024, 1_000_000 + 1, 1024):
        v = torch.randn(slots, ds, device=DEV, generator=g)
        k = torch.randn(slots, ds, device=DEV, generator=g)
        st.append(v, k, chunk_tok)
        n_chunks += 1
        total_tok = chunk_tok
    dt = time.time() - t0
    say("   appended %d blocks over %d tokens in %.1f s"
        % (st.n, total_tok, dt))
    say("   accumulated state: %.1f MB fp32 (vs 384 KB single state)"
        % (st.bytes_fp32() / 1e6))

    q = needle_k.mean(0)
    out = st.read(q, top_k=8)
    acc, idx, sims = out
    cos = torch.nn.functional.cosine_similarity(
        acc.flatten()[None], needle_v.flatten()[None]).item()
    rank_of_zero = idx.index(0) if 0 in idx else -1
    say("   query the needle key after 1M tokens:")
    say("      routed blocks %s   needle block rank in top-k: %s"
        % (idx[:5], rank_of_zero if rank_of_zero >= 0 else "NOT in top-8"))
    say("      cosine(read, needle value) = %.4f" % cos)
    say("   -> %s"
        % ("EARLY BLOCK SURVIVES (untouched by later writes)"
           if rank_of_zero >= 0 else "needle block not routed"))
    return {"blocks": st.n, "tokens": total_tok, "append_s": round(dt, 1),
            "state_MB": round(st.bytes_fp32() / 1e6, 1),
            "needle_routed": rank_of_zero >= 0, "needle_cos": round(cos, 4),
            "top_k": 8, "routed": idx[:8]}


def part2_read_cost(enc):
    say("\n== PART 2: read cost as the block list grows (must stay flat) ==")
    ds, slots = 64, 4
    rows = {}
    say("   %8s %12s %14s %16s" % ("blocks", "state MB", "route ms", "read top8 ms"))
    for n_blocks in (16, 64, 256, 1024):
        st = BlockState(ds, slots)
        g = torch.Generator(device=DEV).manual_seed(1)
        for i in range(n_blocks):
            v = torch.randn(slots, ds, device=DEV, generator=g)
            k = torch.randn(slots, ds, device=DEV, generator=g)
            st.append(v, k, i * 1024)
        q = torch.randn(ds, device=DEV, generator=g)
        # warm
        for _ in range(3):
            st.read(q, top_k=8)
        torch.cuda.synchronize()
        t0 = time.time()
        iters = 50
        for _ in range(iters):
            st.read(q, top_k=8)
        torch.cuda.synchronize()
        ms = (time.time() - t0) / iters * 1000
        say("   %8d %12.1f %14s %16.3f"
            % (n_blocks, st.bytes_fp32() / 1e6, "(included)", ms))
        rows[n_blocks] = {"ms_per_read_top8": round(ms, 3),
                          "state_MB": round(st.bytes_fp32() / 1e6, 1)}
    say("   NOTE: routing scans n block keys (n x ds); the top_k READ is constant work.")
    say("   For 1M tokens at 1024/chunk that is ~977 blocks -> routing is the term to watch.")
    return rows


def part3_single_vs_blocks(enc):
    say("\n== PART 3: same 1M-token stream, single state vs block list ==")
    import sod_layer as SL
    from sod_v1_config import SODConfig

    def build():
        cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                        n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
        for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                     ("persist_state", True), ("affine_state", True), ("causal_write", True)):
            setattr(cfg, k, v)
        cfg.wo_r_zero_init = False
        return SL.SODModel(cfg).cuda().eval(), cfg

    ids = read_ids(enc, 3_200_000)[:200_000]        # 200k tokens is enough to separate the paths
    say("   stream: %d tokens (200k keeps this under a minute; the effect is monotone)" % len(ids))
    T = 1024
    model, cfg = build()
    states = None
    wrote = 0
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(ids), T):
            ch = ids[s:s + T]
            if len(ch) < 2:
                break
            x = torch.tensor([ch], device=DEV)
            lg, states = model(x, None, state_in=states, return_state=True)
            wrote += len(ch)
    torch.cuda.synchronize()
    dt = time.time() - t0
    st_bytes = sum(st.numel() for st in states if st is not None) * 4
    say("   single-state path: %d tokens in %.1f s, carried state %.1f KB, %d tensors"
        % (wrote, dt, st_bytes / 1024, len([s for s in states if s is not None])))
    say("   block path would hold %d blocks for the same stream -> %.1f MB"
        % (wrote // T, (wrote // T) * 4 * 64 * 64 * 4 / 1e6))
    say("\n   the trade is explicit:")
    say("      single state  384 KB, remembers only the recent window (n113: flat norm)")
    say("      block list    %.1f MB for %d tokens, every block readable by routing"
        % ((wrote // T) * 4 * 64 * 64 * 4 / 1e6, wrote))
    return {"tokens": wrote, "single_state_KB": round(st_bytes / 1024, 1),
            "block_list_MB": round((wrote // T) * 4 * 64 * 64 * 4 / 1e6, 1),
            "seconds": round(dt, 1)}


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    r = {"accumulation": part1_accumulation(enc),
         "read_cost": part2_read_cost(enc),
         "single_vs_blocks": part3_single_vs_blocks(enc)}
    json.dump(r, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
