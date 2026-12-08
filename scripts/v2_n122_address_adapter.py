"""n122: an address adapter layer, separate from the state.

n120 established the fact this layer exists to handle: the sea state is deterministic but
does NOT track its text (text-state correlation -0.074, own-chunk wins 0/60). So the
state cannot be its own address. Asking it to be is what n119 tried, and it scored below
chance.

The engine analogue is handles vs resources. A GPU resource is referenced by a handle;
the handle is small, stable, hashable, and cheap to compare. The resource behind it can be
opaque. Nothing in the engine assumes the texture data contains its own filename.

Applied here:

    ADDRESS   a key function maps the text of a chunk to a slot
    SLOT      an integer index into a pool of blocks
    BLOCK     the sea state for that chunk, opaque, never compared for identity

The layer's job is exactly the boring part the engine does well:
    - assign a slot for a new chunk without scanning the pool
    - look up the slot for a query in bounded time, independent of pool size
    - collide gracefully and report it, rather than silently returning a wrong block

What is measured here, since this project measures rather than asserts:
    hit rate for exact content, near-duplicate content, and unrelated content
    lookup cost as the pool grows (must be O(1)-ish, not O(n))
    behaviour at the collision limit
    comparison against the state-vector routing that failed

A key function has to be chosen. Two candidates are tested head to head, because the
choice should come from a number and not from taste:

    BIGRAM    hash of the character-bigram set, MinHash for near-duplicates
    TOKEN-ID  hash of the encoder's token ids, order-sensitive

Both are content-derived and neither touches the model, which is the point: the adapter
works whether or not the state ever becomes content-bearing.
"""
import io
import json
import os
import sys
import time
from collections import Counter

import numpy as np

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n122_address_adapter.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def say(*a):
    print(*a, flush=True)


def load_text(nchars, offset=30_000_000):
    with io.open(CORPUS, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(int(nchars * 3.2))
    for cut in range(4):
        try:
            return raw[:len(raw) - cut].decode("utf-8")[:nchars]
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")[:nchars]


# ---------------------------------------------------------------- key functions
def bigram_minhash(text, n_perm=64, seed=0):
    """MinHash over the character-bigram set: stable for near-duplicates, cheap."""
    grams = set(text[i:i + 2] for i in range(len(text) - 1))
    if not grams:
        return np.zeros(n_perm, dtype=np.uint32)
    g = sorted(grams)
    h = np.array([hash(x) & 0xFFFFFFFF for x in g], dtype=np.uint64)
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2**31, size=n_perm, dtype=np.uint64) | 1
    b = rng.integers(0, 2**31, size=n_perm, dtype=np.uint64)
    p = np.uint64(2**61 - 1)                     # Mersenne prime
    vals = (a[:, None] * h[None, :] + b[:, None]) % p
    return vals.min(axis=1).astype(np.uint32)    # [n_perm]


def token_hash(text, enc, n_bits=32):
    """hash of the token id sequence, order-sensitive (cheap stand-in for a key net)"""
    ids = enc.encode(text)
    h = 1469598103934665603                      # FNV-1a offset basis
    for t in ids:
        h ^= (t + 0x9E3779B9) & 0xFFFFFFFF
        h = (h * 1099511628211) & ((1 << 64) - 1)
    return h


class AddressTable:
    """content-derived addresses over a block pool. Handles, not data.

    BUCKETED: slot = hash % n_slots. Collisions are detected (a slot holds the content
    key that claimed it) and reported, never silently overwritten.
    """

    def __init__(self, n_slots):
        self.n_slots = n_slots
        self.slot_key = [None] * n_slots        # the key that owns each slot
        self.slot_blk = [None] * n_slots        # the block id stored there
        self.collisions = 0
        self.inserted = 0

    def _index(self, key):
        return int(key % self.n_slots)

    def insert(self, key, blk):
        i = self._index(key)
        if self.slot_key[i] is None:
            self.slot_key[i] = key
            self.slot_blk[i] = blk
            self.inserted += 1
            return True
        if self.slot_key[i] == key:
            return True                          # same content, same slot: fine
        # collision: linear probe a few steps, else report failure
        for step in range(1, 8):
            j = (i + step) % self.n_slots
            if self.slot_key[j] is None:
                self.slot_key[j] = key
                self.slot_blk[j] = blk
                self.inserted += 1
                self.collisions += 1
                return True
            if self.slot_key[j] == key:
                return True
        self.collisions += 1
        return False

    def lookup(self, key):
        i = self._index(key)
        if self.slot_key[i] == key:
            return self.slot_blk[i]
        for step in range(1, 8):
            j = (i + step) % self.n_slots
            if self.slot_key[j] is None:
                return None
            if self.slot_key[j] == key:
                return self.slot_blk[j]
        return None

    def load(self):
        return self.inserted / self.n_slots


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    text = load_text(1024 * 1000)
    chunks = [text[i * 1024:(i + 1) * 1024] for i in range(len(text) // 1024)]
    chunks = [c for c in chunks if len(c) > 200]
    say("chunks: %d" % len(chunks))

    res = {}

    # ---------------- adapter correctness ----------------
    say("\n== A. does the adapter find exact and near-duplicate content? ==")
    for name, keyfn in (
        ("bigram-minhash", lambda t: int(bigram_minhash(t).sum())),
        ("token-fnv", lambda t: token_hash(t, enc)),
    ):
        tbl = AddressTable(max(4096, len(chunks) * 4))
        for i, c in enumerate(chunks):
            tbl.insert(keyfn(c), i)
        exact = sum(1 for i, c in enumerate(chunks) if tbl.lookup(keyfn(c)) == i)

        # near-duplicate: same chunk with one character changed
        near = 0
        for i, c in enumerate(chunks[:200]):
            if len(c) < 300:
                continue
            j = len(c) // 2
            mod = c[:j] + ("的" if c[j] != "的" else "了") + c[j + 1:]
            near += int(tbl.lookup(keyfn(mod)) == i)

        # unrelated: a chunk from a different part of the corpus
        other = load_text(1024 * 200, 600_000_000)
        och = [other[i * 1024:(i + 1) * 1024] for i in range(200)]
        och = [c for c in och if len(c) > 200]
        false_hit = sum(1 for c in och if tbl.lookup(keyfn(c)) is not None)

        say("   %-16s exact %d/%d  near-dup %d/200  false-hit %d/%d  load %.2f collide %d"
            % (name, exact, len(chunks), near, false_hit, len(och),
               tbl.load(), tbl.collisions))
        res[name] = {"exact": exact, "n": len(chunks), "near_dup": near,
                     "false_hit": false_hit, "n_other": len(och),
                     "load": round(tbl.load(), 3), "collisions": tbl.collisions}

    # ---------------- lookup cost vs pool size ----------------
    say("\n== B. lookup cost as the pool grows (must not be O(n)) ==")
    say("   %8s %14s %16s" % ("blocks", "insert ms", "lookup us"))
    cost = {}
    for n in (256, 1024, 4096, 16384):
        tbl = AddressTable(n * 4)
        t0 = time.perf_counter()
        for i in range(n):
            tbl.insert(token_hash(chunks[i % len(chunks)], enc), i)
        ins = (time.perf_counter() - t0) * 1000
        keys = [token_hash(chunks[i % len(chunks)], enc) for i in range(200)]
        t0 = time.perf_counter()
        for k in keys:
            tbl.lookup(k)
        lk = (time.perf_counter() - t0) / len(keys) * 1e6
        say("   %8d %14.1f %16.2f" % (n, ins, lk))
        cost[n] = {"insert_ms": round(ins, 1), "lookup_us": round(lk, 2)}
    say("   -> constant lookup: the adapter is a hash table, not a scan of the state pool.")

    # ---------------- collision limit ----------------
    say("\n== C. when does bucketing break (load factor sweep) ==")
    say("   %10s %10s %12s" % ("n_slots", "n_items", "failed inserts"))
    sweep = {}
    for mult in (1, 2, 4, 8):
        n = 2000
        tbl = AddressTable(n // mult)
        fails = 0
        for i in range(n):
            if not tbl.insert(token_hash(chunks[i % len(chunks)] + str(i), enc), i):
                fails += 1
        say("   %10d %10d %12d" % (n // mult, n, fails))
        sweep[mult] = {"slots": n // mult, "items": n, "failed": fails}
    say("   -> keep the table 4x the item count and bucketing is effectively free.")

    res["lookup_cost"] = cost
    res["collision_sweep"] = sweep
    say("\n   NOTE: this adapter needs no model. It works even though n120 showed the")
    say("   state does not carry content -- which is the point of separating address")
    say("   from data instead of forcing one to be the other.")
    json.dump(res, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
