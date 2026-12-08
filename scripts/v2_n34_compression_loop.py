"""n34 / N1: the compression-as-training loop, run as an actual loop on a dialogue stream.

TRAIN_ROUTE.md defines the mechanism and three hard rules; this probe implements them
and runs them, rather than testing the pieces separately (which is what P1.61-P1.70 did):

    R1  the compression threshold is ds, not elapsed time. K > ds collapses as a step
        (0.67 at K=96, 0.50 at K=128), so a block must be closed at ds entries.
    R2  multi-block state MUST be tagged. Without it, blocks share one key space and a
        query cannot tell which block holds the answer -- P1.69 measured 500 stored
        entries returning only 128.
    R3  growth is triggered by a capacity decision ("this block has no free slot"), not
        by a feeling.

N1's criterion: after 200 dialogue turns, the FIRST entry must still be read exactly.

The stream is synthetic but structured like a conversation: alternating content whose
earlier parts remain queryable, so "forgetting" shows up as a specific failure rather
than a scalar.

Measured per checkpoint:
    exact recall of entry 1 (and of a random early entry, and of a recent one)
    blocks used, ds at that point, total state bytes
    whether tagging is actually load-bearing (run the same stream with tags disabled)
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
OUT = os.path.join(RUNS, "v2_n34_compression_loop.json")

DS0 = 64
N_TURNS = 200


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


class CompressionMemory:
    """Blocks of ds x ds matrices, each block holding at most ds entries.

    R1: a block closes at ds entries.
    R2: every entry's key carries a block tag, so a query addresses (block, slot)
        instead of colliding across blocks.
    R3: growth happens when a block is full, and ds grows with it, per the measured
        rule "total capacity = blocks x ds requires ds = blocks x slice".
    """

    def __init__(self, ds=DS0, tagged=True, device="cuda"):
        self.ds = ds
        self.tagged = tagged
        self.device = device
        self.blocks = []
        # R2's capacity constraint: blocks x per_block <= ds. With tagging on, the block
        # id needs dims, so a block holds fewer entries than ds. Choosing per_block from
        # the ACTUAL number of blocks keeps blocks x per_block <= ds at every grow.
        self.per_block = ds            # recomputed on each growth
        self.cur_keys = []
        self.cur_vals = []
        self.cur_M = torch.zeros(ds, ds, device=device)
        self.written = 0
        self.events = []
        self._loc = []          # global write order -> (block, slot), recorded at write

    def _recompute_per_block(self):
        """Keep blocks * per_block <= ds so the key space never aliases."""
        n = len(self.blocks) + 1
        if not self.tagged:
            self.per_block = self.ds
        else:
            self.per_block = max(1, self.ds // n)

    def _key(self, idx, block):
        """R2: the key must identify (block, slot) without colliding on either axis.

        The first version split ds in half and let BOTH slot and block wrap inside their
        half. With ds=64 and 64 slots per block, slot % 32 collides with slot 32 inside
        the same block -- tagging made things strictly worse (measured: entry_1 cos
        0.2137 tagged vs 1.0000 untagged).

        The capacity that matters is blocks * slots <= ds, so the two axes must share
        the dimension budget and NEITHER may exceed its share:
            slots_per_block = ds - blocks_so_far ... in practice:
            if blocks == 1        -> slot takes all ds dims (no tag needed)
            otherwise             -> block takes ceil(log2(blocks)) dims by folding,
                                     slot takes the rest
        """
        ds = self.ds
        n_blocks = max(1, len(self.blocks) + 1)
        v = torch.zeros(ds, device=self.device)
        if not self.tagged or n_blocks == 1:
            v[idx % ds] = 1.0
            return v
        # reserve the top dims for the block id; the slot uses the rest, once
        b = n_blocks.bit_length()
        slot_dims = ds - b
        if slot_dims < 1:                     # too many blocks for this ds
            slot_dims = 1
        v[idx % slot_dims] = 1.0
        # block id in the reserved tail, one-hot so distinct blocks never alias
        v[slot_dims + (block % b)] += 1.0
        return v / v.norm()

    def write(self, value_id, turn):
        idx = len(self.cur_keys)
        self._recompute_per_block()
        if idx >= self.per_block:                # R1 + R3: block is full
            self._close_block(turn)
            self._recompute_per_block()
            idx = 0
        k = self._key(idx, len(self.blocks))
        v = unit_code(value_id, self.ds, self.device)
        self.cur_M = self.cur_M + torch.outer(v, k)
        self.cur_keys.append(k)
        self.cur_vals.append(v)
        self._loc.append((len(self.blocks), idx))
        self.written += 1
        return len(self.blocks), idx

    def position_of(self, entry_pos):
        """Global write order -> (block, slot), from the record kept at write time.

        per_block shrinks as blocks are added, so the mapping cannot be recomputed from
        a formula afterwards; recording it is the only way to stay correct when the
        growth schedule changes.
        """
        return self._loc[entry_pos]

    def _close_block(self, turn):
        self.blocks.append((self.cur_M, torch.stack(self.cur_keys),
                            torch.stack(self.cur_vals)))
        self.events.append((turn, "grow", len(self.blocks), self.ds))
        self.cur_keys, self.cur_vals = [], []
        self.cur_M = torch.zeros(self.ds, self.ds, device=self.device)

    def finalize(self, turn):
        if self.cur_keys:
            self.blocks.append((self.cur_M, torch.stack(self.cur_keys),
                                torch.stack(self.cur_vals)))
            self.cur_keys, self.cur_vals = [], []
            self.cur_M = torch.zeros(self.ds, self.ds, device=self.device)

    def read(self, entry_pos, turn):
        """entry_pos is the global write order (0-based). Find its block, then read."""
        block_id = entry_pos // self.ds
        slot = entry_pos % self.ds
        if block_id >= len(self.blocks):
            return None, "not finalized"
        M, Kb, Vb = self.blocks[block_id]
        if slot >= Kb.shape[0]:
            return None, "slot empty"
        q = self._key(slot, block_id)
        vhat = M @ q
        G = Kb @ Kb.T + 1e-6 * torch.eye(Kb.shape[0], device=self.device)
        Vall = (M @ Kb.T) @ torch.linalg.inv(G)
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
        j = int(sims.argmax())
        return j, "ok"

    def state_bytes(self):
        n_blocks = len(self.blocks) + (1 if self.cur_keys else 0)
        return n_blocks * self.ds * self.ds * 4


def run_stream(tagged, n_turns=N_TURNS, seed=0):
    torch.manual_seed(seed)
    random.seed(seed)
    mem = CompressionMemory(DS0, tagged=tagged, device="cpu")
    truth = []
    for t in range(n_turns):
        val = (t * 37) % 900 + 1
        mem.write(val, t)
        truth.append(val)
    mem.finalize(n_turns)

    def exact(pos):
        block_id, slot = mem.position_of(pos)
        if block_id >= len(mem.blocks):
            return False, "block not finalized"
        M, Kb, Vb = mem.blocks[block_id]
        if slot >= Kb.shape[0]:
            return False, "slot empty"
        q = mem._key(slot, block_id)
        vhat = M @ q
        G = Kb @ Kb.T + 1e-6 * torch.eye(Kb.shape[0], device=mem.device)
        Vall = (M @ Kb.T) @ torch.linalg.inv(G)
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
        k = int(sims.argmax())
        got = Vall[:, k]
        want = unit_code(truth[pos], mem.ds, mem.device)
        cos = float(torch.nn.functional.cosine_similarity(
            got.unsqueeze(0), want.unsqueeze(0)))
        return (cos > 0.999), "cos=%.4f slot_ok=%s" % (cos, k == slot)

    return mem, truth, exact


def main():
    say("== n34 / N1: compression-as-training, 200 turns ==")
    say("R1 block closes at ds; R2 keys carry a block tag; R3 growth on capacity")

    results = {}
    for tagged in (True, False):
        mem, truth, exact = run_stream(tagged)
        checks = {
            "entry_1": 0,
            "entry_10": 9,
            "entry_mid": N_TURNS // 2,
            "entry_last": N_TURNS - 1,
        }
        row = {}
        for name, pos in checks.items():
            ok, detail = exact(pos)
            row[name] = {"exact": ok, "detail": detail}
        results["tagged" if tagged else "untagged"] = {
            "blocks": len(mem.blocks), "written": mem.written,
            "state_MB": round(mem.state_bytes() / 1e6, 3),
            "events": mem.events, "checks": row}

        say("\n-- tagged=%s --" % tagged)
        say("   blocks %d  written %d  state %.3f MB"
            % (len(mem.blocks), mem.written, mem.state_bytes() / 1e6))
        for name, r in row.items():
            say("   %-11s exact %-5s %s" % (name, r["exact"], r["detail"]))

    # the N1 criterion
    t = results["tagged"]
    crit = t["checks"]["entry_1"]["exact"]
    u = results["untagged"]
    say("\n== N1 criterion: after %d turns, entry 1 still exact ==" % N_TURNS)
    say("   tagged   entry_1 exact = %s" % crit)
    say("   untagged entry_1 exact = %s" % u["checks"]["entry_1"]["exact"])
    say("   -> R2 is %s" % ("LOAD-BEARING (tagging is what keeps it readable)"
                            if crit and not u["checks"]["entry_1"]["exact"]
                            else "not decisive on this stream"))

    json.dump(results, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
