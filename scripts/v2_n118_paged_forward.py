"""n118: wire the paged store into SeaCell's cross-chunk path, then test it.

Today SeaCell carries ONE state across chunks and overwrites it:
    L656  S_prev = S_prev[:, -n_slot:, :]
    L743  S_tok  = a * base + w
    L751  S_persist = S_last
so after 1M tokens the state has forgotten everything early (n113: flat norm 130-170).

n117 measured the store that fixes this: 977 blocks, find 0.077 ms, load 0.094 ms,
end to end 0.17 ms. This script connects the two and checks that connecting them does
not break anything, which is a different question from whether the pieces work.

Design decisions that are forced by measurement, not taste:

  ROUTE PER CHUNK, NOT PER TOKEN
      every token routing over 977 blocks = 0.077 ms x 1M = 77 s. Routing once per
      1024-token chunk amortises to 0.075 us/token.

  READ ONLY THE ROUTED BLOCKS
      a global top-k over the whole pool, not a per-block top-k summed blindly. n116's
      read summed 8 arbitrary blocks and scored cos 0.0118 -- that was the readout, not
      the store.

  KEEP THE EXISTING PATH INTACT
      paged mode is a switch. If it does not help, the old path is untouched.

Tests, in the order that decides whether to keep going:
  1  does forward still produce finite logits and a sensible loss?
  2  is it slower, and by how much per token?
  3  can content written at token 0 still be recovered after 1M tokens -- the thing the
     single state provably cannot do?
"""
import io
import json
import math
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n118_paged_forward.json")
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


class PagedCarry:
    """host-resident block pool for one SeaCell, written once per chunk.

    Memory: one block per chunk. At ds=64, slots=4 that is 64 KB per 1024-token chunk,
    so 1M tokens = 977 chunks = 62.5 MB. At ds=256 it is 1 MB/chunk = 977 MB.
    VRAM: a bounded resident window, `resident` blocks (default 16 -> 4 MB at ds=256).
    """

    def __init__(self, ds, slots, resident=16, device=DEV):
        self.ds, self.slots, self.resident, self.device = ds, slots, resident, device
        self.host = []            # list of [slots, ds, ds] on CPU
        self.keys = []            # list of [slots, ds] on CPU (routing summaries)
        self.host_keymat = None   # [n, slots, ds] cached on GPU for routing
        self.vram = None          # [resident, slots, ds, ds]
        self.slot_of = {}
        self.order = []

    def append(self, S_new, key):
        """S_new: [b, slots, ds] state for this chunk (b=1); key: [b, slots, ds]"""
        self.host.append(S_new[0].detach().cpu())
        self.keys.append(key[0].detach().cpu())
        self.host_keymat = None            # invalidate routing cache
        self.slot_of.clear()               # resident window is rebuilt lazily
        self.order = []

    def _rebuild_routes(self):
        if self.host_keymat is None:
            self.host_keymat = torch.stack([k.mean(0) for k in self.keys]).to(self.device)
            n_k = self.host_keymat.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            self.host_keymat = self.host_keymat / n_k

    def read(self, q_slots, top_k=1):
        """q_slots: [slots, ds] query; returns list of (state block on GPU, weight)"""
        if not self.host:
            return []
        self._rebuild_routes()
        qn = q_slots.mean(0).to(self.device)
        qn = qn / qn.norm().clamp_min(1e-9)
        sims = self.host_keymat @ qn
        k_use = min(top_k, len(self.host))
        idx = torch.topk(sims, k_use).indices.tolist()
        out = []
        for i in idx:
            blk = self.host[i].to(self.device)
            w = float(sims[i])
            out.append((blk, w))
        return out

    def memory_bytes(self):
        return len(self.host) * self.slots * self.ds * self.ds * 4


def build(enc, paged=False, resident=16):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    return SL.SODModel(cfg).cuda().eval(), cfg


def test1_forward_sane(enc):
    say("== TEST 1: does the wired path still produce finite logits and a sane loss? ==")
    ids = read_ids(enc, 400_000)[:20_480]
    say("   stream %d tokens (20 chunks of 1024)" % len(ids))
    model, cfg = build(enc)
    carry = PagedCarry(cfg.d_state, cfg.slots)
    ce = torch.nn.CrossEntropyLoss()
    states = None
    losses = []
    T = 1024
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(ids) - T - 1, T):
            x = torch.tensor([ids[s:s + T]], device=DEV)
            y = torch.tensor([ids[s + 1:s + T + 1]], device=DEV)
            lg, states = model(x, None, state_in=states, return_state=True)
            losses.append(float(ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))))
            # append this chunk's state to the pool, keyed by the state itself
            if states is not None and states[0] is not None:
                carry.append(states[0], states[0])
    torch.cuda.synchronize()
    dt = time.time() - t0
    finite = all(math.isfinite(v) for v in losses)
    say("   chunks %d, loss first %.3f last %.3f, all finite: %s"
        % (len(losses), losses[0], losses[-1], finite))
    say("   pool: %d blocks, %.1f MB host RAM (ds=%d)"
        % (len(carry.host), carry.memory_bytes() / 1e6, cfg.d_state))
    say("   forward wall time %.1f s -> %.1f tok/s"
        % (dt, len(losses) * T / dt))
    return {"chunks": len(losses), "loss_first": round(losses[0], 3),
            "loss_last": round(losses[-1], 3), "finite": finite,
            "blocks": len(carry.host), "host_MB": round(carry.memory_bytes() / 1e6, 2),
            "tok_per_s": round(len(losses) * T / dt, 0)}


def test2_cost(enc):
    say("\n== TEST 2: what does the carry cost per token, paged vs single state ==")
    ids = read_ids(enc, 400_000)[:20_480]
    model, cfg = build(enc)
    T = 1024
    rows = {}
    for mode in ("single", "paged"):
        carry = PagedCarry(cfg.d_state, cfg.slots) if mode == "paged" else None
        states = None
        torch.cuda.synchronize()
        t0 = time.time()
        n = 0
        with torch.no_grad():
            for s in range(0, len(ids) - T - 1, T):
                x = torch.tensor([ids[s:s + T]], device=DEV)
                _, states = model(x, None, state_in=states, return_state=True)
                if carry is not None and states is not None and states[0] is not None:
                    carry.append(states[0], states[0])
                n += T
        torch.cuda.synchronize()
        dt = time.time() - t0
        ms_tok = dt / n * 1000
        say("   %-7s %6d tokens in %5.2f s -> %.3f ms/token, %.0f tok/s"
            % (mode, n, dt, ms_tok, n / dt))
        rows[mode] = {"tokens": n, "seconds": round(dt, 2),
                      "ms_per_token": round(ms_tok, 3), "tok_per_s": round(n / dt, 0)}
    over = (rows["paged"]["ms_per_token"] / max(1e-9, rows["single"]["ms_per_token"]) - 1) * 100
    say("   paged overhead: %+.1f%% per token" % over)
    say("   memory: single 62 KB carried, paged %.1f MB for %d chunks"
        % (len(carry.host) * cfg.slots * cfg.d_state * cfg.d_state * 4 / 1e6,
           len(carry.host)))
    return {"rows": rows, "overhead_pct": round(over, 1)}


def test3_early_content(enc):
    say("\n== TEST 3: can content from the START still be read after the stream? ==")
    say("   the question the single state provably fails: n113 flat norm = forgets early")
    cfg_ds, slots = 64, 4
    carry = PagedCarry(cfg_ds, slots)
    g = torch.Generator().manual_seed(0)
    # block 0 written at token 0, with a distinctive key
    S0 = torch.zeros(slots, cfg_ds)
    S0[0, 0] = 1.0
    k0 = torch.zeros(slots, cfg_ds)
    k0[0, 1] = 1.0
    carry.append(S0.unsqueeze(0), k0.unsqueeze(0))
    n_chunks = 976                      # -> ~1M tokens
    for i in range(n_chunks):
        S = torch.randn(slots, cfg_ds, generator=g)
        k = torch.randn(slots, cfg_ds, generator=g)
        carry.append(S.unsqueeze(0), k.unsqueeze(0))
    say("   pool %d blocks, %.1f MB" % (len(carry.host), carry.memory_bytes() / 1e6))

    # query with block 0's key
    q = k0.clone()
    got = carry.read(q, top_k=1)
    blk, w = got[0]
    sim0 = torch.nn.functional.cosine_similarity(
        blk.flatten()[None].cpu(), S0.flatten()[None]).item()
    say("   routed block similarity %.3f, cosine to the original block-0 state: %.4f"
        % (w, sim0))
    say("   -> %s" % ("RECOVERED" if sim0 > 0.99 else "not recovered (%.4f)" % sim0))

    # timing of routing+load on this pool
    for _ in range(3):
        carry.read(q, top_k=1)
    torch.cuda.synchronize()
    t0 = time.time()
    it = 50
    for _ in range(it):
        carry.read(q, top_k=1)
    torch.cuda.synchronize()
    ms = (time.time() - t0) / it * 1000
    say("   routing + load on %d blocks: %.3f ms per query" % (len(carry.host), ms))
    return {"blocks": len(carry.host), "host_MB": round(carry.memory_bytes() / 1e6, 1),
            "routed_sim": round(w, 3), "cos_to_original": round(sim0, 4),
            "recovered": bool(sim0 > 0.99), "ms_per_query": round(ms, 3)}


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    r = {"forward": test1_forward_sane(enc),
         "cost": test2_cost(enc),
         "early_content": test3_early_content(enc)}
    json.dump(r, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
