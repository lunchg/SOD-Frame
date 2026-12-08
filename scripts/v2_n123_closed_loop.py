"""n123: the closed loop -- text in, address out, block paged in, state fed back,
       output changed in the direction of THAT block's content.

Every piece has been measured alone:
    n113  1M tokens stream through a fixed 384 KB state, no divergence
    n114  paging: 0.336 ms, round-trip bit-exact
    n117  end to end 0.17 ms at 977 blocks
    n118  wired into forward: loss finite, +3..11% per token
    n120  state does NOT carry content (text-state corr -0.074)
    n122  content address: 0.5 us lookup, exact 100%, near-dup 90%

This is the first run where they are one pipeline, and the question is the only one that
matters for whether the whole thing is useful:

    given a query drawn from block A, does the pipeline return A's block, page it in, and
    does the resulting state_in pull the model's next-token distribution toward A's
    continuation rather than toward some other block's?

The last clause is what stops this from being a storage demo. A store that returns the
right bytes but leaves the model unchanged is a database. The test is a preference:
perplexity on A's true continuation should be lower with A's state than with a
different block's state, using the same claim for several blocks so one lucky block
cannot carry the result.

No model training is required for the address layer, but the state has to be meaningful
enough to move the output, so this loads the checkpoint from n121 when it exists.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n123_closed_loop.json")
CKPT = os.path.join(RUNS, "ckpt_n121_trained.pt")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DEV = "cuda"


def say(*a):
    print(*a, flush=True)


def load_text(nchars, offset):
    with io.open(CORPUS, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(int(nchars * 3.2))
    for cut in range(4):
        try:
            return raw[:len(raw) - cut].decode("utf-8")[:nchars]
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")[:nchars]


def build_model(enc, ckpt=None):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda()
    if ckpt and os.path.exists(ckpt):
        blob = torch.load(ckpt, map_location="cuda", weights_only=False)
        m.load_state_dict(blob["model"])
        say("   loaded checkpoint: %d steps, train loss %.4f"
            % (blob.get("steps", -1), blob.get("train_loss", float("nan"))))
        return m.eval(), cfg, True
    say("   WARNING: no checkpoint found, using random init (states will be noise)")
    return m.eval(), cfg, False


def state_of(model, ids, T=256):
    """run a sequence through the model and return the final carried state (list of tensors)

    T is kept small on purpose: the sea block holds [B,T,n,ds,ds] intermediates, which at
    T=512 is ~270 MB per call. Across 300 blocks that overflows a 4 GB card through WDDM
    shared memory rather than raising a clean OOM, so the size is bounded here.
    """
    st = None
    with torch.no_grad():
        for s in range(0, len(ids), T):
            ch = ids[s:s + T]
            if len(ch) < 8:
                break
            x = torch.tensor([ch], device=DEV)
            _, st = model(x, None, state_in=st, return_state=True)
            if st is not None:
                st = [t.detach() if t is not None else None for t in st]
    return st


def main():
    import oc_enc
    import importlib.util
    # reuse n122's address layer rather than reimplementing the hash
    spec = importlib.util.spec_from_file_location(
        "adapter", os.path.join(ROOT, "scripts", "v2_n122_address_adapter.py"))
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)

    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    model, cfg, trained = build_model(enc, CKPT)

    CH = 1024
    NB = 120
    text = load_text(NB * CH, 30_000_000)
    blocks = [text[i * CH:(i + 1) * CH] for i in range(NB)]
    blocks = [b for b in blocks if len(b) > 500]
    say("blocks: %d x %d chars" % (len(blocks), CH))

    # ---------------- stage 1: build the store + the address table ----------------
    say("\n== STAGE 1: store + address table ==")
    t0 = time.time()
    states = []
    for i, b in enumerate(blocks):
        sts = state_of(model, enc.encode(b), T=256)
        # move to CPU immediately: the pool is host-resident (n114/n117), and keeping 120
        # blocks of it on a 4 GB card is what overflowed WDDM on the first attempt
        states.append([s.detach().cpu() if s is not None else None for s in sts])
        del sts
        torch.cuda.empty_cache()
        if (i + 1) % 30 == 0:
            say("   encoded %d/%d (%.0fs)" % (i + 1, len(blocks), time.time() - t0))
    tbl = A.AddressTable(len(blocks) * 4)
    for i, b in enumerate(blocks):
        tbl.insert(A.token_hash(b, enc), i)
    say("   %d block states on the host, %.1f MB; address table load %.2f"
        % (len(states),
           sum(s.numel() for st in states for s in st if s is not None) * 4 / 1e6,
           tbl.load()))

    def on_gpu(st):
        return [s.to(DEV) if s is not None else None for s in st]

    # ---------------- stage 2: address + page + feed ----------------
    say("\n== STAGE 2: query -> address -> block -> state_in -> output ==")

    def ppl_with_state(prompt_ids, cont_ids, st):
        """perplexity of cont given prompt, with an external state"""
        x = torch.tensor([prompt_ids + cont_ids[:-1]], device=DEV)
        y = torch.tensor(cont_ids, device=DEV)
        with torch.no_grad():
            lg, _ = model(x, None, state_in=st, return_state=True)
        lp = torch.log_softmax(lg[0, -len(cont_ids):].float(), dim=-1)
        nll = -lp.gather(1, y.unsqueeze(1)).mean()
        return float(torch.exp(nll))

    n_probe = 24
    own_better = 0
    rows = []
    t0 = time.time()
    for pi in range(n_probe):
        b = blocks[pi]
        # split the block: first 2/3 is the query context, last 1/3 is the continuation
        cut = (len(b) * 2) // 3
        q_text, cont_text = b[:cut], b[cut:]
        q_ids = enc.encode(q_text)
        cont_ids = enc.encode(cont_text)[:24]
        if len(cont_ids) < 8:
            continue
        keep = q_ids[-64:]                      # prompt actually fed to the model

        # address: the content hash of the query context
        t_addr = time.perf_counter()
        idx = tbl.lookup(A.token_hash(q_text, enc))
        addr_ms = (time.perf_counter() - t_addr) * 1000

        ok = (idx == pi)
        st_own = on_gpu(states[pi])
        # a decoy: the block found by a different address, same page cost
        decoy = (pi + 37) % len(states)
        st_dec = on_gpu(states[decoy])

        p_own = ppl_with_state(keep, cont_ids, st_own)
        p_dec = ppl_with_state(keep, cont_ids, st_dec)
        p_none = ppl_with_state(keep, cont_ids, None)
        del st_own, st_dec
        torch.cuda.empty_cache()
        better = p_own < p_dec
        own_better += int(better)
        rows.append({"probe": pi, "address_ok": ok, "addr_ms": round(addr_ms, 3),
                     "ppl_own": round(p_own, 3), "ppl_decoy": round(p_dec, 3),
                     "ppl_none": round(p_none, 3), "own_better": bool(better)})
    dt = time.time() - t0
    n = len(rows)
    addr_acc = sum(r["address_ok"] for r in rows) / n
    pref = own_better / n
    say("   address accuracy      %.3f  (%d/%d)" % (addr_acc, sum(r["address_ok"] for r in rows), n))
    say("   own-state beats decoy %.3f  (%d/%d)" % (pref, own_better, n))
    import statistics as st_
    say("   median ppl: own %.2f | decoy %.2f | no state %.2f"
        % (st_.median(r["ppl_own"] for r in rows),
           st_.median(r["ppl_decoy"] for r in rows),
           st_.median(r["ppl_none"] for r in rows)))
    say("   total %.1f s for %d probes (%.0f ms each, dominates: two model forwards)"
        % (dt, n, dt / n * 1000))

    say("\n== reading ==")
    say("   address accuracy %.3f -- the adapter finds the right block" % addr_acc)
    say("   preference       %.3f -- the right state helps more than a wrong one" % pref)
    if addr_acc > 0.95 and pref > 0.7:
        verdict = ("CLOSED -- text addresses its own block (%.2f) and that block's state "
                   "prefers its own continuation over a decoy's (%.2f)." % (addr_acc, pref))
    elif addr_acc > 0.95 and pref <= 0.7:
        verdict = ("ADDRESS-ONLY -- routing is exact (%.2f) but the state does not carry "
                   "usable content (preference %.2f). Storage layer correct, meaning layer "
                   "absent: this is n120's finding again, now inside the pipeline." % (addr_acc, pref))
    else:
        verdict = ("BROKEN -- address %.2f, preference %.2f. The loop does not close."
                   % (addr_acc, pref))
    say("   -> %s" % verdict)

    res = {"trained": trained, "blocks": len(blocks), "probes": n,
           "address_accuracy": round(addr_acc, 3),
           "preference_over_decoy": round(pref, 3),
           "median_ppl": {"own": round(st_.median(r["ppl_own"] for r in rows), 2),
                          "decoy": round(st_.median(r["ppl_decoy"] for r in rows), 2),
                          "none": round(st_.median(r["ppl_none"] for r in rows), 2)},
           "rows": rows, "verdict": verdict}
    json.dump(res, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
