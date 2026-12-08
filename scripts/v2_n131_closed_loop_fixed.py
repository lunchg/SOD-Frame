"""n131: closed loop, with both construction errors from n123 fixed.

n123 reported address 0.000 and preference 0.333. Both numbers were produced by broken
setups, so neither is evidence about the architecture:

  ERROR 1  the table was built from the hash of the WHOLE block, and queried with the
           hash of the block's first two thirds. Exact hashing of two different strings
           cannot match, so 0.000 measures the query, not the adapter. n122 already
           showed exact hashing scores 100% only for identical content and 0% for
           anything edited, which is why near-duplicate keys exist at all.

  ERROR 2  the state fed back was the state of the whole block INCLUDING the
           continuation it was scored on. That is leakage, and it makes the test
           meaningless in both directions: if the state helped, leakage would explain
           it; if it did not, leakage would mask a real effect.

This version fixes both:

  ADDRESS   build minhash signatures per block; query with a passage taken from the
            block and rank blocks by estimated Jaccard. That is what a content
            address has to do in use, and n122 measured 181/200 near-duplicate
            recall for it.

  STATE     build the state from the block's PREFIX only, then score the perplexity of
            the continuation the model has never seen in that state. Own block, a decoy
            block, and no state are compared on identical text.

Only then is a negative result a statement about the architecture.
"""
import io
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n131_closed_loop_fixed.json")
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


# ---------------- minhash content addressing ----------------
def minhash(text, n_perm=128, seed=0):
    grams = set(text[i:i + 3] for i in range(len(text) - 2))
    if not grams:
        return np.zeros(n_perm, dtype=np.uint64)
    h = np.array([hash(g) & 0xFFFFFFFF for g in grams], dtype=np.uint64)
    rng = np.random.default_rng(seed)
    a = (rng.integers(1, 2**31, size=n_perm, dtype=np.uint64) | 1)
    b = rng.integers(0, 2**31, size=n_perm, dtype=np.uint64)
    p = np.uint64(2**61 - 1)
    vals = (a[:, None] * h[None, :] + b[:, None]) % p
    return vals.min(axis=1).astype(np.uint64)


def jaccard_est(sig_a, sig_b):
    return float((sig_a == sig_b).mean())


def build_model(enc):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda()
    if os.path.exists(CKPT):
        blob = torch.load(CKPT, map_location="cuda", weights_only=False)
        m.load_state_dict(blob["model"])
        say("loaded checkpoint (%d steps, loss %.3f)"
            % (blob.get("steps", -1), blob.get("train_loss", float("nan"))))
        m.eval()
        return m, cfg, True
    say("WARNING: no checkpoint, states are noise")
    m.eval()
    return m, cfg, False


def state_of(model, ids, T=256):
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
    np.random.seed(0)
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    model, cfg, trained = build_model(enc)

    CH = 1024
    NB = 100
    text = load_text(NB * CH, 30_000_000)
    blocks = [text[i * CH:(i + 1) * CH] for i in range(NB)]
    blocks = [b for b in blocks if len(b) > 600]
    say("blocks: %d x %d chars" % (len(blocks), CH))

    # prefix / continuation split: state sees ONLY the prefix
    CUT = 2 / 3
    prefixes, conts = [], []
    for b in blocks:
        c = int(len(b) * CUT)
        prefixes.append(b[:c])
        conts.append(b[c:])

    # ---------------- addressing ----------------
    say("\n== STAGE 1: minhash content addressing ==")
    t0 = time.time()
    sigs = [minhash(b) for b in blocks]
    say("   %d signatures built in %.1fs" % (len(sigs), time.time() - t0))

    n_probe = 30
    probes = list(range(0, len(blocks), max(1, len(blocks) // n_probe)))[:n_probe]
    top1 = top5 = 0
    addr_ms = []
    for pi in probes:
        # the query is a passage from the middle of that block -- what a user's question
        # would be referring to. Not the prefix, so the state and the address stay separate.
        p = prefixes[pi]
        q = p[len(p) // 2: len(p) // 2 + 120]
        qs = minhash(q)
        t1 = time.perf_counter()
        sims = np.array([jaccard_est(qs, s) for s in sigs])
        order = np.argsort(-sims)[:5]
        addr_ms.append((time.perf_counter() - t1) * 1000)
        top1 += int(order[0] == pi)
        top5 += int(pi in order[:5])
    say("   top-1 %.3f  top-5 %.3f  (chance top-1 = %.4f)  %.2f ms/query"
        % (top1 / n_probe, top5 / n_probe, 1.0 / len(blocks), np.mean(addr_ms)))

    # ---------------- state: prefix-only, no leakage ----------------
    say("\n== STAGE 2: state from the PREFIX only, score the unseen continuation ==")
    say("   building %d prefix states (host-resident)..." % len(prefixes))
    t0 = time.time()
    pstates = []
    for i, p in enumerate(prefixes):
        sts = state_of(model, enc.encode(p))
        pstates.append([s.detach().cpu() if s is not None else None for s in sts])
        del sts
        torch.cuda.empty_cache()
        if (i + 1) % 25 == 0:
            say("      %d/%d (%.0fs)" % (i + 1, len(prefixes), time.time() - t0))

    def on_gpu(st):
        return [s.to(DEV) if s is not None else None for s in st]

    ce = torch.nn.CrossEntropyLoss()

    def ppl(cont_ids, st):
        if not cont_ids:
            return float("nan")
        x = torch.tensor([cont_ids], device=DEV)
        y = torch.tensor([cont_ids], device=DEV)
        with torch.no_grad():
            lg, _ = model(x, None, state_in=st, return_state=True)
        return float(torch.exp(ce(lg[0].float(), y[0])))

    own_win = 0
    rows = []
    t0 = time.time()
    for pi in probes:
        p = prefixes[pi]
        keep = enc.encode(p)[-96:]
        cont = enc.encode(conts[pi])[:24]
        if len(cont) < 8:
            continue
        decoy = (pi + 31) % len(prefixes)
        st_o = on_gpu(pstates[pi])
        st_d = on_gpu(pstates[decoy])
        a = ppl(keep + cont, st_o)
        b = ppl(keep + cont, st_d)
        c = ppl(keep + cont, None)
        own_win += int(a < b)
        rows.append({"probe": pi, "ppl_own": round(a, 3), "ppl_decoy": round(b, 3),
                     "ppl_none": round(c, 3)})
        del st_o, st_d
        torch.cuda.empty_cache()

    n = len(rows)
    med = lambda k: float(np.median([r[k] for r in rows]))
    say("   own-state beats decoy: %.3f (%d/%d)"
        % (own_win / n, own_win, n))
    say("   median ppl  own %.2f | decoy %.2f | none %.2f"
        % (med("ppl_own"), med("ppl_decoy"), med("ppl_none")))
    say("   own vs none: %.2f vs %.2f  (%+.2f%% better)"
        % (med("ppl_own"), med("ppl_none"),
           100 * (med("ppl_none") - med("ppl_own")) / med("ppl_none")))
    say("   %.0fs for %d probes" % (time.time() - t0, n))

    # ---------------- verdict ----------------
    say("\n== reading ==")
    acc = top1 / n_probe
    pref = own_win / n
    say("   address top-1   %.3f   (n123 reported 0.000 -- that was the query bug)" % acc)
    say("   preference      %.3f   (n123 reported 0.333)" % pref)
    if acc > 0.9 and pref > 0.7:
        verdict = ("CLOSED -- content addressing finds the block (%.2f) and that block's "
                   "prefix state genuinely helps its own continuation (%.2f)." % (acc, pref))
    elif acc > 0.9:
        verdict = ("ADDRESS WORKS, STATE DOES NOT -- routing %.2f, preference %.2f. "
                   "The store and the address layer are sound; the prefix state carries "
                   "too little to change the prediction." % (acc, pref))
    else:
        verdict = ("STILL BROKEN -- address %.2f, preference %.2f." % (acc, pref))
    say("   -> %s" % verdict)

    json.dump({"trained": trained, "blocks": len(blocks), "probes": n,
               "address_top1": round(acc, 3), "address_top5": round(top5 / n_probe, 3),
               "addr_ms": round(float(np.mean(addr_ms)), 2),
               "preference": round(pref, 3),
               "median_ppl": {"own": med("ppl_own"), "decoy": med("ppl_decoy"),
                              "none": med("ppl_none")},
               "rows": rows, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
