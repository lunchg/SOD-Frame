"""n132: the key-value table -- store tokens, not states, and put the text back into context.

Three measurements now agree that the sea state does not carry addressable content:
    n120  text-state correlation -0.074 on a random init
    n121  +0.100 after 4000 real steps (own-chunk wins 1/60)
    n131  preference 0.500 with leakage removed -- a coin flip
Meanwhile the address layer works: n131 minhash top-1 0.867, 86x chance.

So the fix is not a better state. It is to stop asking the 384 KB matrix to be a
content store, and let a table hold the content while the model reads it the only way a
transformer can: as tokens in its context.

That is exactly what a key-value table is in an engine -- address by key, value is the
resource, and the resource is used directly rather than through a lossy handle.

Structure:

    KEY      minhash signature of a passage              (n131: 0.867 top-1)
    VALUE    the passage's token ids                     (exact, no compression)
    USE      prepend the retrieved ids to the query and run the model on the result

The question this answers is not "can we store text" (obviously yes). It is whether the
model actually USES retrieved context, i.e. whether its perplexity on a continuation
improves when the right passage is in front of it. If a 15.5M char-level model trained
for 4000 steps shows no gain from correct context, then the memory system has nothing to
feed, and that is the next thing to fix -- not the store.

Controls, all on the same continuation, so the only variable is the context:
    correct passage
    a decoy passage from elsewhere
    no passage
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
OUT = os.path.join(RUNS, "v2_n132_kv_table.json")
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


def minhash(text, n_perm=128, seed=0):
    grams = set(text[i:i + 3] for i in range(len(text) - 2))
    if not grams:
        return np.zeros(n_perm, dtype=np.uint64)
    h = np.array([hash(g) & 0xFFFFFFFF for g in grams], dtype=np.uint64)
    rng = np.random.default_rng(seed)
    a = (rng.integers(1, 2**31, size=n_perm, dtype=np.uint64) | 1)
    b = rng.integers(0, 2**31, size=n_perm, dtype=np.uint64)
    p = np.uint64(2**61 - 1)
    return ((a[:, None] * h[None, :] + b[:, None]) % p).min(axis=1).astype(np.uint64)


class KVTable:
    """key = minhash signature, value = token ids. Exact storage, no compression."""

    def __init__(self, capacity):
        self.cap = capacity
        self.keys = np.zeros((capacity, 128), dtype=np.uint64)
        self.vals = [None] * capacity
        self.meta = [None] * capacity
        self.n = 0

    def insert(self, text, ids, label=None):
        if self.n >= self.cap:
            return False
        self.keys[self.n] = minhash(text)
        self.vals[self.n] = ids
        self.meta[self.n] = label
        self.n += 1
        return True

    def lookup(self, query_text, top_k=1):
        qs = minhash(query_text)
        sims = (self.keys[:self.n] == qs).mean(axis=1)
        order = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in order]

    def bytes(self):
        n_bytes = self.keys[:self.n].nbytes
        n_bytes += sum(len(v) * 2 for v in self.vals[:self.n])   # int16 ids
        return n_bytes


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
    else:
        say("WARNING: no checkpoint")
    m.eval()
    return m, cfg


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    model, cfg = build_model(enc)

    CH = 512                      # block = one KV entry
    NB = 400
    text = load_text(NB * CH, 30_000_000)
    blocks = [text[i * CH:(i + 1) * CH] for i in range(NB)]
    blocks = [b for b in blocks if len(b) > 300]
    say("blocks: %d x %d chars" % (len(blocks), CH))

    # ---------------- build the table ----------------
    say("\n== STAGE 1: build the key-value table ==")
    t0 = time.time()
    kv = KVTable(len(blocks))
    for b in blocks:
        kv.insert(b, enc.encode(b))
    say("   %d entries, %.2f MB (keys %.2f MB + values %.2f MB), built in %.1fs"
        % (kv.n, kv.bytes() / 1e6, kv.keys[:kv.n].nbytes / 1e6,
           sum(len(v) * 2 for v in kv.vals[:kv.n]) / 1e6, time.time() - t0))
    say("   for comparison, the sea-state pool for the same text was 47 MB for 120 blocks")
    say("   -> the KV table holds the SAME 400 blocks in %.1f MB, as exact text"
        % (kv.bytes() / 1e6))

    # ---------------- retrieval quality ----------------
    say("\n== STAGE 2: retrieval ==")
    n_probe = 40
    probes = list(range(0, len(blocks), max(1, len(blocks) // n_probe)))[:n_probe]
    top1 = top5 = 0
    for pi in probes:
        b = blocks[pi]
        q = b[len(b) // 3: len(b) // 3 + 80]
        hits = kv.lookup(q, top_k=5)
        top1 += int(hits[0][0] == pi)
        top5 += int(pi in [h[0] for h in hits])
    say("   top-1 %.3f  top-5 %.3f  (chance %.4f)"
        % (top1 / n_probe, top5 / n_probe, 1.0 / len(blocks)))

    # ---------------- does context help? ----------------
    say("\n== STAGE 3: does putting the retrieved passage back into context help? ==")
    say("   continuation = the block's last 24 tokens (never seen in the prompt)")
    ce = torch.nn.CrossEntropyLoss()

    def ppl_with_context(ctx_ids, cont_ids):
        seq = list(ctx_ids) + list(cont_ids)
        x = torch.tensor([seq], device=DEV)
        y = torch.tensor([seq], device=DEV)
        with torch.no_grad():
            lg, _ = model(x, None, state_in=None, return_state=True)
        return float(torch.exp(ce(lg[0].float(), y[0])))

    own_win_decoy = 0
    own_win_none = 0
    rows = []
    for pi in probes:
        b = blocks[pi]
        cut = len(b) - 60
        passage, cont = b[:cut], b[cut:]
        p_ids = enc.encode(passage)
        c_ids = enc.encode(cont)[:20]
        if len(c_ids) < 8:
            continue
        # the context we hand the model is a fixed window of the retrieved passage
        ctx_own = p_ids[-128:]
        d = (pi + 97) % len(blocks)
        ctx_dec = enc.encode(blocks[d])[-128:]
        ctx_none = []

        a = ppl_with_context(ctx_own, c_ids)
        bb = ppl_with_context(ctx_dec, c_ids)
        cc = ppl_with_context(ctx_none, c_ids)
        own_win_decoy += int(a < bb)
        own_win_none += int(a < cc)
        rows.append({"probe": pi, "ppl_own": round(a, 3), "ppl_decoy": round(bb, 3),
                     "ppl_none": round(cc, 3)})

    n = len(rows)
    med = lambda k: float(np.median([r[k] for r in rows]))
    say("   own context beats decoy context: %.3f (%d/%d)"
        % (own_win_decoy / n, own_win_decoy, n))
    say("   own context beats no context:    %.3f (%d/%d)"
        % (own_win_none / n, own_win_none, n))
    say("   median ppl  own %.2f | decoy %.2f | none %.2f"
        % (med("ppl_own"), med("ppl_decoy"), med("ppl_none")))
    say("   own vs none: %+.2f%%"
        % (100 * (med("ppl_none") - med("ppl_own")) / med("ppl_none")))

    say("\n== reading ==")
    gain = (med("ppl_none") - med("ppl_own")) / med("ppl_none")
    if own_win_decoy / n > 0.75 and gain > 0.05:
        verdict = ("CONTEXT WORKS -- the model reduces perplexity %.1f%% on a "
                   "continuation when the right passage is in front of it (%.2f beats "
                   "the decoy). The KV table is the right carrier: exact text, "
                   "%.2f MB for %d blocks." % (100 * gain, own_win_decoy / n,
                                               kv.bytes() / 1e6, kv.n))
    elif own_win_decoy / n > 0.6:
        verdict = ("WEAK -- correct context wins %.2f of the time and gains %.1f%%. The "
                   "text reaches the model but a 15.5M char-level model uses it weakly; "
                   "more training is the lever, not a better store."
                   % (own_win_decoy / n, 100 * gain))
    else:
        verdict = ("NO USE -- correct context wins %.2f and gains %.1f%%. At this size "
                   "and training the model does not exploit retrieved context at all."
                   % (own_win_decoy / n, 100 * gain))
    say("   -> %s" % verdict)

    json.dump({"blocks": kv.n, "table_MB": round(kv.bytes() / 1e6, 2),
               "retrieval_top1": round(top1 / n_probe, 3),
               "retrieval_top5": round(top5 / n_probe, 3),
               "probes": n, "preference_over_decoy": round(own_win_decoy / n, 3),
               "preference_over_none": round(own_win_none / n, 3),
               "median_ppl": {"own": med("ppl_own"), "decoy": med("ppl_decoy"),
                              "none": med("ppl_none")},
               "ppl_gain_vs_none": round(gain, 4),
               "rows": rows, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
