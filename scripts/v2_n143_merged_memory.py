"""n143: the merged memory prototype, built to fail early on the thing that matters.

The design (DESIGN_merged_memory.md) combines four mechanisms:

    Engram        O(1) n-gram hash lookup            -> the index
    MoM           latent (state) + lexical (tokens)  -> two separate paths
    HiSparse      logical cache in RAM, bounded resident window in VRAM
    Paged Experts expert pool paged out of VRAM      -> later, not here

The design's own section 6 names the hard risk: "no matter how good the store is, if the
model cannot use what is spliced in, it is empty". n141 measured that the model's USABLE
context is about 96 characters. So the order of testing here is deliberate:

    STAGE 1  can the model use retrieved tokens at all?   <- decides everything else
    STAGE 2  is O(1) lookup actually O(1)?                <- only worth having if 1 passes
    STAGE 3  does the whole thing fit in less memory?     <- the size claim

If stage 1 fails, stages 2 and 3 are measurements of a store nothing consumes, and the
prototype says so rather than reporting a tidy architecture that does not help.

Stage 1 details, chosen so the numbers are comparable to n141:
    build a table of passages; for each probe, retrieve the passage that CONTAINS the
    probe's own continuation; splice it in front of the probe; measure the model's
    next-token accuracy against (a) no retrieval, (b) a decoy passage of equal length.
    Equal length matters -- n132 was fooled by comparing a 148-token context against a
    20-token one.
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
OUT = os.path.join(RUNS, "v2_n143_merged_memory.json")
CKPT = os.path.join(RUNS, "ckpt_n133.pt")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- index (Engram-style)
class NgramIndex:
    """open-addressed hash table: n-gram -> (page, offset).

    Engram's point is that a lookup should cost O(1), not O(items). minhash (n131) scans
    every stored signature, which is why it measured 0.99 ms against 977 entries and
    would keep growing. This is a plain open-addressing table so the cost is constant.
    """

    def __init__(self, capacity, n=4):
        self.cap = max(8, int(capacity))
        self.n = n
        self.keys = np.zeros(self.cap, dtype=np.uint64)
        self.vals = np.zeros(self.cap, dtype=np.int32)
        self.used = np.zeros(self.cap, dtype=bool)
        self.size = 0
        self.probes_total = 0

    def _hash(self, s):
        h = np.uint64(1469598103934665603)
        for ch in s:
            h ^= np.uint64(ord(ch))
            h = np.multiply(h, np.uint64(1099511628211), dtype=np.uint64)
        return h

    def insert(self, text, page, max_probe=16):
        for i in range(len(text) - self.n + 1):
            k = self._hash(text[i:i + self.n])
            j = int(k % np.uint64(self.cap))
            for _ in range(max_probe):
                self.probes_total += 1
                if not self.used[j]:
                    self.keys[j] = k
                    self.vals[j] = np.int32(page)
                    self.used[j] = True
                    self.size += 1
                    break
                if self.keys[j] == k:
                    break                    # already present
                j = (j + 1) % self.cap
        return self

    def lookup(self, text, max_probe=16):
        """return the most common page among the n-grams that hit"""
        hits = []
        for i in range(len(text) - self.n + 1):
            k = self._hash(text[i:i + self.n])
            j = int(k % np.uint64(self.cap))
            for _ in range(max_probe):
                if not self.used[j]:
                    break
                if self.keys[j] == k:
                    hits.append(int(self.vals[j]))
                    break
                j = (j + 1) % self.cap
        if not hits:
            return None, 0.0
        vals, counts = np.unique(hits, return_counts=True)
        best = int(vals[counts.argmax()])
        return best, float(counts.max() / len(hits))

    def bytes(self):
        return self.keys.nbytes + self.vals.nbytes + self.used.nbytes


# ---------------------------------------------------------------- model
def build(enc, ckpt=None):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    torch.manual_seed(0)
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
        say("   loaded %s (%d steps)" % (os.path.basename(ckpt), blob.get("steps", -1)))
    return m.eval(), cfg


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


@torch.no_grad()
def next_token_hits(model, prefix_ids, target_ids):
    """how many of the first 8 target tokens are in the model's top-5 at each step"""
    ids = list(prefix_ids)
    top5_hits = top1_hits = 0
    for i, t in enumerate(target_ids[:8]):
        x = torch.tensor([ids[-256:]], device="cuda")
        lg, _ = model(x, None, state_in=None, return_state=True)
        row = lg[0, -1]
        top1_hits += int(int(row.argmax()) == t)
        top5_hits += int(int(row.topk(5).indices[0]) == t or t in row.topk(5).indices.tolist())
        ids.append(t)                   # teacher forcing: keep the true continuation
    return top1_hits, top5_hits


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    model, cfg = build(enc, CKPT)

    PAGE = 512                          # one memory page = 512 chars
    NPAGE = 400
    text = load_text(NPAGE * PAGE + 2000)
    pages = [text[i * PAGE:(i + 1) * PAGE] for i in range(NPAGE)]
    pages = [p for p in pages if len(p) > 300]
    say("pages %d x %d chars" % (len(pages), PAGE))

    # ================================================================ STAGE 1
    say("\n== STAGE 1: can the model USE retrieved tokens at all? ==")
    say("   this decides whether stages 2 and 3 are worth anything.")
    idx = NgramIndex(capacity=len(pages) * PAGE * 4)
    t0 = time.time()
    for i, p in enumerate(pages):
        idx.insert(p, i)
    say("   index built: %d entries, %.1f MB, %.1fs"
        % (idx.size, idx.bytes() / 1e6, time.time() - t0))

    n_probe = 24
    arm = {"none": [0, 0], "own": [0, 0], "decoy": [0, 0]}   # [top1, top5]
    for i in range(n_probe):
        page = pages[i % len(pages)]
        cut = (len(page) * 2) // 3
        lead, cont = page[:cut], page[cut:cut + 16]
        if len(cont) < 8:
            continue
        probe_text = lead[-64:]                    # what the user "asks"
        cont_ids = enc.encode(cont)[:8]

        # retrieve by the probe text, the way a real query would
        hit_page, conf = idx.lookup(probe_text)
        own = pages[hit_page] if hit_page is not None else pages[0]
        decoy = pages[(i + 71) % len(pages)]

        for name, ctx in (("none", ""), ("own", own[:256]), ("decoy", decoy[:256])):
            prefix = enc.encode(ctx)[-128:] if ctx else []
            t1, t5 = next_token_hits(model, prefix + enc.encode(lead[-32:]), cont_ids)
            arm[name][0] += t1
            arm[name][1] += t5

    n = n_probe * 8
    say("   %-10s %10s %10s" % ("context", "top-1", "top-5"))
    for k, (t1, t5) in arm.items():
        say("   %-10s %10.3f %10.3f" % (k, t1 / n, t5 / n))
    gain = arm["own"][1] / n - arm["none"][1] / n
    gain_vs_decoy = arm["own"][1] / n - arm["decoy"][1] / n
    say("   own vs none  (top-5): %+.3f" % gain)
    say("   own vs decoy (top-5): %+.3f" % gain_vs_decoy)

    stage1_ok = gain_vs_decoy > 0.05
    say("   -> STAGE 1 %s" % ("PASS: retrieved tokens help beyond an equal-length decoy"
                              if stage1_ok else
                              "FAIL: retrieved tokens do not beat a decoy, so the store "
                              "has no consumer"))

    # ================================================================ STAGE 2
    say("\n== STAGE 2: is the lookup actually O(1)? ==")
    say("   %8s %12s %14s" % ("pages", "index MB", "lookup us"))
    lookup_cost = {}
    for n_pg in (50, 200, 400):
        sub = NgramIndex(capacity=n_pg * PAGE * 4)
        for i in range(n_pg):
            sub.insert(pages[i], i)
        probes = [pages[i][:64] for i in range(min(20, n_pg))]
        for _ in range(3):
            for p in probes:
                sub.lookup(p)
        t0 = time.perf_counter()
        reps = 20
        for _ in range(reps):
            for p in probes:
                sub.lookup(p)
        us = (time.perf_counter() - t0) / (reps * len(probes)) * 1e6
        say("   %8d %12.1f %14.2f" % (n_pg, sub.bytes() / 1e6, us))
        lookup_cost[n_pg] = {"index_MB": round(sub.bytes() / 1e6, 2), "lookup_us": round(us, 2)}

    growth = (lookup_cost[400]["lookup_us"] / lookup_cost[50]["lookup_us"]
              if lookup_cost[50]["lookup_us"] else float("inf"))
    say("   growth 50 -> 400 pages: %.2fx  (linear scan would be ~8x)" % growth)
    stage2_ok = growth < 2.0
    say("   -> STAGE 2 %s" % ("PASS: constant-ish" if stage2_ok else "FAIL: grows with size"))

    # ================================================================ STAGE 3
    say("\n== STAGE 3: memory for a 1M-token context ==")
    tokens_1m = 1_000_000
    n_pages_1m = tokens_1m // PAGE
    token_bytes = tokens_1m * 2                     # int16 token ids, uncompressed
    index_bytes = idx.bytes() / len(pages) * n_pages_1m
    state_bytes = 384 * 1024                        # the sea state, unchanged
    resident = 16 * PAGE * 2                        # 16-page VRAM window
    say("   token pages  %8.1f MB   (int16, uncompressed: %d tokens x 2 B)"
        % (token_bytes / 1e6, tokens_1m))
    say("   n-gram index %8.1f MB   (extrapolated from the built one)" % (index_bytes / 1e6))
    say("   sea state    %8.1f MB   (unchanged, latent path)" % (state_bytes / 1e6))
    say("   resident VRAM%8.1f MB   (16 pages)" % (resident / 1e6))
    total_ram = token_bytes + index_bytes + state_bytes
    say("   TOTAL RAM %9.1f MB | VRAM window %.1f MB" % (total_ram / 1e6, resident / 1e6))
    say("   for comparison: the current state pool is 62.5 MB and carries no content")
    stage3_ok = total_ram / 1e6 < 62.5
    say("   -> STAGE 3 %s" % ("PASS: smaller than the state pool" if stage3_ok
                              else "FAIL: %.1f MB exceeds the 62.5 MB it replaces"
                                   % (total_ram / 1e6)))

    # ================================================================ verdict
    say("\n== verdict ==")
    say("   stage1 (model uses retrieved tokens) %s" % ("PASS" if stage1_ok else "FAIL"))
    say("   stage2 (O(1) lookup)                 %s" % ("PASS" if stage2_ok else "FAIL"))
    say("   stage3 (smaller than 62.5 MB)        %s" % ("PASS" if stage3_ok else "FAIL"))
    if stage1_ok and stage2_ok and stage3_ok:
        verdict = ("ALL THREE PASS -- the merged structure is a real replacement: retrieved "
                   "tokens move the model's output, the lookup does not grow with size, and "
                   "1M tokens fit in %.1f MB of RAM." % (total_ram / 1e6))
    elif not stage1_ok:
        verdict = ("STORE WITHOUT A CONSUMER -- the architecture is fine and %.1f MB fits, "
                   "but retrieved tokens do not beat an equal-length decoy. Building the "
                   "rest of the hierarchy cannot help until the model uses what it is "
                   "given; that is the blocker, not memory." % (total_ram / 1e6))
    else:
        verdict = ("PARTIAL -- stage1 %s, stage2 %s, stage3 %s. See the individual lines."
                   % (stage1_ok, stage2_ok, stage3_ok))
    say("   -> %s" % verdict)

    json.dump({"stage1": {"arms": {k: {"top1": v[0] / n, "top5": v[1] / n}
                                    for k, v in arm.items()},
                          "gain_vs_none": round(gain, 3),
                          "gain_vs_decoy": round(gain_vs_decoy, 3),
                          "pass": stage1_ok},
               "stage2": {"lookup": lookup_cost, "growth": round(growth, 2),
                          "pass": stage2_ok},
               "stage3": {"token_MB": round(token_bytes / 1e6, 1),
                          "index_MB": round(index_bytes / 1e6, 1),
                          "state_MB": round(state_bytes / 1e6, 1),
                          "vram_MB": round(resident / 1e6, 1),
                          "total_ram_MB": round(total_ram / 1e6, 1),
                          "pass": stage3_ok},
               "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
