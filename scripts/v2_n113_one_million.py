"""n113: what does 1M context actually cost, and can this architecture do it?

The distinction that matters, and that the previous rounds got muddled:

  1M CONTEXT (processing)     stream 1M tokens through the model.
                              cost = compute + a state that does not grow.
  1M RECALL (retrieval)       recover a specific fact written 1M tokens ago.
                              cost = state capacity + a write rule that resists
                              interference.

These are different problems with different answers. A transformer pays for (1) with a
KV cache that grows linearly; this architecture pays a FIXED 384 KB because the state
does not grow. That is the whole point of a fixed-state recurrence, and it means
1M context is not only possible here, it is cheaper here than in any transformer.

So this script measures:

  PART 1  stream 1M real corpus tokens through the model in 1024-token chunks, with a
          carried state. Report wall time, throughput, and whether the state stays
          healthy (norm drift, NaN). This is the "can it do 1M" question, answered by
          doing it.

  PART 2  recall at distance with four write rules, because n112 left this open:
              accumulate        M += a*M + v k^T                    (what the project does)
              delta-beta1       erase then write, full overwrite  (DeltaNet)
              delta-beta<1      partial erase
              gated-delta       decay + partial erase + write
          n112's delta implementation had no erase step at all (it just added a
          residual), which is why it lost to accumulate at rho=0. The real delta rule
          multiplies by (I - beta k k^T) first. That difference is the thing to test.
"""
import io
import json
import math
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n113_one_million.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DEV = "cuda"
DS = 64


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ PART 1
def build_model(vocab):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=vocab, grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    return SL.SODModel(cfg).cuda().eval(), cfg


def read_corpus_bytes(nbytes):
    with io.open(CORPUS, "rb") as fh:
        raw = fh.read(nbytes)
    # trim to a valid utf-8 boundary
    for cut in range(0, 4):
        try:
            return raw[:len(raw) - cut].decode("utf-8")
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def part1_stream_1m(enc, T=1024, target_tokens=1_000_000):
    say("== PART 1: stream %d tokens through the state, T=%d, inference =="
        % (target_tokens, T))
    text = read_corpus_bytes(int(target_tokens * 3.2))     # ~3 bytes/char, generous
    ids = enc.encode(text)[:target_tokens]
    say("   corpus tokens available: %d" % len(ids))
    model, cfg = build_model(len(enc))
    n_sea = len(model.sea_cells)
    state_floats = cfg.slots * cfg.d_state * cfg.d_state * n_sea
    say("   state carried: %d floats = %.0f KB (does NOT grow with context)"
        % (state_floats, state_floats * 4 / 1024))

    states = None
    norms = []
    torch.cuda.synchronize()
    t0 = time.time()
    n_chunks = 0
    with torch.no_grad():
        for s in range(0, len(ids), T):
            chunk = ids[s:s + T]
            if len(chunk) < 2:
                break
            x = torch.tensor([chunk], device=DEV)
            lg, states = model(x, None, state_in=states, return_state=True)
            n_chunks += 1
            if n_chunks % 50 == 0 and states is not None:
                nrm = sum(float(st.norm()) for st in states if st is not None)
                norms.append((n_chunks * T, nrm))
                if not math.isfinite(nrm):
                    say("   !! non-finite state at %d tokens" % (n_chunks * T))
                    break
    torch.cuda.synchronize()
    dt = time.time() - t0
    tok = n_chunks * T
    say("   processed %d tokens in %.1f s  -> %.0f tok/s" % (tok, dt, tok / dt))
    say("   chunks %d, final state finite: %s"
        % (n_chunks, all(torch.isfinite(st).all() for st in states if st is not None)))
    if norms:
        say("   state norm drift (tokens -> sum of |S|):")
        for t_, n_ in norms[:3] + norms[-3:]:
            say("      %8d -> %.3f" % (t_, n_))
    say("   COMPARE a transformer: KV cache for %d tokens at 6 layers x 384 dim"
        % tok)
    kv = tok * 6 * 384 * 2 * 2 / 1e9
    say("      = %.1f GB fp16. This model used %.0f KB of state instead."
        % (kv, state_floats * 4 / 1024))
    say("      ratio: %.0fx less memory" % (kv * 1e6 / (state_floats * 4 / 1024)))
    return {"tokens": tok, "seconds": round(dt, 1), "tok_per_s": round(tok / dt, 0),
            "chunks": n_chunks, "state_KB": round(state_floats * 4 / 1024, 0),
            "kv_cache_GB_if_transformer": round(kv, 1),
            "norm_samples": [[a, round(b, 2)] for a, b in norms]}


# ------------------------------------------------------------------ PART 2
def rand_keys(n, ds, seed, rho=0.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    K = torch.randn(n, ds, device=DEV, generator=g)
    if rho > 0:
        c = torch.randn(ds, device=DEV, generator=g)
        c = c / c.norm()
        nrm = K.norm(dim=-1, keepdim=True)
        K = (1 - rho) * K + rho * c[None] * nrm
    return K / K.norm(dim=-1, keepdim=True)


def write_accumulate(keys, vals, a):
    D = keys.shape[0]
    e = (D - 1 - torch.arange(D, device=DEV)).float()
    w = torch.pow(torch.tensor(a, device=DEV), e)
    return (vals * w[:, None]).T @ keys


def write_delta(keys, vals, a=1.0, beta=1.0):
    """DeltaNet form:  S <- a*S*(I - beta*k k^T) + beta*v k^T
    The (I - beta k k^T) factor erases what S currently predicts along k before
    writing. n112's version omitted it, which is why it underperformed at rho=0."""
    M = torch.zeros(DS, DS, device=DEV)
    for t in range(keys.shape[0]):
        k = keys[t]
        v = vals[t]
        pred = M @ k                       # what the memory currently returns for k
        resid = v - beta * pred            # error on the new pair
        M = a * (M - torch.outer(beta * pred, k)) + torch.outer(v, k)
        # equivalent to a*M*(I-beta k k^T) + beta v k^T ; kept in this form to show
        # the residual is what gets written
    return M


def recall_test(writer, keys, vals, query_idx, n_neg=32, seed=7):
    M = writer(keys, vals)
    q = keys[query_idx]
    v_true = vals[query_idx]
    g = torch.Generator(device=DEV).manual_seed(seed)
    neg = torch.randn(n_neg, DS, device=DEV, generator=g)
    neg = neg / neg.norm(dim=-1, keepdim=True)
    vhat = M @ q
    cp = torch.nn.functional.cosine_similarity(vhat[None], v_true[None]).item()
    cn = torch.nn.functional.cosine_similarity(vhat[None], neg).max().item()
    return cp, cp > cn


def part2_recall():
    say("\n== PART 2: recall at distance, four write rules, proper delta ==")
    say("   3 trials per cell (fresh random fillers), 32 random distractors")
    say("   %6s %6s %8s %12s %12s %12s %12s"
        % ("rho", "D", "beta", "accum", "delta", "gated-delta", "best"))
    rules = {
        "accum": lambda K, V: write_accumulate(K, V, 0.999),
        "delta1": lambda K, V: write_delta(K, V, 1.0, 1.0),
        "delta05": lambda K, V: write_delta(K, V, 1.0, 0.5),
        "gated": lambda K, V: write_delta(K, V, 0.9995, 1.0),
    }
    out = {}
    for rho in (0.0, 0.5, 0.9):
        for D in (256, 1024, 4096, 16384):
            row = {}
            for name, w in rules.items():
                if name in ("delta1", "delta05", "gated") and D > 4096:
                    row[name] = None
                    continue
                hits = 0
                trials = 3
                cos_sum = 0.0
                for t in range(trials):
                    K = torch.cat([torch.zeros(1, DS, device=DEV),
                                   rand_keys(D - 1, DS, 100 + t, rho)], 0)
                    K[0] = 0.0
                    K[0, 0] = 1.0
                    g = torch.Generator(device=DEV).manual_seed(200 + t)
                    V = torch.randn(D, DS, device=DEV, generator=g)
                    V = V / V.norm(dim=-1, keepdim=True)
                    cp, ok = recall_test(w, K, V, 0, seed=300 + t)
                    hits += int(ok)
                    cos_sum += cp
                row[name] = {"hits": hits, "trials": trials,
                             "cos": round(cos_sum / trials, 3)}
            best = max((v["cos"] for v in row.values() if v), default=None)
            say("   %6.2f %6d %8s %12s %12s %12s %12s"
                % (rho, D, "1.0",
                   "%.2f" % row["accum"]["cos"],
                   "%.2f" % row["delta1"]["cos"] if row.get("delta1") else "-",
                   "%.2f" % row["gated"]["cos"] if row.get("gated") else "-",
                   "%.2f" % best if best is not None else "-"))
            out["rho%g_D%d" % (rho, D)] = row
        say("")
    return out


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    want = 1_000_000
    r = {"vocab": len(enc)}
    r["stream_1m"] = part1_stream_1m(enc, 1024, want)
    r["recall"] = part2_recall()
    json.dump(r, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
