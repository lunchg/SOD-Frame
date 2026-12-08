"""n120: is n119's routing failure a property of an UNTRAINED model, or of the method?

n119 measured top-1 = 0.000 for content routing, below chance. That is a strong negative
and it needs a diagnosis before any conclusion, because "the model was untrained" would
explain it -- and that explanation must be tested, not assumed.

Three separate questions, in the order that isolates the cause:

  L1  DETERMINISM   same text twice -> same state?
      if no, the state is not a function of the input and nothing downstream can work.

  L2  CONTENT       do states of DIFFERENT texts differ in a way that tracks the texts?
      measured as: correlation between (state distance) and (text distance), over pairs.
      Also: how much of the state's variance is just a constant offset shared by all
      blocks? If every chunk yields nearly the same vector, that vector cannot address.

  L3  PART-WHOLE    does a sentence's state resemble its own chunk's state more than
      other chunks'? This is what routing needs and what n119 failed at.

If L1 passes and L2 fails, the problem is training (no semantics yet).
If L2 passes and L3 fails, the problem is structure (states have content but no
part-whole relation), which no amount of training fixes.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n120_state_diagnosis.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DEV = "cuda"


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


def build(enc, seed=0):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    torch.manual_seed(seed)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    return SL.SODModel(cfg).cuda().eval(), cfg


def state_of(model, ids, T=512):
    st = None
    with torch.no_grad():
        for s in range(0, len(ids), T):
            ch = ids[s:s + T]
            if len(ch) < 8:
                break
            x = torch.tensor([ch], device=DEV)
            _, st = model(x, None, state_in=st, return_state=True)
    return st


def flat(states):
    return torch.cat([s[0].reshape(-1) for s in states if s is not None]).detach()


def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a[None], b[None]))


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    model, cfg = build(enc, seed=0)

    text = load_text(400 * 1024)
    chunks = [text[i * 1024:(i + 1) * 1024] for i in range(400)]
    chunks = [c for c in chunks if len(c) > 100]
    say("chunks: %d" % len(chunks))

    # ---------------- L1 determinism ----------------
    say("\n== L1: same text twice -> same state? ==")
    ids0 = enc.encode(chunks[0])
    s_a = flat(state_of(model, ids0))
    s_b = flat(state_of(model, ids0))
    d_self = float((s_a - s_b).abs().max())
    say("   identical input, two runs: max|diff| = %.6e  -> %s"
        % (d_self, "DETERMINISTIC" if d_self < 1e-6 else "NONDETERMINISTIC"))
    s_c = flat(state_of(model, enc.encode(chunks[1])))
    d_other = float((s_a - s_c).abs().max())
    say("   different input:            max|diff| = %.6e" % d_other)
    say("   ratio different/same = %.1fx" % (d_other / max(d_self, 1e-12)))

    # ---------------- L2 content ----------------
    say("\n== L2: do states track their texts? ==")
    states = []
    for i, ch in enumerate(chunks[:120]):
        states.append(flat(state_of(model, enc.encode(ch))))
    M = torch.stack(states)
    say("   state dim %d, %d blocks" % (M.shape[1], M.shape[0]))

    # (a) how much of the state is a shared constant? remove the mean and re-measure
    mu = M.mean(0, keepdim=True)
    centred = M - mu
    var_total = float(M.var(0).sum())
    var_centre = float(centred.var(0).sum())
    say("   mean state norm %.1f, mean per-block deviation from the mean %.1f"
        % (float(mu.norm()), float((M - mu).norm(dim=1).mean())))
    say("   fraction of variance that is the shared offset: %.4f"
        % (1.0 - var_centre / max(var_total, 1e-9)))

    Mn = M / M.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    S = Mn @ Mn.T
    off = S[~torch.eye(S.shape[0], dtype=torch.bool, device=S.device)]
    say("   pairwise cosine between different blocks: mean %.4f, min %.4f, max %.4f"
        % (float(off.mean()), float(off.min()), float(off.max())))

    # (b) does state distance track text distance?
    #     text distance = 1 - char-bigram jaccard, state distance = 1 - cosine
    import re
    def bigrams(t):
        return set(t[i:i + 2] for i in range(len(t) - 1))
    B = [bigrams(c) for c in chunks[:120]]
    pairs = [(i, j) for i in range(0, 60) for j in range(i + 1, 60)]
    td, sd = [], []
    for i, j in pairs:
        inter = len(B[i] & B[j])
        union = len(B[i] | B[j]) or 1
        td.append(1.0 - inter / union)
        sd.append(1.0 - float(S[i, j]))
    td_t = torch.tensor(td)
    sd_t = torch.tensor(sd)
    if float(td_t.std()) > 1e-9 and float(sd_t.std()) > 1e-9:
        corr = float(torch.corrcoef(torch.stack([td_t, sd_t]))[0, 1])
    else:
        corr = float("nan")
    say("   correlation(text distance, state distance) over %d pairs: %+.4f"
        % (len(pairs), corr))
    say("   -> states %s track their texts"
        % ("DO" if corr > 0.3 else "DO NOT"))

    # ---------------- L3 part-whole ----------------
    say("\n== L3: does a sentence resemble its own chunk more than others? ==")
    hits_own = 0
    sims_own = []
    sims_best_other = []
    n_probe = 60
    for i in range(n_probe):
        ch = chunks[i]
        start = len(ch) // 3
        q = enc.encode(ch[start:start + 60])
        qs = flat(state_of(model, q))
        qn = qs / qs.norm().clamp_min(1e-9)
        sims = Mn @ qn
        own = float(sims[i])
        others = torch.cat([sims[:i], sims[i + 1:]])
        sims_own.append(own)
        sims_best_other.append(float(others.max()))
        hits_own += int(own > float(others.max()))
    say("   own-chunk similarity   mean %.4f" % (sum(sims_own) / len(sims_own)))
    say("   best-other similarity  mean %.4f" % (sum(sims_best_other) / len(sims_best_other)))
    say("   own chunk wins: %d/%d = %.3f" % (hits_own, n_probe, hits_own / n_probe))

    say("\n== diagnosis ==")
    if d_self >= 1e-6:
        verdict = "L1 FAIL -- state is not a function of the input; nothing else is testable."
    elif corr <= 0.3:
        verdict = ("L2 FAIL -- states are deterministic but do not track their texts "
                   "(corr %+.3f). The address space carries no content, so routing cannot "
                   "work at any amount of training on THIS state layout; the state itself "
                   "needs to be made content-bearing (or routing needs a separate key "
                   "network, which is what the fixed scheme in sod_layer has)." % corr)
    elif hits_own / n_probe < 0.5:
        verdict = ("L3 FAIL -- states track texts (corr %+.3f) but a part does not "
                   "resemble its whole (own-chunk wins %.0f%%). Content addressing needs "
                   "a key that is stable between a passage and its context."
                   % (corr, 100 * hits_own / n_probe))
    else:
        verdict = ("PASS -- determinism, content, and part-whole all hold; n119's failure "
                   "was specific to its probe construction, not the state.")
    say("   -> %s" % verdict)

    res = {"L1": {"self_diff": d_self, "other_diff": d_other,
                  "deterministic": bool(d_self < 1e-6)},
           "L2": {"mean_pairwise_cosine": round(float(off.mean()), 4),
                  "shared_offset_fraction": round(1.0 - var_centre / max(var_total, 1e-9), 4),
                  "text_state_correlation": round(corr, 4),
                  "tracks_text": bool(corr > 0.3)},
           "L3": {"own_sim": round(sum(sims_own) / len(sims_own), 4),
                  "best_other_sim": round(sum(sims_best_other) / len(sims_best_other), 4),
                  "own_wins": round(hits_own / n_probe, 3)},
           "verdict": verdict}
    json.dump(res, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
