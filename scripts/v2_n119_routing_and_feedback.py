"""n119: two things still without data -- routing accuracy under REAL queries, and
whether a read-back state actually changes the model's output.

TEST 3 of n118 reported cos 1.0000 when recovering block 0. That number is not evidence:
the query was block 0's own key. Any store returns itself when asked for itself. The
question that decides whether the hierarchy is useful is:

    given a query that comes from the middle of a 977-block history, does the router
    find the right block?

So this uses real text and real model states:

  build  the state for each of N chunks of real corpus (this is what would be stored)
  query  take a sentence from ONE chunk, run the model on it alone, get its state
  route  compare that query state against all N stored states
  score  is the source chunk ranked 1? in the top 5?

and it reports a RANDOM QUERY control. Without that control any accuracy number is
meaningless -- this project has already been burned by thresholds with no floor
(n106 used 1/8618 as its floor when the real unigram floor was 0.05).

Then the second question, which is separate: does a retrieved state, fed back through
state_in, actually change what the model outputs? Storage that cannot influence output
is a database, not memory.
"""
import io
import json
import math
import os
import random
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n119_routing_and_feedback.json")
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


def build(enc):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    return SL.SODModel(cfg).cuda().eval(), cfg


def state_of(model, ids, T=512):
    """run a sequence through the model and return the final carried state (list of tensors)"""
    st = None
    with torch.no_grad():
        for s in range(0, len(ids), T):
            ch = ids[s:s + T]
            if len(ch) < 8:
                break
            x = torch.tensor([ch], device=DEV)
            _, st = model(x, None, state_in=st, return_state=True)
    return st


def flatten(states):
    """concatenate all sea-block states into one vector for routing"""
    parts = [s[0].reshape(-1) for s in states if s is not None]
    return torch.cat(parts)


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    model, cfg = build(enc)

    N_CHUNKS = 977
    CHUNK_CHARS = 1024
    text = load_text(N_CHUNKS * CHUNK_CHARS)
    say("corpus slice %d chars -> %d chunks of %d" % (len(text), N_CHUNKS, CHUNK_CHARS))

    chunks = [text[i * CHUNK_CHARS:(i + 1) * CHUNK_CHARS] for i in range(N_CHUNKS)]

    # ---- build the memory: one state per chunk ----
    say("\nbuilding %d chunk states (this is the memory that would be stored)..." % N_CHUNKS)
    t0 = time.time()
    vecs = []
    for i, ch in enumerate(chunks):
        ids = enc.encode(ch)
        st = state_of(model, ids, T=512)
        vecs.append(flatten(st).detach())
        if (i + 1) % 200 == 0:
            say("   %d/%d  (%.0fs)" % (i + 1, N_CHUNKS, time.time() - t0))
    M = torch.stack(vecs)                       # [N, D]
    Mn = M / M.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    say("   built in %.0fs, memory %s = %.1f MB per block, %.1f MB total"
        % (time.time() - t0, tuple(M.shape[1:]),
           M[0].numel() * 4 / 1e6, M.numel() * 4 / 1e6))

    # ---- query: a sentence taken from a known chunk ----
    rng = random.Random(0)
    probes = rng.sample(range(N_CHUNKS), 100)
    say("\n== ROUTING under real queries (%d probes, sentence taken from a known chunk) =="
        % len(probes))
    top1 = top5 = top10 = 0
    sims_correct = []
    for pi in probes:
        ch = chunks[pi]
        # take a sentence-ish slice from the middle of the chunk
        if len(ch) < 60:
            continue
        start = len(ch) // 3
        q_text = ch[start:start + 60]
        q_ids = enc.encode(q_text)
        q_st = state_of(model, q_ids, T=512)
        q = flatten(q_st)
        qn = q / q.norm().clamp_min(1e-9)
        sims = Mn @ qn
        order = torch.topk(sims, 10).indices.tolist()
        top1 += int(order[0] == pi)
        top5 += int(pi in order[:5])
        top10 += int(pi in order[:10])
        sims_correct.append(float(sims[pi]))
    n = len(probes)
    say("   top-1  %.3f" % (top1 / n))
    say("   top-5  %.3f" % (top5 / n))
    say("   top-10 %.3f" % (top10 / n))
    say("   mean similarity to the TRUE chunk: %.3f" % (sum(sims_correct) / len(sims_correct)))

    # ---- CONTROL: a query that belongs to no chunk ----
    say("\n   CONTROL: queries made of characters that appear nowhere near any chunk")
    ctrl_top1 = ctrl_top5 = 0
    ctrl_sims = []
    none_hit = 0
    for pi in probes[:50]:
        # random char sequence, same length as a probe
        q_text = "".join(rng.choice("的了是在人有我他这为之大来以个中上们") for _ in range(60))
        q_ids = enc.encode(q_text)
        q_st = state_of(model, q_ids, T=512)
        q = flatten(q_st)
        qn = q / q.norm().clamp_min(1e-9)
        sims = Mn @ qn
        order = torch.topk(sims, 5).indices.tolist()
        ctrl_top1 += int(order[0] == pi)      # by construction it cannot be right
        ctrl_sims.append(float(sims.max()))
        none_hit += int(float(sims.max()) < float(sims_correct[probes.index(pi)]) if pi in probes else 0)
    say("   control top-1 %.3f (chance = %.4f)"
        % (ctrl_top1 / 50, 1.0 / N_CHUNKS))
    say("   control best similarity %.3f vs real-query similarity to true chunk %.3f"
        % (sum(ctrl_sims) / len(ctrl_sims), sum(sims_correct) / len(sims_correct)))

    chance = 1.0 / N_CHUNKS
    say("\n   reading:")
    say("      chance top-1 = %.4f ; measured top-1 = %.3f (%0.1fx chance)"
        % (chance, top1 / n, (top1 / n) / chance if chance else 0))
    if top1 / n > 0.5:
        verdict = "ROUTING WORKS -- real queries find their own chunk at %.0f%% top-1" % (100 * top1 / n)
    elif top5 / n > 0.5:
        verdict = ("ROUTING PARTIAL -- top-1 %.2f, top-5 %.2f. Needs a reranker or top-k reads."
                   % (top1 / n, top5 / n))
    else:
        verdict = ("ROUTING FAILS -- top-5 %.2f at %.2fx chance. State vectors do not carry "
                   "enough identity for content addressing." % (top5 / n, (top5 / n) / chance))
    say("      -> %s" % verdict)

    # ---- does a retrieved state change the output? ----
    say("\n== FEEDBACK: does a state_in actually change what the model says? ==")
    ids_prompt = enc.encode("他抬起头，看着远处的")
    x = torch.tensor([ids_prompt], device=DEV)
    with torch.no_grad():
        lg0, _ = model(x, None, state_in=None, return_state=True)
        base = lg0[0, -1]

        # feed the state of a chunk that has nothing to do with the prompt
        st_far = state_of(model, enc.encode(chunks[500]), T=512)
        lg1, _ = model(x, None, state_in=st_far, return_state=True)
        far = lg1[0, -1]

        # feed a zero state (control: should be identical or near-identical in effect)
        st_zero = [torch.zeros_like(s) if s is not None else None for s in st_far]
        lg2, _ = model(x, None, state_in=st_zero, return_state=True)
        zero = lg2[0, -1]

    d_far = float((far - base).abs().max())
    d_zero = float((zero - base).abs().max())
    same_argmax_far = int(far.argmax()) == int(base.argmax())
    same_argmax_zero = int(zero.argmax()) == int(base.argmax())
    say("   max|dlogit| with a real external state : %.4f  (argmax unchanged: %s)"
        % (d_far, same_argmax_far))
    say("   max|dlogit| with a zeroed state       : %.4f  (argmax unchanged: %s)"
        % (d_zero, same_argmax_zero))
    say("   -> %s"
        % ("the state DOES reach the output" if d_far > 1e-4
           else "the state does not reach the output (same failure as the wo_r zero-init bug)"))
    say("\n   NOTE: this model is untrained. A trained model would be expected to use the")
    say("   state far more sharply; what is being tested here is only that the path is live.")

    res = {"n_chunks": N_CHUNKS, "memory_MB": round(M.numel() * 4 / 1e6, 1),
           "routing": {"top1": round(top1 / n, 3), "top5": round(top5 / n, 3),
                       "top10": round(top10 / n, 3), "chance_top1": round(chance, 5),
                       "mean_sim_true": round(sum(sims_correct) / len(sims_correct), 3)},
           "control": {"top1": ctrl_top1 / 50,
                       "mean_best_sim": round(sum(ctrl_sims) / len(ctrl_sims), 3)},
           "verdict": verdict,
           "feedback": {"max_dlogit_real_state": round(d_far, 4),
                        "max_dlogit_zero_state": round(d_zero, 4),
                        "argmax_unchanged_real": same_argmax_far,
                        "path_live": bool(d_far > 1e-4)}}
    json.dump(res, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
