"""Where does one training step's time actually go?

The P2.24 recipe does, per step:
  1 forward  on the prompt chunk(s)  (len ~15-21 -> 1 chunk of 50)
  + 1 forward PER ANSWER TOKEN, sequential through state  (2-3 of them)
  + 1 backward
So ~3-4 forwards per step, and 2-3 of them are strictly sequential.

This probe measures the split (prompt fwd / answer fwd / backward / optimiser) and
then measures the two candidate speedups:
  S1  answer tokens fed as ONE chunk (they are causal, so one call is enough)
  S2  batch B independent samples per step (does the state mechanism allow it?)

Everything here is wall-clock on this machine, torch.cuda.synchronize between phases.
"""
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_perf_1_steptime.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
CHUNK = 50
SIZE = dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)


def sync():
    torch.cuda.synchronize()


def main():
    dev = "cuda"
    torch.manual_seed(0)
    import sod_layer as SL
    from sod_v1_config import SODConfig
    import v2_p0_19_eval as EV

    cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZE)
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    m = SL.SODModel(cfg).to(dev).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, foreach=False)
    ce = torch.nn.CrossEntropyLoss()

    pids = EV.encode("计算 7 + 8。只输出数字。", EV.STOI)
    aids = EV.encode("15", EV.STOI)          # 2 tokens
    seq = list(aids) + [EV.EOS]              # 3 targets: 15 then EOS
    x = torch.tensor([pids], device=dev)
    say = lambda *a: print(*a, flush=True)

    say("== perf.1: one training step, decomposed ==")
    say("   prompt %d tokens (1 chunk), answer %d tokens -> %d extra forwards"
        % (len(pids), len(aids), len(seq) - 1))

    def step_original():
        st, last = None, None
        for s in range(0, x.shape[1], CHUNK):
            lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
            last = lg[:, -1]
        loss = ce(last, torch.tensor([aids[0]], device=dev))
        for i in range(len(seq) - 1):
            lg2, _ = m(torch.tensor([[seq[i]]], device=dev), None,
                       state_in=st, return_state=True)
            loss = loss + ce(lg2[:, -1], torch.tensor([seq[i + 1]], device=dev))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        return loss

    # ---- phase timing of the original recipe -------------------------
    def phase_timing(n=20):
        acc = {"prompt_fwd": 0.0, "answer_fwd": 0.0, "backward": 0.0, "opt": 0.0}
        for _ in range(3):
            step_original()
        for _ in range(n):
            sync(); t0 = time.time()
            st, last = None, None
            for s in range(0, x.shape[1], CHUNK):
                lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
                last = lg[:, -1]
            sync(); t1 = time.time()
            loss = ce(last, torch.tensor([aids[0]], device=dev))
            for i in range(len(seq) - 1):
                lg2, _ = m(torch.tensor([[seq[i]]], device=dev), None,
                           state_in=st, return_state=True)
                loss = loss + ce(lg2[:, -1], torch.tensor([seq[i + 1]], device=dev))
            sync(); t2 = time.time()
            opt.zero_grad(); loss.backward()
            sync(); t3 = time.time()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sync(); t4 = time.time()
            acc["prompt_fwd"] += t1 - t0
            acc["answer_fwd"] += t2 - t1
            acc["backward"] += t3 - t2
            acc["opt"] += t4 - t3
        return {k: round(v / n * 1e3, 2) for k, v in acc.items()}

    ph = phase_timing(20)
    total = sum(ph.values())
    say("   phase ms/step: %s" % ph)
    say("   total %.2f ms  -> prompt %.0f%% / answer %.0f%% / backward %.0f%% / opt %.0f%%"
        % (total, 100 * ph["prompt_fwd"] / total, 100 * ph["answer_fwd"] / total,
           100 * ph["backward"] / total, 100 * ph["opt"] / total))

    # ---- S1: answer tokens in ONE chunk ------------------------------
    def step_answer_chunk():
        st, last = None, None
        for s in range(0, x.shape[1], CHUNK):
            lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
            last = lg[:, -1]
        loss = ce(last, torch.tensor([aids[0]], device=dev))
        # all answer tokens in a single causal call: position i already has
        # tokens [ans0..ans_{i-1}] to its left, which is exactly what the
        # sequential loop computes one at a time.
        y = torch.tensor([seq[:-1]], device=dev)          # [ans0, ans1]
        lg2, _ = m(y, None, state_in=st, return_state=True)
        for i in range(len(seq) - 1):
            loss = loss + ce(lg2[:, i], torch.tensor([seq[i + 1]], device=dev))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        return loss

    # equivalence check first: same weights -> same loss
    torch.manual_seed(0)
    a = float(step_original().detach())
    torch.manual_seed(0)
    b = float(step_answer_chunk().detach())
    say("\n   S1 equivalence: loss %.6f vs %.6f  (rel diff %.2e)"
        % (a, b, abs(a - b) / max(abs(a), 1e-9)))

    def timeit(fn, n=20, warm=3):
        for _ in range(warm):
            fn()
        sync(); t0 = time.time()
        for _ in range(n):
            fn()
        sync()
        return (time.time() - t0) / n * 1e3

    t_orig = timeit(step_original)
    t_s1 = timeit(step_answer_chunk)
    say("   wall ms/step: original %.1f  ->  answer-chunked %.1f  (%.2fx)"
        % (t_orig, t_s1, t_orig / t_s1))

    out = {"phase_ms": ph, "phase_total_ms": round(total, 2),
           "s1_loss_orig": a, "s1_loss_chunk": b,
           "s1_rel_diff": abs(a - b) / max(abs(a), 1e-9),
           "wall_orig_ms": round(t_orig, 1), "wall_s1_ms": round(t_s1, 1),
           "speedup_s1": round(t_orig / t_s1, 2)}

    # ---- S2: batch B independent samples ----------------------------
    say("\n== perf.2: can B samples share one step? (state mechanism) ==")
    pairs = [(a_, b_) for a_ in range(1, 11) for b_ in range(1, 11)]
    sample = pairs[:8]

    def batch_step(B, chunked_answer=True):
        ps, as_ = [], []
        for a_, b_ in sample[:B]:
            p = EV.encode("计算 %d + %d。只输出数字。" % (a_, b_), EV.STOI)
            t = EV.encode(str(a_ + b_), EV.STOI) + [EV.EOS]
            ps.append(p); as_.append(t)
        L = max(len(p) for p in ps)
        xt = torch.full((B, L), EV.STOI["<UNK>"], dtype=torch.long, device=dev)
        for i, p in enumerate(ps):
            xt[i, :len(p)] = torch.tensor(p, device=dev)
        A = max(len(t) for t in as_)
        yt = torch.full((B, A), EV.EOS, dtype=torch.long, device=dev)
        for i, t in enumerate(as_):
            yt[i, :len(t)] = torch.tensor(t, device=dev)

        st, last = None, None
        for s in range(0, L, CHUNK):
            lg, st = m(xt[:, s:s + CHUNK], None, state_in=st, return_state=True)
            last = lg[:, -1]
        loss = ce(last, yt[:, 0])
        if chunked_answer:
            lg2, _ = m(yt[:, :-1], None, state_in=st, return_state=True)
            for i in range(A - 1):
                loss = loss + ce(lg2[:, i], yt[:, i + 1])
        else:
            for i in range(A - 1):
                lg2, _ = m(yt[:, i:i + 1], None, state_in=st, return_state=True)
                loss = loss + ce(lg2[:, -1], yt[:, i + 1])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        return loss

    say("   %5s %12s %12s %10s" % ("B", "ms/step", "ms/sample", "samples/s"))
    batch_rows = []
    for B in (1, 2, 4, 8):
        try:
            ms = timeit(lambda B=B: batch_step(B), n=15, warm=3)
            row = {"B": B, "ms_step": round(ms, 1),
                   "ms_per_sample": round(ms / B, 2),
                   "samples_per_s": round(B / (ms / 1e3), 1),
                   "peak_MB": round(torch.cuda.max_memory_reserved() / 1e6)}
            say("   %5d %12.1f %12.2f %10.1f   peakR %d MB"
                % (B, ms, ms / B, B / (ms / 1e3), row["peak_MB"]))
            batch_rows.append(row)
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        except torch.cuda.OutOfMemoryError as e:
            say("   %5d  OOM" % B)
            torch.cuda.empty_cache()
            batch_rows.append({"B": B, "oom": True})

    out["batch"] = batch_rows
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
