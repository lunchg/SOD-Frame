"""v2_n190_can_15m_learn_reasoning.py -- the minimal question, with the mistakes removed.

The plan is: teach the small model to reason by distilling Qwen, then continue training it.
Before spending days on that, one question has to be answered, and it is not "is distillation
good" -- it is  "can a 15.5M model learn to reason AT ALL".

Three earlier attempts (n171) failed, and every failure was mine, not the model's:

    1  y = x (no shift): the model learned to copy its input, loss 0.0006, output garbage
    2  trained from random init for 4000 steps: that is not distillation, that is pretraining,
       and 4000 steps cannot teach Chinese
    3  the answer appeared TWICE in the input (once in the fact, once in the trace), so the
       next-token objective never required finding it

The last one is the subtle one and it is worth stating plainly: with the answer already in the
input, "predict the next token" is satisfied by copying. The model learned "a digit goes here"
and put a frequent character instead, because it was never asked to locate the digit.

So this test is built to isolate exactly that:

    TASK        one-digit addition, 0-9 + 0-9. Qwen solves it at 1.000 (n167). It has a single
                canonical answer, so success is unambiguous.
    INPUT       "7+5=" and NOTHING ELSE. The answer is not in the input, so copying cannot
                work. This is the condition the earlier attempts lacked.
    STUDENT     initialized from ckpt_n152_refuse.pt (6000 trained steps), NOT from scratch.
    ARMS        trace-first  "7+5=先想 7 加 5，得 12。答案：12"
                answer-only  "7+5=12"
                The comparison is the point: if answer-only does as well, the trace adds
                nothing and the whole distillation idea is pointless.
    SPLIT       held out by PROBLEM (e.g. all pairs where a=7 never appear in training)

Success is stated before the run: the student has learned something if held-out exact
accuracy on unseen problems is above 0.3, given chance is 0.01 for a two-digit answer. Above
0.3 means the model is composing digits rather than reproducing a memorized table.

If it fails, that is a real answer too, and the report must say which mechanism failed:
no digit output at all (format), digits but wrong (no arithmetic), or right on seen / wrong
on unseen (memorized the table).
"""
import io
import json
import os
import random
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n190_learn_reasoning.json")
BASE_CKPT = os.path.join(RUNS, "ckpt_n152_refuse.pt")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def say(*a):
    print(*a, flush=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - s) / d, (c + s) / d)


def build_student(enc, seed=0):
    """the project's own model, loaded from the 6000-step checkpoint."""
    import sod_layer as SL
    from sod_v1_config import SODConfig
    torch.manual_seed(seed)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda()
    loaded = False
    if os.path.exists(BASE_CKPT):
        blob = torch.load(BASE_CKPT, map_location="cuda", weights_only=False)
        cur = m.state_dict()
        # a checkpoint from before the vocabulary grew has fewer rows; copy what exists
        for k, v in blob["model"].items():
            if k not in cur:
                continue
            if cur[k].shape == v.shape:
                cur[k] = v
            elif v.dim() == 2 and cur[k].dim() == 2 and cur[k].shape[1] == v.shape[1]:
                n = min(cur[k].shape[0], v.shape[0])
                cur[k][:n] = v[:n]
        m.load_state_dict(cur, strict=False)
        loaded = True
    return m, loaded


def main():
    import mixed_corpus
    import oc_enc
    import determinism as D
    D.make_deterministic(warn_only=True)
    D.seed_everything(0)

    enc = oc_enc.OCEncoder()
    say("vocab %d" % len(enc))

    # ---- problems: one-digit addition, held out by problem -------------------------
    allp = [(a, b, a + b) for a in range(10) for b in range(10)]
    rng = random.Random(0)
    # hold out every problem whose sum is >= 13, so the held-out set needs carrying
    train_p = [p for p in allp if p[2] < 13]
    held_p = [p for p in allp if p[2] >= 13]
    rng.shuffle(train_p)
    say("  problems: %d train / %d held-out (held-out needs carrying: sums >= 13)"
        % (len(train_p), len(held_p)))

    def trace_text(a, b, c):
        return "%d+%d=先算个位，%d 加 %d 得 %d。答案：%d" % (a, b, a, b, c, c)

    def plain_text(a, b, c):
        return "%d+%d=%d" % (a, b, c)

    T = 64
    def encode_example(a, b, c, with_trace):
        if with_trace:
            return enc.encode(trace_text(a, b, c)), enc.encode(trace_text(a, b, c))
        return enc.encode(plain_text(a, b, c)), enc.encode(plain_text(a, b, c))

    def train_arm(name, with_trace, steps=3000, B=8, lr=3e-4):
        m, loaded = build_student(enc)
        say("  [%s] loaded pretrained: %s | trainable all" % (name, loaded))
        opt = torch.optim.AdamW(m.parameters(), lr=lr, foreach=False)
        ce = torch.nn.CrossEntropyLoss(ignore_index=-100)
        m.train()
        rng2 = random.Random(1)
        losses = []
        t0 = time.time()
        for step in range(1, steps + 1):
            xs, ys = [], []
            for _ in range(B):
                a, b, c = train_p[rng2.randrange(len(train_p))]
                ids, _ = encode_example(a, b, c, with_trace)
                ids = ids[:T]
                if len(ids) < 3:
                    continue
                x = ids[:-1]
                y = ids[1:]
                # only train on the part after "=" so the model is not asked to reproduce
                # its own input -- that is what made n171's attempt learn copying
                eq = enc.encode("%d+%d=" % (a, b))
                mask = min(len(eq), len(y))
                y2 = [-100] * mask + y[mask:]
                xs.append(torch.tensor(x))
                ys.append(torch.tensor(y2))
            if not xs:
                continue
            L = max(len(t) for t in xs)
            X = torch.full((len(xs), L), enc.stoi["</s>"] if "</s>" in enc.stoi else 0,
                           dtype=torch.long)
            Y = torch.full((len(ys), L), -100, dtype=torch.long)
            for r, (t, u) in enumerate(zip(xs, ys)):
                X[r, :len(t)] = t
                Y[r, :len(u)] = u
            X, Y = X.cuda(), Y.cuda()
            lg, _ = m(X, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]), Y.reshape(-1))
            if not torch.isfinite(loss):
                opt.zero_grad()
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=False)
            opt.step()
            losses.append(float(loss.detach()))
            if step % 500 == 0:
                say("     step %4d  loss %.4f  %.0fs" % (step, sum(losses[-100:]) / min(100, len(losses)), time.time() - t0))
        m.eval()
        return m, losses

    def evaluate(m, problems, with_trace):
        hits = 0
        samples = []
        for a, b, c in problems:
            prompt = enc.encode("%d+%d=" % (a, b))
            cur = list(prompt)
            out = []
            for _ in range(12):
                x = torch.tensor([cur[-256:]], device="cuda")
                with torch.no_grad():
                    lg, _ = m(x, None, state_in=None, return_state=True)
                nxt = int(lg[0, -1].argmax())
                out.append(nxt)
                cur.append(nxt)
            txt = enc.decode(out)
            hit = ("答案：%d" % c) in txt or txt.strip().startswith(str(c))
            hits += int(hit)
            if len(samples) < 4:
                samples.append({"a": a, "b": b, "want": c, "got": txt[:40]})
        return hits, len(problems), samples

    results = {}
    for name, with_trace in (("trace", True), ("answer_only", False)):
        say("\n== arm: %s ==" % name)
        m, losses = train_arm(name, with_trace, steps=2500)
        say("  final loss %.4f" % (sum(losses[-100:]) / min(100, len(losses))))
        tr_h, tr_n, _ = evaluate(m, train_p[:40], with_trace)
        he_h, he_n, samples = evaluate(m, held_p, with_trace)
        say("  seen problems     %2d/%2d = %.3f" % (tr_h, tr_n, tr_h / tr_n))
        lo, hi = wilson(he_h, he_n)
        say("  HELD-OUT problems %2d/%2d = %.3f CI [%.3f,%.3f]"
            % (he_h, he_n, he_h / he_n, lo, hi))
        for s in samples:
            say("     %d+%d want %d -> %r" % (s["a"], s["b"], s["want"], s["got"]))
        results[name] = {"seen": round(tr_h / tr_n, 3),
                         "held": round(he_h / he_n, 3),
                         "held_ci": [round(lo, 3), round(hi, 3)],
                         "final_loss": round(sum(losses[-100:]) / min(100, len(losses)), 4),
                         "samples": samples}
        torch.save({"model": m.state_dict(), "steps": 2500},
                   os.path.join(RUNS, "ckpt_n190_%s.pt" % name))
        del m
        torch.cuda.empty_cache()

    # ---------------- verdict ----------------
    say("\n== reading ==")
    t_, a_ = results["trace"], results["answer_only"]
    say("  trace arm      seen %.2f held %.2f" % (t_["seen"], t_["held"]))
    say("  answer-only    seen %.2f held %.2f" % (a_["seen"], a_["held"]))
    say("  chance for a two-digit answer is 0.01; a model that memorises the training table")
    say("  shows high seen / low held.")
    best = max(t_["held"], a_["held"])
    if best > 0.3:
        verdict = ("THE 15.5M MODEL CAN LEARN THIS: held-out accuracy %.2f (trace %.2f, "
                   "answer-only %.2f) against a 0.01 chance. It is composing digits on "
                   "unseen problems, so distillation has something to work with."
                   % (best, t_["held"], a_["held"]))
    elif best > 0.05:
        verdict = ("PARTIAL: held-out %.2f (trace %.2f / answer-only %.2f). Above chance but "
                   "far from usable; the model is learning some structure, not arithmetic."
                   % (best, t_["held"], a_["held"]))
    else:
        reason = "no digits at all" if not any(str(s["want"]) in s["got"]
                                               for s in t_["samples"] + a_["samples"]) \
            else "digits but wrong"
        verdict = ("THE MODEL DOES NOT LEARN THIS IN 2500 STEPS (held-out %.2f, %s). Either "
                   "the capacity really is insufficient for one-digit addition, or the "
                   "optimisation needs a different schedule."
                   % (best, reason))
    say("  -> %s" % verdict)

    json.dump({"train_problems": len(train_p), "held_problems": len(held_p),
               "results": results, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
