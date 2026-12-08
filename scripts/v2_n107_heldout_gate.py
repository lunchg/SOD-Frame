"""n107: is n106's 0.1487 real generalisation, or in-sample memorisation?

n106 reported exact next-token acc 0.1487 after 2000 steps. But its evaluation
used positions 0..12935 while training covered positions 0..129935 -- the test
set WAS the training set. Worse, the corpus is a novel: 200k chars is one story,
so a 12M model can literally memorise it.

This script separates the three questions:
  IN-SAMPLE   the same region n106 measured (reproduces 0.1487 if the protocol is right)
  HELDOUT-A   a region 30 MB into the file -- different story, never trained on
  HELDOUT-B   a region 600 MB into the file -- different story, never trained on

And adds the baseline n106 lacked: `random = 1/8618` is not the right floor for
Chinese. The single most frequent token alone scores higher. Any claim of
"learning" must beat that number, not 1/8618.
"""
import io
import json
import os
import sys
import time
from collections import Counter

import torch

ROOT = r"D:\SeaCoT"
OUT = os.path.join(ROOT, "runs", "v2_n107_heldout_gate.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def say(*a):
    print(*a, flush=True)


def read_region(path, skip_bytes, nbytes):
    """Read a byte range and decode it. Byte offsets are far apart, so regions
    cannot overlap -- the point of the experiment."""
    with io.open(path, "rb") as fh:
        fh.seek(skip_bytes)
        raw = fh.read(nbytes)
    return raw.decode("utf-8", errors="replace")


def main(steps=4000, chunk=64, nchunks=64):
    import oc_enc
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    V = len(enc)
    torch.manual_seed(0)

    # ---- corpus regions ----
    train_text = read_region(CORPUS, 0, 400_000).encode("utf-8")[:200_000].decode(
        "utf-8", errors="replace")
    say("   train slice : %d chars from offset 0" % len(train_text))
    ids_train = enc.encode(train_text)
    say("   train tokens: %d" % len(ids_train))

    eval_sets = {}
    # in-sample: exactly n106's measurement region (positions 0..12935)
    eval_sets["IN-SAMPLE"] = ids_train[: chunk * nchunks + 1]
    # held out, far apart, never in the training slice
    for name, off in (("HELDOUT-A", 30_000_000), ("HELDOUT-B", 600_000_000)):
        t = read_region(CORPUS, off, 400_000)
        ids = enc.encode(t)
        eval_sets[name] = ids[: chunk * nchunks + 1]
        say("   %s: %d chars -> %d tokens (offset %d)" % (name, len(t), len(ids), off))

    # ---- baselines: nothing to do with the model ----
    uni = Counter(ids_train)
    top_tok, top_n = uni.most_common(1)[0]
    say("\n   baseline: most frequent training token id %d (n=%d, %.2f%% of train)"
        % (top_tok, top_n, 100.0 * top_n / len(ids_train)))
    baselines = {}
    for name, ids in eval_sets.items():
        ys = [ids[i + 1] for i in range(len(ids) - 1)]
        baselines[name] = sum(1 for y in ys if y == top_tok) / max(1, len(ys))
        say("   %-10s unigram-argmax baseline acc = %.4f" % (name, baselines[name]))

    # ---- model, identical config to n106 ----
    cfg = SODConfig(vocab_size=V, grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    model = SL.SODModel(cfg).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
    ce = torch.nn.CrossEntropyLoss()

    @torch.no_grad()
    def measure(ids):
        """exact next-token hit rate + mean loss, same protocol as n106"""
        model.eval()
        hit = tot = 0
        L = 0.0
        nb = 0
        for i in range(nchunks):
            s = i * (chunk + 1)
            if s + chunk + 1 > len(ids):
                break
            x = torch.tensor([ids[s:s + chunk]], device="cuda")
            y = torch.tensor([ids[s + 1:s + chunk + 1]], device="cuda")
            lg, _ = model(x, None, state_in=None, return_state=True)
            pred = lg[0].argmax(-1)
            hit += int((pred == y).sum())
            tot += y.numel()
            L += float(ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)))
            nb += 1
        model.train()
        return hit / max(1, tot), L / max(1, nb)

    def report(tag):
        row = {}
        say("\n   --- %s ---" % tag)
        for name in ("IN-SAMPLE", "HELDOUT-A", "HELDOUT-B"):
            acc, loss = measure(eval_sets[name])
            row[name] = {"acc": round(acc, 4), "loss": round(loss, 4),
                         "baseline_unigram": round(baselines[name], 4)}
            say("   %-10s acc %.4f (baseline %.4f, lift %+.4f)  loss %.3f"
                % (name, acc, baselines[name], acc - baselines[name], loss))
        return row

    hist = {"step0": report("before training")}

    t0 = time.time()
    losses = []
    for step in range(1, steps + 1):
        s = (step * (chunk + 1)) % max(1, len(ids_train) - chunk - 1)
        x = torch.tensor([ids_train[s:s + chunk]], device="cuda")
        y = torch.tensor([ids_train[s + 1:s + chunk + 1]], device="cuda")
        lg, _ = model(x, None, state_in=None, return_state=True)
        loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if step % 1000 == 0:
            say("\n   [step %d] train loss %.4f  (%.0fs)"
                % (step, sum(losses[-100:]) / 100, time.time() - t0))
            hist["step%d" % step] = report("after %d steps" % step)

    # ---- verdict, with the baseline as the floor ----
    say("\n== reading ==")
    last = hist["step%d" % steps]
    ins = last["IN-SAMPLE"]["acc"]
    a = last["HELDOUT-A"]["acc"]
    b = last["HELDOUT-B"]["acc"]
    base = last["HELDOUT-A"]["baseline_unigram"]
    say("   n106 reported 0.1487 on a region it also trained on.")
    say("   in-sample %.4f | heldout-A %.4f | heldout-B %.4f | unigram baseline %.4f"
        % (ins, a, b, base))
    lift = min(a, b) - base
    if lift > 0.02:
        verdict = ("GENERALISES -- held-out beats the unigram floor by %+.4f. "
                   "the 5.6h pretraining is justified." % lift)
    elif lift > 0.0:
        verdict = ("WEAK -- held-out is barely above the unigram floor (%+.4f). "
                   "the head works but 2000/4000 steps teach mostly frequency." % lift)
    else:
        verdict = ("IN-SAMPLE ONLY -- held-out does not beat the unigram floor "
                   "(%+.4f); 0.1487 was memorisation of a single novel." % lift)
    say("   -> %s" % verdict)

    res = {"steps": steps, "regions": hist, "baselines": baselines,
           "top_token": int(top_tok), "verdict": verdict,
           "train_tokens": len(ids_train)}
    json.dump(res, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)
    return res


if __name__ == "__main__":
    main()
