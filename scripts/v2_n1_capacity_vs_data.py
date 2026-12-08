"""N1: capacity vs data vs inductive bias -- on P2.24's exact S2 split.

The question N1 asks is:
  "P2.24 S2 gave train 0.700 / test 0.200. Is the remaining 30% train error a
   capacity limit, a schedule limit, or does the architecture simply not encode
   the rule?"

Design (every cell is one trained model; the protocol is P2.24 verbatim):

  parts            train on                    eval on                  what it answers
  -------------------------------------------------------------------------------------
  GAUGE enc         --                         100 pairs                tok/decode round-trip
  GAUGE chance      nothing (random init)      S2 test                 the chance level
  GAUGE all (pos.)  all 100 pairs              all 100 pairs           1) can this recipe
                                                                        ever reach high acc?
  MAIN  S2 x steps  S2 train (50)              S2 train + S2 test      full cycle at each
                                                                        length: does more
                                                                        training move test?
  MAIN  S2 x size   S2 train (50)              S2 train + S2 test      does capacity move it?

Why the positive control is mandatory: E2/E5 were both "the instrument was not
validated". If the recipe cannot reach ~1.0 on data it has literally seen, then
every S2 number is uninterpretable and must not be reported as a capability gap.

Caveat recorded in the output: STEPS also sets the OneCycle total, so "more steps"
is "same recipe run through a longer cycle", not "extra steps on a finished model".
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
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n1_capacity_vs_data.json")
PARTIAL = os.path.join(RUNS, "v2_n1_capacity_vs_data.partial.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
CHUNK = 50

SIZES = {
    # P2.24's model, verbatim
    "anchor_12M": dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3),
    "mid_30M": dict(d_model=512, n_layers=8, n_heads=8, d_state=96, slots=6, K=4, sea_every_n=3),
    "big_67M": dict(d_model=768, n_layers=8, n_heads=12, d_state=128, slots=8, K=4, sea_every_n=3),
}

# (cell name, size, data part, steps)
CELLS = [
    ("anchor_Sall_1200_poscontrol", "anchor_12M", "all", 1200),
    ("anchor_S2_1200_reproduce", "anchor_12M", "s2", 1200),
    ("anchor_S2_600", "anchor_12M", "s2", 600),
    ("anchor_S2_2400", "anchor_12M", "s2", 2400),
    ("mid_S2_2400", "mid_30M", "s2", 2400),
    ("big_S2_2400", "big_67M", "s2", 2400),
]


def build_data(EV):
    """P2.24's pairs + S2 split, reproduced with the same seed."""
    torch.manual_seed(0)
    random.seed(0)
    pairs = [(a, b) for a in range(1, 11) for b in range(1, 11)]
    random.shuffle(pairs)

    def make(pair_list):
        out = []
        for a, b in pair_list:
            prompt = "计算 %d + %d。只输出数字。" % (a, b)
            pids = EV.encode(prompt, EV.STOI)
            aids = EV.encode(str(a + b), EV.STOI)
            if len(pids) >= 8 and 1 <= len(aids) <= 3:
                out.append((pids, aids, str(a + b), (a, b)))
        return out

    firsts = sorted({a for a, _ in pairs})
    half = len(firsts) // 2
    tr_first = set(firsts[:half])
    s2_tr = [(a, b) for a, b in pairs if a in tr_first]
    s2_te = [(a, b) for a, b in pairs if a not in tr_first]
    return make(s2_tr), make(s2_te), make(pairs)


def make_model(dev, size_key):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZES[size_key])
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    return SL.SODModel(cfg).to(dev).train()


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    say = lambda *a: print(*a, flush=True)

    import v2_p0_19_eval as EV
    import sod_layer as SL
    from sod_v1_config import SODConfig

    s2_tr, s2_te, allp = build_data(EV)
    say("== N1: capacity vs data vs inductive bias (P2.24 S2 protocol) ==")
    say("   S2 train %d pairs / S2 test %d pairs / all %d"
        % (len(s2_tr), len(s2_te), len(allp)))
    say("   S2 train first operands: %s" % sorted({p[3][0] for p in s2_tr}))
    say("   S2 test  first operands: %s" % sorted({p[3][0] for p in s2_te}))

    # ---------------- G1: instrument self-check, cheap ---------------
    gauges = {}
    rt_bad = [(p[2], "".join(EV.TOKS[i] for i in p[1])) for p in allp
              if "".join(EV.TOKS[i] for i in p[1]) != p[2]]
    gauges["G1_tokenizer_roundtrip_bad"] = len(rt_bad)
    say("   G1 tokenizer round-trip: %d/%d bad %s"
        % (len(rt_bad), len(allp), rt_bad[:3] if rt_bad else ""))

    # ---------------- G2: chance level (random init, no training) ----
    ce = torch.nn.CrossEntropyLoss()

    def gen(m, ids, max_new=3):
        st = None
        x = torch.tensor([ids], device=dev)
        with torch.no_grad():
            for s in range(0, x.shape[1], CHUNK):
                lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
                last = lg[:, -1]
            out, cur = [], last
            for _ in range(max_new):
                nx = int(cur[0].argmax())
                if nx == EV.EOS or nx in (0, 1):
                    break
                out.append(nx)
                lg2, _ = m(torch.tensor([[nx]], device=dev), None, state_in=st,
                           return_state=True)
                cur = lg2[:, -1]
        return "".join(EV.TOKS[i] for i in out if 0 <= i < len(EV.TOKS))

    def accuracy(m, rows):
        m.eval()
        ok = sum(1 for p, a, ans, _ in rows if gen(m, p).strip() == ans.strip())
        m.train()
        return ok / len(rows), ok

    m0 = make_model(dev, "anchor_12M")
    acc0, ok0 = accuracy(m0, s2_te)
    gauges["G2_chance_test_acc"] = round(acc0, 3)
    say("   G2 random-init model on S2 test: %.3f (%d/%d)  <- chance level"
        % (acc0, ok0, len(s2_te)))
    del m0
    torch.cuda.empty_cache()

    results = {"note": "protocol = v2_p2_24_combo_split.py verbatim; STEPS also sets the "
                       "OneCycle total_steps, so longer = full longer cycle",
               "splits": {"s2_train": len(s2_tr), "s2_test": len(s2_te), "all": len(allp)},
               "gauges": gauges, "cells": []}
    json.dump(results, io.open(PARTIAL, "w", encoding="utf-8"), indent=1)

    # ---------------- main cells ----------------
    say("\n   %-32s %8s %9s %8s %8s %8s %8s"
        % ("cell", "params", "steps", "sec", "train", "test", "loss"))
    for name, size_key, part, steps in CELLS:
        t0 = time.time()
        torch.manual_seed(0)
        random.seed(0)
        m = make_model(dev, size_key)
        nparam = sum(p.numel() for p in m.parameters())
        lr = 1e-4
        opt = torch.optim.AdamW(m.parameters(), lr=lr, foreach=False)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                                    pct_start=0.1)

        tr = s2_tr if part == "s2" else allp
        ho = s2_te if part == "s2" else allp
        eval_tr = s2_tr if part == "s2" else allp

        def loss_of(pids, aids):
            x = torch.tensor([pids], device=dev)
            st = None
            for s in range(0, x.shape[1], CHUNK):
                lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
                last = lg[:, -1]
            loss = ce(last, torch.tensor([aids[0]], device=dev))
            seq = list(aids) + [EV.EOS]
            for i in range(len(seq) - 1):
                lg2, _ = m(torch.tensor([[seq[i]]], device=dev), None, state_in=st,
                           return_state=True)
                loss = loss + ce(lg2[:, -1], torch.tensor([seq[i + 1]], device=dev))
            return loss

        hist = []
        for step in range(steps):
            pids, aids, _, _ = tr[step % len(tr)]
            loss = loss_of(pids, aids)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sched.step()
            hist.append(float(loss))
            if (step + 1) % 300 == 0:
                say("      [%s] step %4d  loss %.4f"
                    % (name, step + 1, sum(hist[-100:]) / len(hist[-100:])))
        tail = sum(hist[-100:]) / len(hist[-100:])

        acc_tr, ok_tr = accuracy(m, eval_tr)
        acc_ho, ok_ho = accuracy(m, ho)
        cell = {"cell": name, "size": size_key, "params_M": round(nparam / 1e6, 2),
                "data": part, "steps": steps,
                "sec": round(time.time() - t0, 1),
                "loss_tail100": round(tail, 4),
                "train_acc": round(acc_tr, 3), "train_ok": ok_tr, "train_n": len(eval_tr),
                "test_acc": round(acc_ho, 3), "test_ok": ok_ho, "test_n": len(ho),
                "peak_reserved_MB": round(torch.cuda.max_memory_reserved() / 1e6)}
        results["cells"].append(cell)
        say("   %-32s %7.1fM %9d %8.0f %8.3f %8.3f %8.4f"
            % (name, nparam / 1e6, steps, cell["sec"], cell["train_acc"],
               cell["test_acc"], tail))
        json.dump(results, io.open(PARTIAL, "w", encoding="utf-8"), indent=1)
        del m, opt, sched
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    json.dump(results, io.open(OUT, "w", encoding="utf-8"), indent=1)
    if os.path.exists(PARTIAL):
        os.remove(PARTIAL)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
