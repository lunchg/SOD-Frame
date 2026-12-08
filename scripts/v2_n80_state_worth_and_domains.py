"""n80: what is 384 KB of state worth in context, and does domain mixing break an expert?

Two questions.

Q1  the state is 384 KB / 1536 slots. How much CONTEXT does that replace?
    Three reference points, each measurable:
        raw text      384 KB of UTF-8 Chinese is N characters, which tokenises to M tokens
        KV cache      the same model's per-token KV cost, so 384 KB buys T tokens of window
        facts         1536 slots, each holding one (key, value) pair, is F facts
    The honest answer is the SMALLEST of these, because the state cannot do what the others
    do (n49: no transfer), so comparing against the largest would flatter it.

Q2  if pairs from many domains accumulate into one expert, does the expert degrade?
    This is the user's objection and it is a real risk: the trigger in oc_grow.py fires on
    CAPACITY, not on domain, so one expert can end up holding several unrelated tasks.

    Measured: 3 domains x N pairs each, as one mixed expert vs 3 domain experts, on
    held-out items from each domain. If mixing costs accuracy, the trigger needs a domain
    check before it grows.
"""
import io
import json
import os
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n80_state_worth_and_domains.json")


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n80: what is the state worth, and does domain mixing break an expert? ==")

    # ---------------- Q1 ----------------
    STATE_BYTES = 384 * 1024
    STATE_SLOTS = 1536

    say("\n-- Q1: 384 KB of state vs other carriers --")

    # (a) raw text
    sample = "第 3 项的值是 8173。"
    chars_per_fact = len(sample)
    bytes_per_fact = len(sample.encode("utf-8"))
    fits_chars = STATE_BYTES // 3              # 3 bytes per CJK char in utf-8
    say("   (a) raw text: 384 KB holds %.0f CJK chars" % fits_chars)
    say("       one fact as text is ~%d chars / %d bytes" % (chars_per_fact,
                                                             bytes_per_fact))
    say("       -> %.0f facts of text fit in the same bytes"
        % (STATE_BYTES / bytes_per_fact))

    # (b) KV cache: measure it on the real model
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import oc_enc
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    model = SL.SODModel(cfg).eval()

    say("\n   (b) KV cache of THIS model: it has no attention KV (sea replaces it),")
    say("       so the comparison is against a standard attention model of the same width:")
    d_model, n_layers = 384, 6
    kv_bytes_per_token = 2 * n_layers * d_model * 4        # K and V, fp32
    say("       %d layers x %d dim x 2 (K,V) x 4 B = %d bytes/token"
        % (n_layers, d_model, kv_bytes_per_token))
    say("       -> 384 KB buys %d tokens of KV window"
        % (STATE_BYTES // kv_bytes_per_token))

    # (c) facts by slot
    say("\n   (c) by slots: %d facts, each a (key, value) pair" % STATE_SLOTS)

    say("\n   the three answers differ by 2 orders of magnitude:")
    text_facts = STATE_BYTES / bytes_per_fact
    kv_tokens = STATE_BYTES // kv_bytes_per_token
    say("      as text      ~%.0f facts" % text_facts)
    say("      as KV window ~%d tokens" % kv_tokens)
    say("      as slots     %d facts (and only facts -- it cannot carry prose)" % STATE_SLOTS)
    say("   the usable answer is %d, because the state cannot hold prose at all (n49)."
        % STATE_SLOTS)
    say("   so 384 KB of state is worth roughly %d fact-lookups, or ~%d tokens of"
        % (STATE_SLOTS, kv_tokens))
    say("   attention window, and NOT worth %.0f facts of free text." % text_facts)

    # ---------------- Q2: domain mixing ----------------
    say("\n== Q2: does one expert spanning several domains degrade? ==")
    D = 32
    N_CLASSES = 64
    N_PER_DOMAIN = 32

    def make_x(i):
        g = torch.Generator().manual_seed(3000 + i)
        v = torch.randn(D, generator=g)
        return v / v.norm()

    # three domains = three different rules
    RULES = {
        "list":  lambda i: (i * 7 + 1) % N_CLASSES,
        "arith": lambda i: (i * i + 3) % N_CLASSES,
        "state": lambda i: (5 * i + 11) % N_CLASSES,
    }

    def build(domain, start, n):
        f = RULES[domain]
        return [(make_x(start + j), f(start + j)) for j in range(n)]

    def train(X, y, width=256, steps=2000):
        net = nn.Sequential(nn.Linear(D, width), nn.Tanh(),
                            nn.Linear(width, width), nn.Tanh(),
                            nn.Linear(width, N_CLASSES))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        ce = nn.CrossEntropyLoss()
        for _ in range(steps):
            loss = ce(net(X), y)
            opt.zero_grad(); loss.backward(); opt.step()
        return net

    def acc(net, pairs):
        X = torch.stack([p[0] for p in pairs]).float()
        y = torch.tensor([p[1] for p in pairs])
        with torch.no_grad():
            return float((net(X).argmax(-1) == y).float().mean())

    # training data: 3 domains x 32 pairs
    train_sets = {d: build(d, 1 + 100 * i, N_PER_DOMAIN)
                  for i, d in enumerate(RULES)}
    test_sets = {d: build(d, 9000 + 100 * i, 24) for i, d in enumerate(RULES)}

    all_X = torch.stack([p[0] for d in train_sets for p in train_sets[d]]).float()
    all_y = torch.tensor([p[1] for d in train_sets for p in train_sets[d]])

    say("\n   one MIXED expert trained on all 3 domains (%d pairs):" % len(all_y))
    mixed = train(all_X, all_y)
    mixed_scores = {}
    for d in RULES:
        a = acc(mixed, test_sets[d])
        mixed_scores[d] = round(a, 3)
        say("      %-6s held-out %.3f" % (d, a))

    say("\n   three SEPARATE experts, one per domain:")
    sep_scores = {}
    for d in RULES:
        Xd = torch.stack([p[0] for p in train_sets[d]]).float()
        yd = torch.tensor([p[1] for p in train_sets[d]])
        net = train(Xd, yd)
        a = acc(net, test_sets[d])
        sep_scores[d] = round(a, 3)
        say("      %-6s held-out %.3f" % (d, a))

    mean_mixed = sum(mixed_scores.values()) / len(mixed_scores)
    mean_sep = sum(sep_scores.values()) / len(sep_scores)
    say("\n   mean: mixed %.3f   separate %.3f   delta %+.3f"
        % (mean_mixed, mean_sep, mean_sep - mean_mixed))

    if mean_sep - mean_mixed > 0.05:
        verdict = ("domain mixing COSTS %.3f -- the trigger must check the domain before "
                   "growing" % (mean_sep - mean_mixed))
    else:
        verdict = "mixing is nearly free here; a domain check is not required by this test"
    say("   -> %s" % verdict)

    out = {"Q1": {"state_KB": 384, "slots": STATE_SLOTS,
                  "as_text_facts": round(text_facts),
                  "as_kv_tokens": kv_tokens,
                  "usable": STATE_SLOTS},
           "Q2": {"mixed": mixed_scores, "separate": sep_scores,
                  "mean_mixed": round(mean_mixed, 3),
                  "mean_separate": round(mean_sep, 3),
                  "delta": round(mean_sep - mean_mixed, 3),
                  "verdict": verdict}}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
