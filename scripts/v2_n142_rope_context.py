"""n142: is the ~96-char context limit caused by the missing position encoding?

n141 measured how much context the model can USE, by generation rather than by a paired
log-probability statistic:

    context  32 chars   gap +0.019 (4000 steps)   -0.006 (20000 steps)
    context  96 chars   gap +0.044                +0.069
    context 384 chars   gap +0.031                +0.038

The limit peaks at 96 chars and gets WORSE at 384. That shape has a mechanism candidate:
SODModel defaults to rope_theta = 0, i.e. NO position encoding. Without it, attention is
permutation-blind -- it sees which tokens are present but weakly which came first, so the
longer the lead-in the harder it is to tell what follows what. sod_v1_config documents
this as the reason the option exists at all ("rope_theta <= 0 关闭；10000 为 Llama 式标准 RoPE").

So train two arms, identical except for rope_theta, and re-run n141's instrument:

    if the 384-char gap rises toward the 96-char gap -> the limit was positional, and
        longer context becomes worth buying
    if both arms keep the same plateau -> position encoding is not the constraint, and
        the limit is something else (capacity, vocabulary granularity, training budget)

Also reports where the model puts its attention (entropy of the token attention) if easy,
because a model that attends uniformly is not "using" any context regardless of length.

Cost: 2 arms x 3000 steps. On this card that is ~8 minutes per arm at the measured 400
steps/min, so ~16 minutes.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n142_rope_context.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
STEPS = 3000
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def say(*a):
    print(*a, flush=True)


def read_ids(enc, nchars, offset):
    with io.open(CORPUS, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(int(nchars * 3.2))
    for cut in range(4):
        try:
            return torch.tensor(enc.encode(raw[:len(raw) - cut].decode("utf-8")),
                                dtype=torch.long)
        except UnicodeDecodeError:
            continue
    return torch.tensor(enc.encode(raw.decode("utf-8", errors="replace")), dtype=torch.long)


def build(enc, rope_theta=0.0, seed=1):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    torch.manual_seed(seed)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    cfg.rope_theta = rope_theta
    return SL.SODModel(cfg).cuda(), cfg


def train(model, ids, steps, T=128, B=8, lr=3e-4, label=""):
    ntile = len(ids) // (T + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
    ce = torch.nn.CrossEntropyLoss()
    model.train()
    acc = []
    t0 = time.time()
    for step in range(1, steps + 1):
        offs = (torch.randint(0, max(1, ntile - B), (B,)) * (T + 1)).tolist()
        x = torch.stack([ids[o:o + T] for o in offs]).cuda()
        y = torch.stack([ids[o + 1:o + T + 1] for o in offs]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        acc.append(float(loss.detach()))
        if step % 500 == 0:
            el = time.time() - t0
            say("      [%s] %4d/%d loss %.4f  %.0fs (%.0f steps/min)"
                % (label, step, steps, sum(acc[-100:]) / min(100, len(acc)),
                   el, step / el * 60))
    return sum(acc[-100:]) / min(100, len(acc))


@torch.no_grad()
def greedy(model, prompt_ids, n_gen=16):
    ids = list(prompt_ids)
    out = []
    for _ in range(n_gen):
        x = torch.tensor([ids[-256:]], device="cuda")
        lg, _ = model(x, None, state_in=None, return_state=True)
        nxt = int(lg[0, -1].argmax())
        out.append(nxt)
        ids.append(nxt)
    return out


def measure_use(model, enc, text, ctx_chars, n_probe=18):
    """n141's instrument: exact agreement of generation, with vs without context"""
    with_c = without_c = 0
    total = 0
    for i in range(n_probe):
        start = 1500 + i * 640
        seg = text[start:start + ctx_chars + 20]
        if len(seg) < ctx_chars + 20:
            break
        ctx = enc.encode(seg[:ctx_chars])
        tgt = enc.encode(seg[ctx_chars:ctx_chars + 20])
        g = greedy(model, ctx, n_gen=16)
        bare = ctx[-4:] if len(ctx) >= 4 else ctx
        g0 = greedy(model, bare, n_gen=16)
        with_c += sum(1 for a, b in zip(g[:8], tgt[:8]) if a == b)
        without_c += sum(1 for a, b in zip(g0[:8], tgt[:8]) if a == b)
        total += 8
    if total == 0:
        return None
    return {"with": with_c / total, "without": without_c / total,
            "gap": (with_c - without_c) / total}


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("vocab %d | %s | %d steps per arm" % (V, torch.cuda.get_device_name(0), STEPS))

    ids = read_ids(enc, 6_000_000, 0)
    say("train tokens %d" % len(ids))
    text = read_ids(enc, 200_000, 30_000_000)
    text = enc.decode(text.tolist())
    say("probe text %d chars" % len(text))

    results = {}
    for label, theta in (("no position enc", 0.0), ("RoPE theta=10000", 10000.0)):
        say("\n== %s ==" % label)
        model, cfg = build(enc, rope_theta=theta, seed=1)
        final = train(model, ids, STEPS, label=label)
        model.eval()
        row = {"final_loss": round(final, 4)}
        for ctx in (32, 96, 384, 768):
            m = measure_use(model, enc, text, ctx)
            if m is None:
                continue
            row["ctx_%d" % ctx] = {"with": round(m["with"], 3),
                                   "without": round(m["without"], 3),
                                   "gap": round(m["gap"], 3)}
            say("   ctx %3d chars | exact-match %.3f (no-ctx %.3f) | gap %+.3f"
                % (ctx, m["with"], m["without"], m["gap"]))
        results[label] = row
        torch.save({"model": model.state_dict(), "steps": STEPS, "vocab": V,
                    "rope_theta": theta},
                   os.path.join(RUNS, "ckpt_n142_%s.pt"
                                % ("rope" if theta > 0 else "nopos")))
        del model
        torch.cuda.empty_cache()

    # ---------------- verdict ----------------
    say("\n== reading ==")
    say("   the question is whether position encoding RAISES THE CEILING, i.e. whether the")
    say("   gap at long context comes up toward the gap at short context.")
    nopos = results.get("no position enc", {})
    rope = results.get("RoPE theta=10000", {})
    say("   %-18s %-9s %s" % ("arm", "ctx", "gap"))
    for lab, row in results.items():
        for k, v in row.items():
            if k.startswith("ctx_"):
                say("   %-18s %-9s %+.3f" % (lab, k, v["gap"]))

    def best_long(row):
        vals = [(k, v["gap"]) for k, v in row.items() if k.startswith("ctx_")]
        if not vals:
            return 0.0
        return max(g for _, g in vals)

    gain = best_long(rope) - best_long(nopos)
    say("\n   best gap without position encoding: %+.3f" % best_long(nopos))
    say("   best gap with RoPE:                %+.3f" % best_long(rope))
    if gain > 0.05:
        verdict = ("POSITION ENCODING RAISES THE CEILING (+%.3f). The ~96-char limit was "
                   "positional, so buying longer context is now worthwhile." % gain)
    elif gain > 0.01:
        verdict = ("POSITION ENCODING HELPS A LITTLE (+%.3f). The limit is partly "
                   "positional and partly something else." % gain)
    else:
        verdict = ("POSITION ENCODING DOES NOT RAISE THE CEILING (%+.3f). The ~96-char "
                   "limit is not a position problem, so longer context is not bought by "
                   "adding RoPE; the constraint is elsewhere." % gain)
    say("   -> %s" % verdict)

    json.dump({"results": results, "best_nopos": round(best_long(nopos), 3),
               "best_rope": round(best_long(rope), 3), "gain": round(gain, 3),
               "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
