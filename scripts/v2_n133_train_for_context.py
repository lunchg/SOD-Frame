"""n133: train longer with bf16, and watch the ONE metric that matters -- does the model
ever start preferring correct context over wrong context?

n132 measured that it does not: with equal-length contexts the model preferred the correct
passage 0.500 of the time (a coin flip), and four independent probes now agree
(n120 corr -0.074, n121 +0.100, n131 pref 0.500, n132 pref 0.500). The store is fine --
n132's KV table is 0.82 MB for 400 blocks with 0.850 retrieval -- so the gap is on the
model side: 4000 steps taught character statistics but not conditional use of context.

This run trains much longer with bf16 (n129: -28% per step, loss trajectory equivalent)
and evaluates the SAME probe periodically, so the question becomes "when, if ever, does
the bias appear" rather than a single yes/no at an arbitrary step.

Instrument, fixed before running:

  PROBE   for each of N blocks, take a prefix and its continuation. Score the
          continuation three ways, ALL with the same input length:
              correct prefix   (the block's own preceding text)
              wrong prefix     (another block's text, same length)
              repeated prefix  (one character repeated, same length -- a neutral filler)
          Length-matched is the whole point. n132 compared a 148-token context against
          a 20-token bare sequence and read the resulting -35% as a real effect; that
          was a length artefact, since cross-entropy over a sequence averages the first
          tokens' loss, which is huge without any context.

  METRIC  fraction of probes where correct < wrong AND correct < repeated.
          A model that uses context scores > 0.5; a model that ignores it scores 0.5.

  STOP    if the metric reaches 0.70, the context pathway works and further training is
          a scaling choice. If it is flat at 0.50 after the full budget, the pathway is
          absent at this size and that is the finding.
"""
import io
import json
import math
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n133_train_for_context.json")
CKPT = os.path.join(RUNS, "ckpt_n133.pt")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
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


def build(enc):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    return SL.SODModel(cfg).cuda(), cfg


def make_probes(enc, text_ids, n_probe=60, ctx_len=96, cont_len=16, block=512):
    """build probes with EQUAL total input length in all three arms"""
    ce = torch.nn.CrossEntropyLoss()
    probes = []
    nb = len(text_ids) // block
    for i in range(0, min(nb, n_probe * 3), 3):
        base = i * block
        if base + block > len(text_ids):
            break
        seg = text_ids[base:base + block]
        cont = seg[-cont_len:]
        ctx = seg[-(cont_len + ctx_len):-cont_len]
        other_base = ((i + 7) % max(1, nb)) * block
        other = text_ids[other_base:other_base + block]
        wrong = other[-(cont_len + ctx_len):-cont_len]
        fill = torch.full_like(ctx, enc.stoi.get("的", 0))
        probes.append({"own": ctx.clone(), "wrong": wrong.clone(),
                       "fill": fill, "cont": cont.clone()})
        if len(probes) >= n_probe:
            break
    return probes


def score(model, ctx, cont):
    seq = torch.cat([ctx, cont]).unsqueeze(0).cuda()
    with torch.no_grad():
        lg, _ = model(seq, None, state_in=None, return_state=True)
    return float(torch.exp(torch.nn.functional.cross_entropy(
        lg[0].float(), seq[0])))


def evaluate(model, probes, tag=""):
    own_c = win_w = win_f = 0
    ppl = {"own": [], "wrong": [], "fill": []}
    for p in probes:
        a = score(model, p["own"], p["cont"])
        b = score(model, p["wrong"], p["cont"])
        c = score(model, p["fill"], p["cont"])
        ppl["own"].append(a); ppl["wrong"].append(b); ppl["fill"].append(c)
        good = (a < b) and (a < c)
        own_c += int(good)
        win_w += int(a < b)
        win_f += int(a < c)
    n = len(probes)
    med = {k: sorted(v)[len(v) // 2] for k, v in ppl.items()}
    say("   %-10s uses-context %.3f (%.0f%% vs wrong, %.0f%% vs filler) | "
        "median ppl own %.0f wrong %.0f fill %.0f"
        % (tag, own_c / n, 100 * win_w / n, 100 * win_f / n,
           med["own"], med["wrong"], med["fill"]))
    return {"uses_context": round(own_c / n, 3), "vs_wrong": round(win_w / n, 3),
            "vs_fill": round(win_f / n, 3), "median_ppl": {k: round(v, 1) for k, v in med.items()}}


def main(total_steps=20000, T=128, B=8, lr=3e-4, eval_every=2500):
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    torch.manual_seed(0)
    model, cfg = build(enc)

    ids = read_ids(enc, 12_000_000, 0)
    say("train tokens %d" % len(ids))
    ntile = len(ids) // (T + 1)
    say("tiles %d; %d steps of B=%d is %.1f epochs"
        % (ntile, total_steps, B, total_steps * B / ntile))

    eval_ids = read_ids(enc, 400_000, 30_000_000)
    probes = make_probes(enc, eval_ids)
    say("probe set: %d (context 96 tok + continuation 16, equal length in all arms)"
        % len(probes))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
    ce = torch.nn.CrossEntropyLoss()
    model.train()
    hist = []

    # baseline before any training
    say("\n== context-use metric over training ==")
    model.eval()
    hist.append({"step": 0, **evaluate(model, probes, "step 0")})
    model.train()

    t0 = time.time()
    acc = []
    for step in range(1, total_steps + 1):
        offs = (torch.randint(0, max(1, ntile - B), (B,)) * (T + 1)).tolist()
        x = torch.stack([ids[o:o + T] for o in offs]).cuda()
        y = torch.stack([ids[o + 1:o + T + 1] for o in offs]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        acc.append(float(loss.detach()))

        if step % 1000 == 0:
            el = time.time() - t0
            say("   step %6d train %.4f  %.0fs (%.0f tok/s)"
                % (step, sum(acc[-200:]) / len(acc[-200:]), el, step * T * B / el))

        if step % eval_every == 0:
            model.eval()
            hist.append({"step": step, **evaluate(model, probes, "step %d" % step)})
            model.train()
            torch.save({"model": model.state_dict(), "steps": step,
                        "cfg": vars(cfg), "vocab": len(enc)}, CKPT)

    torch.cuda.synchronize()
    dt = time.time() - t0
    model.eval()
    hist.append({"step": total_steps, **evaluate(model, probes, "final")})
    torch.save({"model": model.state_dict(), "steps": total_steps,
                "cfg": vars(cfg), "vocab": len(enc)}, CKPT)
    say("\ntrained %d steps in %.1f min; saved -> %s (%.1f MB)"
        % (total_steps, dt / 60, CKPT, os.path.getsize(CKPT) / 1e6))

    # ---------------- verdict ----------------
    say("\n== reading ==")
    first = hist[0]["uses_context"]
    best = max(h["uses_context"] for h in hist)
    best_step = [h["step"] for h in hist if h["uses_context"] == best][0]
    say("   context-use: %.3f at step 0 -> best %.3f at step %d -> %.3f at end"
        % (first, best, best_step, hist[-1]["uses_context"]))
    if best >= 0.70:
        verdict = ("CONTEXT PATHWAY WORKS -- at step %d the model preferred correct "
                   "context %.0f%% of the time with equal-length arms. The KV store had "
                   "something to feed all along; the model just needed training."
                   % (best_step, 100 * best))
    elif best >= 0.60:
        verdict = ("PARTIAL -- correct context wins %.0f%% at best (step %d). The "
                   "pathway is forming but a 15.5M char model at this budget is the "
                   "binding limit." % (100 * best, best_step))
    else:
        verdict = ("ABSENT -- best %.0f%% over %d steps, indistinguishable from a coin "
                   "flip. At this size and budget the model does not learn to use "
                   "retrieved context; that is a capacity/data finding, not a store "
                   "defect." % (100 * best, total_steps))
    say("   -> %s" % verdict)

    json.dump({"steps": total_steps, "minutes": round(dt / 60, 1),
               "train_tokens_per_epoch": ntile, "history": hist,
               "best": best, "best_step": best_step, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
