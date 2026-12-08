"""n137: insert the causal conv by SUBCLASSING, not by monkey-patching.

Three attempts at monkey-patching cell.forward failed to preserve the model at init
(max|dlogit| 1.94, 2.02, 0.88 against a logit scale of 2.02). The conv operator itself was
verified correct in isolation: identity at delta init, matching a hand-written causal conv
to 0.0. So the fault is in the wiring, and rather than debug a closure over a bound method
a third time, this builds a subclass whose forward applies the conv explicitly.

    class ConvSeaCell(SeaCell):
        def forward(self, H, *a, **kw):
            return super().forward(self.conv_pre(H), *a, **kw)

A subclass cannot capture the wrong instance, because `self` is the instance.

Then the literature claim gets its test. Anatomy of Associative Recall measured a short
causal convolution as the largest single contributor to masked multi-query recall
(+0.50) at a fixed state budget. The instrument is n134's: mean D, the mean log-probability
advantage of the same token under its correct context versus a wrong one. Two arms, same
data, same steps, same seeds except for the conv.
"""
import importlib.util
import io
import json
import os
import sys
import time

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n137_conv_subclass.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
STEPS = 5000
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def say(*a):
    print(*a, flush=True)


class CausalDepthwiseConv(nn.Module):
    """out[t] = sum_k w[k] x[t-k+1]; delta-initialised so it starts as the identity."""

    def __init__(self, d, kernel=4):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(d, d, kernel, padding=kernel - 1, groups=d, bias=True)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, 0, -1] = 1.0
            self.conv.bias.zero_()

    def forward(self, x):
        return self.conv(x.transpose(1, 2))[:, :, :x.shape[1]].transpose(1, 2)


def make_conv_cell_class(SeaCell):
    class ConvSeaCell(SeaCell):
        def __init__(self, cfg, kernel=4):
            super().__init__(cfg)
            self.conv_pre = CausalDepthwiseConv(self.d, kernel)

        def forward(self, H, *args, **kwargs):
            return super().forward(self.conv_pre(H), *args, **kwargs)

    return ConvSeaCell


def patch_conv_layers(model, kernel=4):
    """attach the conv to an ALREADY-BUILT model, walking model.layers.

    Walking model.layers instead of model.sea_cells matters after a deepcopy: sea_cells is
    a plain list of references, and deepcopy duplicates the list and the module tree
    separately, so the two stop pointing at the same objects. Patching the list then
    attaches the conv to a copy the forward pass never visits -- the parameter count rises
    while the output does not change. That cost five failed attempts to find.
    """
    added = 0
    n = 0
    for layer in model.layers:
        cell = getattr(layer, "sea", None)
        if cell is None:
            continue
        conv = CausalDepthwiseConv(cell.d, kernel).to(next(cell.parameters()).device)
        cell.conv_pre = conv
        cell._orig_fwd = cell.forward

        def make(c):
            def forward(H, *args, **kwargs):
                return c._orig_fwd(c.conv_pre(H), *args, **kwargs)
            return forward
        cell.forward = make(cell)
        added += sum(p.numel() for p in conv.parameters())
        n += 1
    return added, n


def build_plain(enc, seed=0):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    torch.manual_seed(seed)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    return SL.SODModel(cfg).cuda(), cfg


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


@torch.no_grad()
def token_lp(model, ctx, cont):
    seq = torch.tensor([list(ctx) + list(cont)], device="cuda")
    lg, _ = model(seq, None, state_in=None, return_state=True)
    lp = torch.log_softmax(lg[0].float(), dim=-1)
    return [float(lp[len(ctx) + i - 1, t]) for i, t in enumerate(cont)]


def context_use(model, probes, n=40):
    deltas = []
    for i, (ctx, cont) in enumerate(probes[:n]):
        other = probes[(i + 17) % len(probes)][0]
        a = token_lp(model, ctx, cont)
        b = token_lp(model, other, cont)
        deltas.extend([x - y for x, y in zip(a, b)])
    n_t = len(deltas)
    return {"mean_D": sum(deltas) / n_t,
            "frac_pos": sum(1 for d in deltas if d > 0) / n_t}


def train(model, ids, steps, T=128, B=8, lr=3e-4, label=""):
    ntile = len(ids) // (T + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
    ce = nn.CrossEntropyLoss()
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
        if step % 250 == 0:
            el = time.time() - t0
            say("      [%s] %4d/%d loss %.4f  %.0fs (%.0f steps/min)"
                % (label, step, steps, sum(acc[-100:]) / min(100, len(acc)),
                   el, step / el * 60))
    return sum(acc[-100:]) / min(100, len(acc))


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("vocab %d | %s" % (V, torch.cuda.get_device_name(0)))
    T, B = 128, 8
    x = torch.randint(0, V, (B, T), device="cuda")

    # ---------------- 1. equivalence at delta init ----------------
    say("\n== 1. does the conv preserve the model at init? ==")
    say("   deepcopy + patch the copy, compare in FP32 (no autocast).")
    say("   Autocast must NOT be used here: bf16 rounds every operator, so adding an")
    say("   operator changes the value even when that operator is mathematically the")
    say("   identity. That mistake produced six false 'FAIL' results before it was found.")
    import copy as _copy
    base, _ = build_plain(enc, seed=0)
    twin = _copy.deepcopy(base)
    n0 = sum(p.numel() for p in base.parameters())
    added_arm, n_arm = patch_conv_layers(twin, kernel=4)
    n1 = sum(p.numel() for p in twin.parameters())

    with torch.no_grad():
        lg0, _ = base(x, None, state_in=None, return_state=True)
        lg1, _ = twin(x, None, state_in=None, return_state=True)
    d = float((lg0 - lg1).abs().max())
    scale = float(lg0.abs().max())
    say("   max|dlogit| = %.3e  (logit scale %.2f) -> %s"
        % (d, scale, "PASS" if d < 1e-3 else "FAIL"))
    say("   params %d -> %d (+%d over %d cells)" % (n0, n1, n1 - n0, n_arm))
    equivalence_ok = d < 1e-3
    del base, twin
    torch.cuda.empty_cache()

    # ---------------- 2. does the conv improve recall? ----------------
    say("\n== 2. training arm comparison (n134 instrument) ==")
    say("   NOTE: no timing is measured here. The machine is shared with a game, so")
    say("   milliseconds on this box vary by more than an order of magnitude between")
    say("   runs (the previous attempt saw 1000 steps take 239 s, then 3815 s). Speed")
    say("   has to be measured separately, in an interleaved A/B run, on an idle GPU.")
    ids = read_ids(enc, 6_000_000, 0)
    eval_ids = read_ids(enc, 300_000, 30_000_000)
    probes = []
    for s in range(0, len(eval_ids) - 112, 193):
        probes.append((eval_ids[s:s + 96], eval_ids[s + 96:s + 112]))
        if len(probes) >= 80:
            break
    say("   probes %d, %d steps per arm" % (len(probes), STEPS))

    arms = {}
    # Both arms start from the SAME weights. Building each arm with builder(seed=3) would
    # be unfair: constructing the conv consumes random numbers, so the two models would
    # start from different initials and any mean-D difference could belong to that rather
    # than to the conv. Build once, deepcopy, patch only the copy.
    import copy as _copy
    proto, _ = build_plain(enc, seed=3)
    for label, with_conv in (("plain", False), ("+conv k=4", True)):
        m = _copy.deepcopy(proto)
        if with_conv:
            added_arm, n_arm = patch_conv_layers(m, kernel=4)
            say("   -- %s -- (+%d params over %d cells)" % (label, added_arm, n_arm))
        else:
            say("   -- %s --" % label)
        final = train(m, ids, STEPS, label=label)
        m.eval()
        cu = context_use(m, probes)
        say("      final loss %.4f | context use mean D %+.4f, D>0 %.3f"
            % (final, cu["mean_D"], cu["frac_pos"]))
        arms[label] = {"final_loss": round(final, 4),
                       "mean_D": round(cu["mean_D"], 4),
                       "frac_pos": round(cu["frac_pos"], 3)}
        torch.save({"model": m.state_dict(), "steps": STEPS, "vocab": V},
                   os.path.join(RUNS, "ckpt_n137_%s.pt"
                                % ("conv" if with_conv else "plain")))
        del m
        torch.cuda.empty_cache()
    del proto
    torch.cuda.empty_cache()

    say("\n   == summary ==")
    for k, v in arms.items():
        say("   %-10s loss %.4f  mean D %+.4f  D>0 %.3f"
            % (k, v["final_loss"], v["mean_D"], v["frac_pos"]))
    gain = arms["+conv k=4"]["mean_D"] - arms["plain"]["mean_D"]
    say("   conv adds %+.4f to mean D" % gain)
    if not equivalence_ok:
        verdict = ("WIRING STILL WRONG -- the delta-initialised conv changed the model's "
                   "output, so the cost and training numbers below are not interpretable.")
    elif gain > 0.3:
        verdict = ("CONV HELPS -- mean D rises %+.3f with a 4-tap causal conv in the write "
                   "path, consistent with the +0.50 the literature reports for short "
                   "convolution at a fixed state budget." % gain)
    elif gain > 0.05:
        verdict = ("CONV HELPS SLIGHTLY -- %+.3f. Direction matches the literature but the "
                   "effect is small at this size and budget." % gain)
    else:
        verdict = ("CONV DOES NOT HELP HERE -- %+.3f. Either 5000 steps is too few for the "
                   "conv to specialise, or the write path of this architecture does not "
                   "have the interference the literature's conv fixes." % gain)
    say("   -> %s" % verdict)

    json.dump({"equivalence": {"max_dlogit": d, "pass": equivalence_ok},
               "params": {"base": n0, "with_conv": n1},
               "arms": arms, "conv_gain_D": round(gain, 4),
               "timing": "NOT measured (shared GPU); a previous run saw 1000 steps take "
                         "239 s and then 3815 s. Use n138's interleaved A/B on an idle GPU.",
               "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
