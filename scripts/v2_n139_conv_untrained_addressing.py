"""n139: does the conv change what the state can address, WITHOUT training?

Five measurement attempts at "does the conv help recall" have stalled on training time:
the machine is shared with a game, VRAM sits at ~3.7 of 4 GB, and a 5000-step arm that
takes 25 minutes on an idle card took over two hours before being killed. Waiting for a
long run to decide is not affordable here.

So ask the cheap question first. n135 showed an untrained state scores 0.100 at top-10
recall (chance 0.083). A 4-tap causal conv that genuinely merges neighbouring tokens into
stronger keys should move that number even before any training, because it changes the
write input directly. If the untrained number does not move, the conv is not touching the
mechanism the literature says it fixes, and training it for four hours is a bad bet.

This is a screen, not a verdict. A positive result justifies the long run; a null result
justifies cutting the branch.

Reported for both arms, on the same text, in FP32:
    top-1 / top-5 / top-10 block recall
    mean pairwise similarity between block states
    whether the states are distinguishable at all
"""
import copy
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n139_conv_untrained_addressing.json")
CKPT = os.path.join(RUNS, "ckpt_n133.pt")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def say(*a):
    print(*a, flush=True)


class CausalDepthwiseConv(torch.nn.Module):
    """Causal depthwise conv, with a choice of init.

    delta=True  -> starts as the identity (used to add the module without changing the
                   model; verified equivalent at max|dlogit| ~ 6e-5 in fp32)
    delta=False -> small random kernel (used to ask what the module CAN do, since an
                   identity operator cannot change anything by construction)
    """

    def __init__(self, d, kernel=4, delta=True, std=0.25):
        super().__init__()
        conv = torch.nn.Conv1d(d, d, kernel, padding=kernel - 1, groups=d, bias=True)
        with torch.no_grad():
            if delta:
                conv.weight.zero_()
                conv.weight[:, 0, -1] = 1.0
            else:
                # keep the pass-through tap dominant but let the others matter
                conv.weight.normal_(0.0, std)
                conv.weight[:, 0, -1] += 1.0
            conv.bias.zero_()
        self.conv = conv

    def forward(self, x):
        return self.conv(x.transpose(1, 2))[:, :, :x.shape[1]].transpose(1, 2)


def patch_conv_layers(model, kernel=4, delta=True, std=0.25):
    added, n = 0, 0
    for layer in model.layers:
        cell = getattr(layer, "sea", None)
        if cell is None:
            continue
        conv = CausalDepthwiseConv(cell.d, kernel, delta=delta, std=std).to(
            next(cell.parameters()).device)
        cell.conv_pre = conv
        cell._orig_fwd = cell.forward

        def make(c):
            def forward(H, *a, **kw):
                return c._orig_fwd(c.conv_pre(H), *a, **kw)
            return forward
        cell.forward = make(cell)
        added += sum(p.numel() for p in conv.parameters())
        n += 1
    return added, n


def build(enc, ckpt=None):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    torch.manual_seed(0)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda()
    if ckpt and os.path.exists(ckpt):
        blob = torch.load(ckpt, map_location="cuda", weights_only=False)
        m.load_state_dict(blob["model"])
        say("   loaded %s (%d steps)"
            % (os.path.basename(ckpt), blob.get("steps", -1)))
    return m.eval(), cfg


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


@torch.no_grad()
def state_of(model, ids, T=256):
    st = None
    for s in range(0, len(ids), T):
        ch = ids[s:s + T]
        if len(ch) < 8:
            break
        x = torch.tensor([ch], device="cuda")
        _, st = model(x, None, state_in=None, return_state=True)
    return st


def flat(st):
    return torch.cat([s[0].reshape(-1) for s in st if s is not None])


def addressing(model, chunks, enc, n_probe=40):
    states = [flat(state_of(model, enc.encode(c))) for c in chunks]
    M = torch.stack(states)
    Mn = M / M.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    S = Mn @ Mn.T
    off = S[~torch.eye(S.shape[0], dtype=torch.bool, device=S.device)]

    top1 = top5 = top10 = 0
    n = min(n_probe, len(chunks))
    for i in range(n):
        c = chunks[i]
        q = enc.encode(c[len(c) // 3: len(c) // 3 + 80])
        qv = flat(state_of(model, q))
        qn = qv / qv.norm().clamp_min(1e-9)
        sims = Mn @ qn
        order = torch.topk(sims, 10).indices.tolist()
        top1 += int(order[0] == i)
        top5 += int(i in order[:5])
        top10 += int(i in order[:10])
    return {"top1": round(top1 / n, 3), "top5": round(top5 / n, 3),
            "top10": round(top10 / n, 3),
            "mean_pairwise_cos": round(float(off.mean()), 4),
            "chance_top10": round(10.0 / len(chunks), 4)}


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))

    text = load_text(60 * 1024)
    chunks = [text[i * 1024:(i + 1) * 1024] for i in range(60)]
    chunks = [c for c in chunks if len(c) > 400]
    say("chunks %d" % len(chunks))

    results = {}
    for tag, ckpt in (("untrained", None),
                      ("trained 20000", CKPT)):
        if ckpt and not os.path.exists(ckpt):
            say("   %s: no checkpoint, skipped" % tag)
            continue
        say("\n== %s ==" % tag)
        base, _ = build(enc, ckpt)
        a = addressing(base, chunks, enc)
        say("   plain      top-1 %.3f | top-5 %.3f | top-10 %.3f | mean cos %.4f"
            % (a["top1"], a["top5"], a["top10"], a["mean_pairwise_cos"]))

        arm = {}
        # DELTA init: the conv is the identity, so by construction nothing can change.
        # This is kept only as a control -- it must read exactly 0, and last run it did.
        twin = copy.deepcopy(base)
        patch_conv_layers(twin, 4, delta=True)
        c = addressing(twin, chunks, enc)
        say("   +conv delta  top-10 %.3f | mean cos %.4f  (control: identity, must not move)"
            % (c["top10"], c["mean_pairwise_cos"]))
        arm["delta_control"] = {"top10": c["top10"], "mean_cos": c["mean_pairwise_cos"]}
        del twin
        torch.cuda.empty_cache()

        # RANDOM init: this is the real question. The module now actually mixes
        # neighbouring tokens, so it can in principle change what the state addresses.
        for std in (0.1, 0.25, 0.5):
            twin = copy.deepcopy(base)
            patch_conv_layers(twin, 4, delta=False, std=std)
            c = addressing(twin, chunks, enc)
            say("   +conv rand%.2f top-1 %.3f | top-5 %.3f | top-10 %.3f | mean cos %.4f"
                % (std, c["top1"], c["top5"], c["top10"], c["mean_pairwise_cos"]))
            arm["rand%.2f" % std] = {"top1": c["top1"], "top5": c["top5"],
                                     "top10": c["top10"],
                                     "mean_cos": c["mean_pairwise_cos"],
                                     "d_top10": round(c["top10"] - a["top10"], 3)}
            del twin
            torch.cuda.empty_cache()

        results[tag] = {"plain": a, "arms": arm}
        del base
        torch.cuda.empty_cache()

    say("\n== reading ==")
    say("   the delta arm is a control and must not move; the random arms say whether the")
    say("   module can change addressing at all, before spending hours training it.")
    deltas = []
    for tag, v in results.items():
        for k, a in v["arms"].items():
            if k != "delta_control":
                deltas.append(a["d_top10"])
    best = max(deltas) if deltas else 0.0
    if best > 0.10:
        verdict = ("CONV CAN MOVE ADDRESSING (max %+.3f top-10 with a random kernel). The "
                   "operator has the leverage the literature attributes to it, so training "
                   "it is a defensible bet." % best)
    elif best > 0.02:
        verdict = ("MARGINAL (%+.3f). The operator moves addressing slightly even with a "
                   "random kernel; whether training sharpens that is unknown." % best)
    else:
        verdict = ("NO LEVERAGE (%+.3f). Even a randomly initialised 4-tap conv does not "
                   "change what the state addresses, which suggests the conv is not the "
                   "missing piece here -- the state's 384 KB ceiling is." % best)
    say("   -> %s" % verdict)

    json.dump({"results": results, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
