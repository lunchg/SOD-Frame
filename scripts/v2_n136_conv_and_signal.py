"""n136: short causal convolution in the sea write path, and a retrieval training signal.

Two literature-driven candidates, tested separately because they touch different things.

A  SHORT CAUSAL CONVOLUTION
   Anatomy of Associative Recall (2609.16183) decomposed masked multi-query recall at a
   fixed state budget into three knobs and measured their contributions: a short causal
   convolution +0.50, the rank-1 delta rule +0.19/+0.32, decay smaller. This project has
   no convolution at all -- the write path goes straight from hseq to the state.

   Placement matters. The convolution has to act on the WRITE INPUT, before the state
   accumulates, because its job is to let a few adjacent tokens combine into a stronger
   key/value than any single token can form. Putting it after the state would do nothing
   for addressing.

   It is a NEW PARAMETERISED COMPONENT, so it cannot be "equivalent" to the old path.
   The test is therefore: does it cost little, train stably, and improve the recall
   instrument? Equivalence is the wrong question here and asking it would be a mistake.

B  RETRIEVAL TRAINING SIGNAL
   Demystifying the Long-Range Retrieval Failure (zenodo 20670493) argues the failure is
   the training signal, not capacity. The impossibility results (Thm 2.7 of 2402.01032,
   the Impossibility Triangle 2605.05066) bound how much a fixed state can hold, so the
   honest version of that claim is "at a given budget, a specific objective can use more
   of it", not "capacity stops mattering".

   Concretely: add an auxiliary loss that asks the state to predict a token from its own
   chunk, chosen at random. That forces the state to retain recoverable content instead
   of only what helps next-token loss.

   Test: does n134's instrument (mean D, fraction of tokens preferring the correct
   context) rise faster than the CE-only baseline at equal steps?
"""
import io
import json
import os
import sys
import time

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n136_conv_and_signal.json")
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


def build(enc, seed=0):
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


# ------------------------------------------------------------------ A: conv patch
class CausalDepthwiseConv(nn.Module):
    """depthwise causal conv over the token axis.

    out[t] = w[0]*x[t] + w[1]*x[t-1] + ... + w[k-1]*x[t-k+1]

    Initialised as a DELTA (w[0] = 1, rest 0), so it starts as the exact identity.
    The first version zero-initialised the weights, which makes the layer output all
    zeros -- it erases H instead of preserving it, and the "equivalence check" was
    measuring that erasure. A conv is the identity when its kernel is a unit impulse,
    not when it is empty.
    """

    def __init__(self, d, kernel=4):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(d, d, kernel, padding=kernel - 1, groups=d, bias=True)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, 0, -1] = 1.0      # w[0] on the most recent tap -> identity
            self.conv.bias.zero_()

    def forward(self, x):
        # x: [B, T, d]; left padding of kernel-1 makes out[t] depend on x[t-k+1..t]
        y = self.conv(x.transpose(1, 2))[:, :, :x.shape[1]]
        return y.transpose(1, 2)


def patch_conv(model, kernel=4):
    """insert a zero-initialised causal conv before each sea cell's write.

    zero init means the conv starts as the identity, so the patched model MUST produce
    the same logits as the unpatched one. That equality is the check that the wiring is
    correct; if it fails the patch is wrong and nothing downstream can be trusted.

    SeaCell.forward holds state on the instance (_saved, _persist_in/out), so the
    wrapper must call the original BOUND method with the conv applied to H only. The
    first attempt passed H twice (orig was already bound, and H was passed again),
    giving max|dlogit| = 1.94 -- a wiring bug, not a conv effect.
    """
    patched = []
    for cell in model.sea_cells:
        conv = CausalDepthwiseConv(cell.d, kernel).cuda()
        cell.conv_pre = conv
        cell._orig_forward = cell.forward        # bound method, keeps instance state

        def forward(H, *a, _c=cell, **kw):
            return _c._orig_forward(_c.conv_pre(H), *a, **kw)

        cell.forward = forward
        patched.append(conv)
    return patched


def timed_step(model, opt, ce, x, y, iters=5, warm=2):
    for _ in range(warm):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000


# ------------------------------------------------------------------ B: probe
def make_probes(enc, ids, n=80, ctx=96, cont=16, stride=193):
    probes = []
    for s in range(0, len(ids) - (ctx + cont), stride):
        probes.append((ids[s:s + ctx], ids[s + ctx:s + ctx + cont]))
        if len(probes) >= n:
            break
    return probes


@torch.no_grad()
def token_lp(model, ctx, cont):
    seq = torch.tensor([list(ctx) + list(cont)], device="cuda")
    lg, _ = model(seq, None, state_in=None, return_state=True)
    lp = torch.log_softmax(lg[0].float(), dim=-1)
    return [float(lp[len(ctx) + i - 1, t]) for i, t in enumerate(cont)]


def context_use(model, probes, n_probe=40):
    """n134's instrument: relative logprob of the same token under two contexts"""
    deltas = []
    for i, (ctx, cont) in enumerate(probes[:n_probe]):
        other = probes[(i + 17) % len(probes)][0]
        a = token_lp(model, ctx, cont)
        b = token_lp(model, other, cont)
        deltas.extend([x - y for x, y in zip(a, b)])
    n = len(deltas)
    return {"mean_D": sum(deltas) / n,
            "frac_pos": sum(1 for d in deltas if d > 0) / n}


def train(model, ids, steps, with_aux=False, T=128, B=8, lr=3e-4, label=""):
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
            lg, states = model(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        if with_aux and states is not None:
            # Ask each sea state to predict a random token from its own chunk through a
            # linear probe. One head PER BLOCK, because each state is [B, slots, ds, ds]
            # with slots*ds*ds = 16384 features -- the first version built a single head
            # sized for all six blocks concatenated (98304), which is why it failed with
            # "cannot be multiplied (8x16384 and 98304x8621)".
            aux = 0.0
            n_used = 0
            tgt_idx = int(torch.randint(0, T, (1,)).item())
            tgt = y[:, tgt_idx]
            for bi, st in enumerate(states):
                if st is None:
                    continue
                v = st.reshape(st.shape[0], -1).float()
                aux = aux + ce(model.aux_heads[bi](v), tgt)
                n_used += 1
            if n_used:
                loss = loss + 0.5 * (aux / n_used)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        acc.append(float(loss.detach()))
        if step % 500 == 0:
            say("      [%s] step %4d loss %.4f  %.0fs"
                % (label, step, sum(acc[-100:]) / min(100, len(acc)), time.time() - t0))
    return acc


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("vocab %d | %s" % (V, torch.cuda.get_device_name(0)))
    T, B = 128, 8
    x = torch.randint(0, V, (B, T), device="cuda")
    y = torch.randint(0, V, (B, T), device="cuda")
    results = {}

    # ================= A: convolution =================
    say("\n== A. short causal convolution in the write path ==")
    m0, cfg = build(enc, seed=0)
    opt0 = torch.optim.AdamW(m0.parameters(), lr=3e-4, foreach=False)
    ce = nn.CrossEntropyLoss()
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg0, _ = m0(x, None, state_in=None, return_state=True)
    base_ms = timed_step(m0, opt0, ce, x, y)
    n0 = sum(p.numel() for p in m0.parameters())
    say("   baseline: %d params, %.1f ms/step" % (n0, base_ms))

    m1, _ = build(enc, seed=0)
    convs = patch_conv(m1, kernel=4)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=3e-4, foreach=False)
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg1, _ = m1(x, None, state_in=None, return_state=True)
    d_eq = float((lg0.float() - lg1.float()).abs().max())
    conv_ms = timed_step(m1, opt1, ce, x, y)
    n1 = sum(p.numel() for p in m1.parameters())
    say("   with conv: %d params (+%d), %.1f ms/step (+%.1f%%)"
        % (n1, n1 - n0, conv_ms, 100 * (conv_ms - base_ms) / base_ms))
    say("   zero-init equivalence: max|dlogit| = %.3e  (should be 0: conv starts as identity)"
        % d_eq)
    results["A_conv"] = {"params_added": n1 - n0, "ms_base": round(base_ms, 1),
                         "ms_conv": round(conv_ms, 1),
                         "overhead_pct": round(100 * (conv_ms - base_ms) / base_ms, 1),
                         "zero_init_diff": d_eq}
    del m0, m1, opt0, opt1
    torch.cuda.empty_cache()

    # ================= B: retrieval training signal =================
    say("\n== B. does a retrieval objective beat CE alone at equal steps? ==")
    ids = read_ids(enc, 6_000_000, 0)
    eval_ids = read_ids(enc, 300_000, 30_000_000)
    probes = make_probes(enc, eval_ids)
    say("   probes %d; training 6000 steps per arm" % len(probes))

    arms = {}
    for label, with_aux in (("CE only", False), ("CE + retrieval", True)):
        m, cfg = build(enc, seed=1)
        if with_aux:
            d = cfg.slots * cfg.d_state * cfg.d_state         # 16384 per block
            m.aux_heads = nn.ModuleList(
                [nn.Linear(d, V, bias=False).cuda() for _ in m.sea_cells])
        say("   -- %s --" % label)
        train(m, ids, 6000, with_aux=with_aux, label=label)
        m.eval()
        cu = context_use(m, probes)
        say("      context use: mean D %+.4f, D>0 %.3f" % (cu["mean_D"], cu["frac_pos"]))
        arms[label] = {"mean_D": round(cu["mean_D"], 4),
                       "frac_pos": round(cu["frac_pos"], 3),
                       "final_loss": None}
        torch.save({"model": m.state_dict(), "steps": 6000, "vocab": V},
                   os.path.join(RUNS, "ckpt_n136_%s.pt"
                                % ("aux" if with_aux else "ce")))
        del m
        torch.cuda.empty_cache()

    say("\n   == summary ==")
    for k, v in arms.items():
        say("   %-16s mean D %+.4f  D>0 %.3f" % (k, v["mean_D"], v["frac_pos"]))
    say("   the retrieval arm must beat the CE arm by a clear margin to matter;")
    say("   at this budget both may sit near the same place, which would itself be a")
    say("   finding -- it would mean the auxiliary loss is not reaching the state.")
    results["B_arms"] = arms

    json.dump(results, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
