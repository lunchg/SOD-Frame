"""loop.8: why did three different states produce identical output? Two candidate
causes, both now cheap to test because loop.4/loop.5 narrowed it down.

Facts already measured:
  * loop.5: with wo_r reconnected, state DOES move logits (0 -> 0.031, growing with
    state magnitude). So the pathway is no longer identically zero.
  * loop.7: three different states still gave identical predictions.
  * instrumented shape: `_saved["S"]` is (1,4,64,64) -> 4-dim, so readout() takes the
    `elif S.dim() == 4` branch: einsum("btd,btnd->btn", Qr, S), i.e. it reads the state
    as [B,T,n,ds] = [1,4,64,64] => T=4, n=64. The matrix state is being consumed as a
    VECTOR state with the wrong axis meanings.

So this probe asks two separate questions and keeps them separate:

  Q1 SHAPE CONTRACT   feed state_in of DIFFERENT shapes and see which one actually
                      changes the logits. If only the 4-dim one moves, the model is
                      reading the matrix as a vector and the contract is broken.
  Q2 GATE             measure the sea branch's contribution with alpha_r at its default
                      and at 0, on the same input. If default gate (0.018) already
                      suppresses it, then "the model ignores the state" is arithmetically
                      expected, not a structural fault.

Neither test trains. Both are direct: vary one thing, print the logit shift.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_loop_8_shape_gate.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
SIZE = dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)


def say(*a):
    print(*a, flush=True)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    import v2_p0_19_eval as EV
    import sod_layer as SL
    from sod_v1_config import SODConfig

    cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZE)
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda()
    m.eval()
    out = {}

    prompt = EV.encode("键 7 的值。只输出数字。", EV.STOI)
    x = torch.tensor([prompt], device=dev)
    with torch.no_grad():
        base = m(x, None)[:, -1]
    base_arg = int(base.argmax())
    say("== loop.8 ==")
    say("prompt %d tokens, base argmax %d" % (len(prompt), base_arg))

    # ---------- Q1: shape contract ----------
    say("\n-- Q1: which state SHAPE actually reaches the output? --")
    rows = []
    shapes = {
        "[1,4,64,64] (as returned)": (1, 4, 64, 64),
        "[1,4,4,64,64] (matrix, per-pos)": (1, 4, 4, 64, 64),
        "[1,4,4,64] (vector, per-pos)": (1, 4, 4, 64),
        "[1,4,64] (vector, no pos)": (1, 4, 64),
    }
    for name, shp in shapes.items():
        st = [torch.randn(shp, device=dev) for _ in range(len(m.sea_cells))]
        try:
            with torch.no_grad():
                lg = m(x, None, state_in=st)[:, -1]
            d = float((lg - base).abs().max())
            rel = float((lg - base).norm() / (base.norm() + 1e-9))
            rows.append({"shape": name, "max_abs": round(d, 8), "rel": round(rel, 8),
                         "argmax": int(lg.argmax()), "ok": True})
            say("   %-34s max|dlogit| %12.8f  rel %10.8f  argmax %d"
                % (name, d, rel, int(lg.argmax())))
        except Exception as e:
            rows.append({"shape": name, "ok": False, "err": str(e)[:80]})
            say("   %-34s FAILED: %s" % (name, str(e)[:80]))
    out["Q1_shapes"] = rows

    # ---------- Q2: gate ----------
    say("\n-- Q2: what does the default gate suppress? --")
    c0 = m.sea_cells[0]
    orig = [float(c.alpha_r.detach()) for c in m.sea_cells]
    say("   default alpha_r %s -> gate %.4f"
        % ([round(a, 2) for a in orig], float(torch.sigmoid(torch.tensor(orig[0])))))

    gs = []
    for alpha in (orig[0], -2.0, 0.0, 2.0):
        with torch.no_grad():
            for c in m.sea_cells:
                c.alpha_r.fill_(alpha)
            lg = m(x, None)[:, -1]
        d = float((lg - base).abs().max())
        gs.append({"alpha_r": alpha, "gate": round(float(torch.sigmoid(torch.tensor(alpha))), 4),
                   "max_abs": round(d, 8)})
        say("   alpha_r=%6.2f gate %6.4f  max|dlogit| %12.8f" % (alpha,
            float(torch.sigmoid(torch.tensor(alpha))), d))
    # restore
    with torch.no_grad():
        for c, a in zip(m.sea_cells, orig):
            c.alpha_r.fill_(a)
    out["Q2_gate"] = gs

    # ---------- Q2b: with the gate open, does state now matter? ----------
    say("\n-- Q2b: with gate open (alpha_r=0), does state content reach output? --")
    with torch.no_grad():
        for c in m.sea_cells:
            c.alpha_r.fill_(0.0)
        base_open = m(x, None)[:, -1]
    rows2 = []
    for name, shp in (("[1,4,64,64] zero", None), ("[1,4,64,64] random", "rand")):
        st = ([torch.zeros((1, 4, 64, 64), device=dev)] if shp is None
              else [torch.randn((1, 4, 64, 64), device=dev)] * len(m.sea_cells))
        with torch.no_grad():
            lg = m(x, None, state_in=st)[:, -1]
        d = float((lg - base_open).abs().max())
        rows2.append({"state": name, "max_abs": round(d, 8), "argmax": int(lg.argmax())})
        say("   gate=0.5  %-22s max|dlogit| %12.8f  argmax %d" % (name, d, int(lg.argmax())))
    with torch.no_grad():
        for c, a in zip(m.sea_cells, orig):
            c.alpha_r.fill_(a)
    out["Q2b_gate_open"] = rows2

    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
