"""loop.3: finish T3 (state sensitivity) and T2 (zero-training readout), cleanly.

T1 already answered the main question and it was decisive:
    context containing "key 13 = 213" -> carry the REAL state -> ask the question
    with REAL state : same single output
    with ZERO state : same single output
    max|dlogit| = 0.000000
So the model ignores state_in whether or not the state is genuinely informative.
That is NOT a fault of how loop.1b filled the state.

This file measures the two remaining things without touching the model:
  T3  how far the answer logits move when the state is varied (zero / random / scaled)
  T2  whether a real [1,slots,ds,ds] state is readable at all -- by asking the
      matrix algebra directly (M @ q) instead of hooking a module.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_loop_3_diagnose.json")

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
    m = SL.SODModel(cfg).cuda()
    m.eval()
    out = {}

    prompt = EV.encode("键 7 的值是多少。只输出数字。", EV.STOI)

    def fwd(state_in=None, pids=None):
        x = torch.tensor([pids if pids is not None else prompt], device=dev)
        st = state_in
        with torch.no_grad():
            lg, st = m(x, None, state_in=st, return_state=True)
        return lg[:, -1], st

    base, real = fwd()
    st_shape = tuple(real[0].shape)
    n_st = len(real)
    say("== loop.3 ==")
    say("real state: %d x %s" % (n_st, st_shape))

    # ---------------- T3: state sensitivity ----------------
    say("\n-- T3: vary ONLY the state, prompt fixed --")
    variants = {
        "zero": [torch.zeros(st_shape, device=dev) for _ in range(n_st)],
        "random_n(0,1)": [torch.randn(st_shape, device=dev) for _ in range(n_st)],
        "random_n(0,10)": [torch.randn(st_shape, device=dev) * 10 for _ in range(n_st)],
        "random_n(0,0.01)": [torch.randn(st_shape, device=dev) * 0.01 for _ in range(n_st)],
    }
    t3 = []
    for name, St in variants.items():
        lg, _ = fwd(St)
        d = float((lg - base).abs().max())
        rel = float((lg - base).norm() / (base.norm() + 1e-9))
        t3.append({"state": name, "max_abs_shift": round(d, 8),
                   "rel_shift": round(rel, 8),
                   "argmax": int(lg.argmax()), "base_argmax": int(base.argmax())})
        say("   %-18s max|dlogit| %12.8f  rel %12.8f  argmax %d (base %d)"
            % (name, d, rel, int(lg.argmax()), int(base.argmax())))
    out["T3"] = t3

    # also: does the state change anything ANYWHERE in the sequence, not just last pos?
    say("   (same check on ALL positions, to rule out 'only the last position is blind')")
    lg_zero_all = None
    x = torch.tensor([prompt], device=dev)
    with torch.no_grad():
        lg0, _ = m(x, None, state_in=[torch.zeros(st_shape, device=dev) for _ in range(n_st)],
                   return_state=True)
        lgr, _ = m(x, None, state_in=real, return_state=True)
    dall = float((lg0 - lgr).abs().max())
    say("   max|dlogit| over all %d positions: %.8f" % (lg0.shape[1], dall))
    out["T3_all_positions"] = round(dall, 8)

    # ---------------- T2: is a real state readable in principle? ----------------
    say("\n-- T2: is the matrix algebra readable? (no LM involved) --")
    # Use the actual sea cell's own readout on a REAL captured state.
    sea = None
    for layer in m.layers:
        if hasattr(layer, "sea") and getattr(layer.sea, "matrix_sea", False):
            sea = layer.sea
            break
    if sea is None:
        say("   no matrix_sea layer")
        out["T2"] = {"error": "no matrix_sea layer"}
    else:
        S = real[0] if isinstance(real, (list, tuple)) else real
        say("   using state tensor %s" % (tuple(S.shape),))
        # M @ q is the readout primitive; test that different q give different r
        nz = []
        for i in range(6):
            q = torch.zeros(64, device=dev)
            q[i * 7 % 64] = 1.0
            r = S[0, 0] @ q
            nz.append(round(float(r.norm()), 4))
        say("   ||M_slot0 @ q_i|| for 6 different one-hot q: %s" % nz)
        out["T2"] = {"state_shape": str(tuple(S.shape)),
                     "probe_norms": nz,
                     "readable": max(nz) > 1e-3,
                     "note": "if norms are nonzero and differ, the matrix holds "
                             "direction-specific content; the LM simply never uses it"}

    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
