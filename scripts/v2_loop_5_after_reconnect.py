"""loop.5: after reconnecting wo_r, does the sea branch (and state_in) actually reach
the output?

Before the fix, everything was exactly zero:
    ||wo_r|| = 0, ||R|| = 0, ||delta|| = 0 at every alpha_r, max|dlogit| = 0.0 for
    any state_in.

This probe re-runs the same three checks in the same order so the before/after is
directly comparable, and adds the one bit of algebra the fix needs: with a random
wo_r, R is no longer zero, so `delta` should be nonzero and `state_in` should move
the logits. If delta becomes nonzero but logits still do not move, the next break is
between the sea output and the LM head, and that is a different place than the one
just fixed.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_loop_5_after_reconnect.json")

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

    out = {}
    say("== loop.5: after reconnecting wo_r ==")

    for zero_init in (True, False):
        cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZE)
        for k, v in EXTRA.items():
            setattr(cfg, k, v)
        cfg.wo_r_zero_init = zero_init
        torch.manual_seed(0)
        m = SL.SODModel(cfg).cuda()
        m.eval()
        tag = "wo_r_zero_init=True (old)" if zero_init else "wo_r random (new)"
        c = m.sea_cells[0]
        say("\n-- %s --" % tag)
        say("   ||wo_r|| = %.6f" % float(c.wo_r.weight.norm()))

        prompt = EV.encode("键 7 的值是多少。只输出数字。", EV.STOI)
        x = torch.tensor([prompt], device=dev)

        with torch.no_grad():
            base, real = m(x, None, return_state=True)
        base = base[:, -1]
        st_shape = tuple(real[0].shape)
        n_st = len(real)

        # layer-0 sea contribution
        with torch.no_grad():
            h = m.emb(x)
            h = h + m.layers[0].att(m.layers[0].n1(h))
            if m.layers[0].ffn is not None:
                h = h + m.layers[0].ffn(m.layers[0].n2(h))
            h2 = m.layers[0].sea(h)
        delta = float((h2 - h).norm())
        ratio = delta / (float(h.norm()) + 1e-12)
        say("   ||H_before|| %.6f  ||delta|| %.6f  ratio %.6f"
            % (float(h.norm()), delta, ratio))

        # state sensitivity
        variants = {
            "zero": [torch.zeros(st_shape, device=dev) for _ in range(n_st)],
            "random": [torch.randn(st_shape, device=dev) for _ in range(n_st)],
            "real": real,
            "scaled_10": [torch.randn(st_shape, device=dev) * 10 for _ in range(n_st)],
        }
        rows = []
        for name, St in variants.items():
            with torch.no_grad():
                lg = m(x, None, state_in=St)[:, -1]
            d = float((lg - base).abs().max())
            rel = float((lg - base).norm() / (base.norm() + 1e-9))
            rows.append({"state": name, "max_abs": round(d, 8), "rel": round(rel, 8),
                         "argmax": int(lg.argmax())})
            say("   state=%-9s max|dlogit| %12.8f  rel %12.8f  argmax %d"
                % (name, d, rel, int(lg.argmax())))

        # gate sweep, to see whether the gate is now a real knob
        gs = []
        orig = float(c.alpha_r.detach())
        for alpha in (-4.0, 0.0, 4.0, 20.0):
            with torch.no_grad():
                for cc in m.sea_cells:
                    cc.alpha_r.fill_(alpha)
                lg = m(x, None)[:, -1]
            d = float((lg - base).abs().max())
            gs.append({"alpha_r": alpha, "max_abs": round(d, 8)})
            say("   alpha_r=%6.1f  max|dlogit| %12.8f" % (alpha, d))
        with torch.no_grad():
            for cc in m.sea_cells:
                cc.alpha_r.fill_(orig)

        out["zero_init" if zero_init else "random_init"] = {
            "wo_r_norm": round(float(c.wo_r.weight.norm()), 6),
            "sea_delta_norm": round(delta, 6),
            "sea_delta_ratio": round(ratio, 6),
            "state_sensitivity": rows,
            "gate_sweep": gs,
        }

    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    old = out["zero_init"]
    new = out["random_init"]
    say("   delta: %.6f -> %.6f   (%s)"
        % (old["sea_delta_norm"], new["sea_delta_norm"],
           "SEA NOW CHANGES H" if new["sea_delta_norm"] > 1e-6 else "still no-op"))
    say("   state effect (random state): %.8f -> %.8f"
        % (old["state_sensitivity"][1]["max_abs"], new["state_sensitivity"][1]["max_abs"]))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
