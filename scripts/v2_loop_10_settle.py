"""loop.10: settle the contradiction between calibration and evaluation.

calibration (loop.9) said: with gate=0.5, feeding pattern P1 built from value 213 vs
214 changes the logits by 0.53 -- i.e. the state content DOES reach the output.
evaluation (loop.9) said: correct M / wrong M / zero state produced IDENTICAL
predictions.

Both cannot be true unless the three arms did not actually differ in what they fed.
And a training-collapse explanation was already excluded: after 200 steps alpha_r is
-0.002 (gate 0.4994), wo_r norm unchanged 3.17, s_R 0.997.

So this probe stops guessing and prints, for the same evaluation setup:
    A  the state tensors the three arms build  -- are they actually different?
    B  the logits  the three arms produce      -- do they differ at all?
    C  the same, but with the model UNTRAINED  -- rule out "training made it deaf"

If A shows identical states, the bug is in state_for(). If A differs but B does not,
the readout genuinely ignores the difference, and the next question is why calibration
saw one.
"""
import io
import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_loop_10_settle.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
SIZE = dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
DS = 64


def say(*a):
    print(*a, flush=True)


def code(t, ds=DS, device="cuda"):
    v = torch.zeros(ds, device=device)
    v[t % ds] = 1.0
    if t >= ds:
        v[(t // ds) % ds] = 0.5
    return v


def build_memory(keys, vals, device="cuda"):
    K = torch.stack([code(k, DS, device) for k in keys])
    V = torch.stack([code(v, DS, device) for v in vals])
    return V.T @ K, K, V


def read(M, q, V):
    vhat = M @ q
    sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), V, dim=1)
    j = int(sims.argmax())
    return j, float(sims[j]), vhat


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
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
    say("== loop.10: why did three arms give identical output? ==")
    say("alpha_r %s -> gate %.4f"
        % ([round(float(c.alpha_r), 3) for c in m.sea_cells],
           float(torch.sigmoid(m.sea_cells[0].alpha_r))))

    xp = torch.tensor([EV.encode("ab", EV.STOI)], device=dev)
    with torch.no_grad():
        _, sp = m(xp, None, state_in=None, return_state=True)
    st_shape = tuple(sp[0].shape)
    n_st = len(sp)

    def make_state(vhat):
        """P1 pattern: every slot row = the value."""
        S = torch.zeros(st_shape, device=dev)
        for s in range(st_shape[1]):
            S[0, s] = vhat.unsqueeze(0).expand(st_shape[2], -1)
        return [S.clone() for _ in range(n_st)]

    # three arms over ONE query, so nothing else varies
    keys = [11, 12, 13, 14]
    vals = [211, 212, 213, 214]
    M, K, V = build_memory(keys, vals)
    key = 13

    j_ok, sim_ok, vhat_ok = read(M, code(key), V)
    Mw, Kw, Vw = build_memory(keys, [311, 312, 313, 314])
    j_bad, sim_bad, vhat_bad = read(Mw, code(key), Vw)

    say("\n-- A: do the three arms build DIFFERENT states? --")
    s_ok = make_state(vhat_ok)
    s_bad = make_state(vhat_bad)
    s_zero = [torch.zeros(st_shape, device=dev) for _ in range(n_st)]
    for name, st in (("correct", s_ok), ("wrong", s_bad), ("zero", s_zero)):
        say("   %-8s ||state|| = %.6f   checksum %.6f"
            % (name, float(st[0].norm()), float(st[0].sum())))
    d_ok_bad = float((s_ok[0] - s_bad[0]).abs().max())
    d_ok_zero = float((s_ok[0] - s_zero[0]).abs().max())
    say("   |correct - wrong| max = %.6f" % d_ok_bad)
    say("   |correct - zero|  max = %.6f" % d_ok_zero)
    out["A_states_differ"] = {"ok_vs_bad": round(d_ok_bad, 6),
                             "ok_vs_zero": round(d_ok_zero, 6)}

    prompt = EV.encode("键 %d 的值。只输出数字。" % key, EV.STOI)
    x = torch.tensor([prompt], device=dev)

    say("\n-- B: do the three arms produce DIFFERENT logits? --")
    lgs = {}
    for name, st in (("correct", s_ok), ("wrong", s_bad), ("zero", s_zero)):
        with torch.no_grad():
            lg = m(x, None, state_in=st)[:, -1]
        lgs[name] = lg
        say("   %-8s argmax %3d   max_logit %8.4f   top5 %s"
            % (name, int(lg.argmax()), float(lg.max()),
               [int(i) for i in lg.topk(5).indices.flatten()]))
    for a, b in (("correct", "wrong"), ("correct", "zero"), ("wrong", "zero")):
        d = float((lgs[a] - lgs[b]).abs().max())
        say("   |%s - %s| max|dlogit| = %.6f" % (a, b, d))
        out.setdefault("B_logit_diffs", {})["%s_vs_%s" % (a, b)] = round(d, 6)

    # ---- C: does generation actually use those logits? ----
    say("\n-- C: generate from each; the FIRST token is decided by exactly that logit --")
    for name, st in (("correct", s_ok), ("wrong", s_bad), ("zero", s_zero)):
        with torch.no_grad():
            lg, st2 = m(x, None, state_in=st, return_state=True)
            first = int(lg[:, -1].argmax())
            # one more step
            lg2, _ = m(torch.tensor([[first]], device=dev), None, state_in=st2,
                       return_state=True)
            second = int(lg2[:, -1].argmax())
        say("   %-8s first %d ('%s')  second %d ('%s')"
            % (name, first, EV.TOKS[first] if first < len(EV.TOKS) else "?",
               second, EV.TOKS[second] if second < len(EV.TOKS) else "?"))
        out.setdefault("C_first_token", {})[name] = [first, second]

    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
