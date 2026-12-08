"""loop.7: the closed loop, on the RECONNECTED model.

What changed since loop.1b:
    wo_r was zero-initialised -> the sea branch was the identity map -> the state could
    not affect the output at all (measured: max|dlogit| = 0.0 for every state).
    loop.5 fixed it: delta 0 -> 1.10, state effect 0 -> 0.031, and the effect grows
    monotonically with state magnitude.

So loop.1b's HALF B result (three arms producing identical predictions) is void, and
the loop has to be re-run on a model whose state pathway exists.

Design, kept deliberately small so each step is attributable:
  S1  write K facts into M          (kernel already verified: K<=32 exact, loop.1b)
  S2  build a prompt that names the key and NEVER holds the value
  S3  hand the model the M read-out as state_in, ask for the value
  S4  three arms: correct M / wrong M / zero state
  S5  report distinct-prediction count beside accuracy (a single distinct answer makes
      accuracy meaningless -- that was P0.87's lesson)

Training is included but kept honest: it trains ONLY the state->answer mapping, and the
verdict rules are pre-registered before the numbers are read.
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
OUT = os.path.join(RUNS, "v2_loop_7_closed.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
SIZE = dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
DS = 64
CHUNK = 50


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

    say("== loop.7: closed loop on the reconnected model ==")
    out = {}

    # ---------- S1: memory ----------
    keys = random.sample(range(1, 60), 16)
    vals = random.sample(range(200, 400), 16)
    M, K, V = build_memory(keys, vals)
    hit = sum(1 for i, k in enumerate(keys) if read(M, code(k), V)[0] == i)
    say("S1 write %d facts, read back: %d/%d = %.3f" % (len(keys), hit, len(keys), hit / len(keys)))
    out["S1_memory"] = round(hit / len(keys), 3)

    # ---------- build the model ----------
    torch.manual_seed(0)
    cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZE)
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False          # explicit: the fix must be on
    m = SL.SODModel(cfg).cuda()
    say("model %.1fM params, wo_r init: random (fix on)" %
        (sum(p.numel() for p in m.parameters()) / 1e6))

    m.train()
    x_probe = torch.tensor([EV.encode("ab", EV.STOI)], device=dev)
    with torch.no_grad():
        _, sp = m(x_probe, None, state_in=None, return_state=True)
    st_shape = tuple(sp[0].shape)
    n_st = len(sp)
    say("state: %d x %s" % (n_st, st_shape))

    def make(key, val):
        return (EV.encode("键 %d 的值。只输出数字。" % key, EV.STOI),
                EV.encode(str(val), EV.STOI), str(val))

    def state_for(key, Mx, Vx):
        """Put the retrieved value into the matrix state the way the sea cell reads it.

        The readout is M @ q_r with q_r a learned query from the CURRENT token, so to
        make a value retrievable we write it as an OUTER PRODUCT onto the state:
            S += vhat ⊗ u   for a fixed u
        Then M @ u = vhat·(u·u), i.e. the read-out along u is the value. This is the
        same algebra the write path uses (M = sum v k^T), unlike loop.1b's diagonal fill.
        """
        j, sim, vhat = read(Mx, code(key), Vx)
        states = []
        u = torch.zeros(DS, device=dev)
        u[0] = 1.0
        outer = torch.outer(vhat, u)                     # [ds,ds]
        for _ in range(n_st):
            S = torch.zeros(st_shape, device=dev)
            for s in range(st_shape[1]):
                S[0, s] = outer
            states.append(S)
        return states, j

    def gen(model, pids, St, max_new=4):
        x = torch.tensor([pids], device=dev)
        st = St
        with torch.no_grad():
            for s in range(0, x.shape[1], CHUNK):
                lg, st = model(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
                last = lg[:, -1]
            ostr, cur = [], last
            for _ in range(max_new):
                nx = int(cur[0].argmax())
                if nx == EV.EOS or nx in (0, 1):
                    break
                ostr.append(nx)
                lg2, _ = model(torch.tensor([[nx]], device=dev), None, state_in=st,
                               return_state=True)
                cur = lg2[:, -1]
        return "".join(EV.TOKS[i] for i in ostr if 0 <= i < len(EV.TOKS))

    # ---------- S3: train ONLY state->answer ----------
    tk = random.sample(range(1, 60), 16)
    tv = random.sample(range(200, 400), 16)
    Mt, Kt, Vt = build_memory(tk, tv)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-4)
    ce = torch.nn.CrossEntropyLoss()
    STEPS = 500
    hist = []
    say("training state->answer, %d steps (M is the only source of the value)" % STEPS)
    m.train()
    for step in range(STEPS):
        i = step % len(tk)
        pids, aid, _ = make(tk[i], tv[i])
        St, _ = state_for(tk[i], Mt, Vt)
        x = torch.tensor([pids], device=dev)
        st = St
        for s in range(0, x.shape[1], CHUNK):
            lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
            last = lg[:, -1]
        loss = ce(last, torch.tensor([aid[0]], device=dev))
        for k in range(len(aid) - 1):
            lg2, _ = m(torch.tensor([[aid[k]]], device=dev), None, state_in=st,
                       return_state=True)
            loss = loss + ce(lg2[:, -1], torch.tensor([aid[k + 1]], device=dev))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        hist.append(float(loss.detach()))
        if (step + 1) % 100 == 0:
            say("   step %3d  loss %.4f" % (step + 1, sum(hist[-50:]) / 50))

    # ---------- S4/S5: evaluate ----------
    m.eval()
    ek = random.sample(range(1, 60), 16)
    ev = random.sample(range(200, 400), 16)
    Mg, Kg, Vg = build_memory(ek, ev)
    ow = random.sample(range(200, 400), 16)
    Mw, Kw, Vw = build_memory(ek, ow)

    def score(Mx, Vx, tag):
        ok, preds = 0, []
        for i, k in enumerate(ek):
            pids, aid, ans = make(k, ev[i])
            St, _ = state_for(k, Mx, Vx)
            p = gen(m, pids, St).strip()
            preds.append(p)
            ok += (p == ans.strip())
        d = len(set(preds))
        say("   %-32s exact %5.3f  distinct %2d  %s"
            % (tag, ok / len(ek), d, preds[:6]))
        return {"arm": tag, "exact": round(ok / len(ek), 3), "distinct": d, "preds": preds[:6]}

    arms = [score(Mg, Vg, "correct M")]
    arms.append(score(Mw, Vw, "wrong M (same keys, other values)"))

    zero = [torch.zeros(st_shape, device=dev) for _ in range(n_st)]
    ok0, p0 = 0, []
    for i, k in enumerate(ek):
        pids, aid, ans = make(k, ev[i])
        p = gen(m, pids, zero).strip()
        p0.append(p)
        ok0 += (p == ans.strip())
    say("   %-32s exact %5.3f  distinct %2d  %s"
        % ("zero state", ok0 / len(ek), len(set(p0)), p0[:6]))
    arms.append({"arm": "zero state", "exact": round(ok0 / len(ek), 3),
                 "distinct": len(set(p0)), "preds": p0[:6]})

    out["arms"] = arms
    out["loss_first50"] = round(sum(hist[:50]) / 50, 4)
    out["loss_last50"] = round(sum(hist[-50:]) / 50, 4)

    # ---- pre-registered verdict ----
    b1, b2, b3 = arms[0]["exact"], arms[1]["exact"], arms[2]["exact"]
    if arms[0]["distinct"] <= 1:
        v = "MODEL_OUTPUT_CONSTANT"
    elif b1 >= 0.8 and b3 <= 0.2 and b2 <= 0.3:
        v = "M_IS_THE_SOURCE"
    elif b1 >= 0.8 and b2 >= 0.8:
        v = "STATE_IGNORED_OR_LEAK"
    elif b1 > b3 + 0.2:
        v = "PARTIAL_STATE_USE"
    else:
        v = "INCONCLUSIVE"
    out["verdict"] = v
    say("\n   loss %.4f -> %.4f" % (out["loss_first50"], out["loss_last50"]))
    say("   VERDICT: %s" % v)
    say("   (pre-registered: constant if distinct<=1; M_IS_THE_SOURCE if"
        " correct>=0.8 & zero<=0.2 & wrong<=0.3)")

    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
