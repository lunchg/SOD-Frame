"""loop.9: closed loop with BOTH defects fixed, and state written in the semantics the
model actually reads.

Two separate faults were measured today:
  1. wo_r zero-init  -> R == 0 exactly                     (fixed in sod_layer.py)
  2. alpha_r = -4    -> gate 0.018, branch contributes 0.035 max, cannot flip an argmax
                                                           (now defaults to 0.0)

And one contract fact, measured in loop.8:
  state_in only accepts [1,slots,ds,ds]; that is 4-dim, so readout() takes the
  `elif S.dim() == 4` branch and reads it as [B,T,n,ds] with T=slots, n=ds.
  i.e. a [1,4,64,64] state is consumed as: for each of 4 "positions", a 64-slot
  vector table of width 64.

So to make a value retrievable we have to write it where THAT branch looks:
      logits_r[t,n] = <Qr[t], S[t,n]>
      Rm           = softmax(logits_r) @ wv_r(S)
  Writing vhat into S[:, t, :] as a set of rows means Qr[t] scores each row. The
  cleanest injection that survives this readout is to put the value on ONE row and
  rely on the softmax to select it -- i.e. make one row an exact copy of the value
  and leave the rest orthogonal/zero, so softmax picks it if Qr aligns with it.

Rather than guess again, this probe FIRST calibrates the write: for a single fact it
searches which of a few natural write patterns actually produces a logit shift that
depends on the value, and only then runs the loop with the winner. The calibration is
reported, so the choice is attributable instead of assumed.

Pre-registered verdicts identical to loop.7 so the two are comparable.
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
OUT = os.path.join(RUNS, "v2_loop_9_closed_fixed.json")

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

    say("== loop.9: closed loop, both defects fixed ==")

    torch.manual_seed(0)
    cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZE)
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda()
    c0 = m.sea_cells[0]
    say("wo_r_norm %.4f  alpha_r %s -> gate %.4f"
        % (float(c0.wo_r.weight.norm()),
           [round(float(c.alpha_r), 2) for c in m.sea_cells],
           float(torch.sigmoid(c0.alpha_r))))

    m.train()
    xp = torch.tensor([EV.encode("ab", EV.STOI)], device=dev)
    with torch.no_grad():
        _, sp = m(xp, None, state_in=None, return_state=True)
    st_shape = tuple(sp[0].shape)
    n_st = len(sp)
    say("state %d x %s   (read as [B,slots,ds,ds] -> readout sees [B,T=slots,n=ds])"
        % (n_st, st_shape))

    def make(key, val):
        return (EV.encode("键 %d 的值。只输出数字。" % key, EV.STOI),
                EV.encode(str(val), EV.STOI), str(val))

    # ---------------- calibration: which write pattern survives the readout? ----------------
    say("\n-- calibration: 4 write patterns, single fact (key 7 -> 213) --")
    prompt = EV.encode("键 7 的值。只输出数字。", EV.STOI)
    x = torch.tensor([prompt], device=dev)
    with torch.no_grad():
        base = m(x, None)[:, -1]

    d = torch.zeros(DS, device=dev)
    d[213 % DS] = 1.0
    d[(213 // DS) % DS] = 0.5

    patterns = {}
    # P1: broadcast the value on every slot row
    S = torch.zeros(st_shape, device=dev)
    for s in range(st_shape[1]):
        S[0, s] = d.unsqueeze(0).expand(st_shape[2], -1)
    patterns["P1 rows = value"] = S
    # P2: value on diagonal only
    S = torch.zeros(st_shape, device=dev)
    for s in range(st_shape[1]):
        S[0, s] = torch.diag(d)
    patterns["P2 diag = value"] = S
    # P3: value outer (value x value) -- a rank-1 matrix along the value direction
    S = torch.zeros(st_shape, device=dev)
    outer = torch.outer(d, d)
    for s in range(st_shape[1]):
        S[0, s] = outer
    patterns["P3 outer(v,v)"] = S
    # P4: one row carries the value, rest zero  (softmax can select it)
    S = torch.zeros(st_shape, device=dev)
    for s in range(st_shape[1]):
        S[0, s, 0] = d
    patterns["P4 row0 = value"] = S

    cal = []
    for name, S in patterns.items():
        st = [S.clone() for _ in range(n_st)]
        with torch.no_grad():
            lg = m(x, None, state_in=st)[:, -1]
        shift = float((lg - base).abs().max())
        cal.append({"pattern": name, "max_abs_shift": round(shift, 6),
                    "argmax": int(lg.argmax())})
        say("   %-20s max|dlogit| %10.6f  argmax %d" % (name, shift, int(lg.argmax())))

    # distinguishability: same pattern with a DIFFERENT value -> different logits?
    say("   (a usable pattern must also DIFFER for a different value)")
    for name, S in list(patterns.items()):
        d2 = torch.zeros(DS, device=dev)
        d2[214 % DS] = 1.0
        d2[(214 // DS) % DS] = 0.5
        if name == "P1 rows = value":
            S2 = torch.zeros(st_shape, device=dev)
            for s in range(st_shape[1]):
                S2[0, s] = d2.unsqueeze(0).expand(st_shape[2], -1)
        elif name == "P2 diag = value":
            S2 = torch.zeros(st_shape, device=dev)
            for s in range(st_shape[1]):
                S2[0, s] = torch.diag(d2)
        elif name == "P3 outer(v,v)":
            S2 = torch.zeros(st_shape, device=dev)
            o2 = torch.outer(d2, d2)
            for s in range(st_shape[1]):
                S2[0, s] = o2
        else:
            S2 = torch.zeros(st_shape, device=dev)
            for s in range(st_shape[1]):
                S2[0, s, 0] = d2
        st2 = [S2.clone() for _ in range(n_st)]
        with torch.no_grad():
            lg2 = m(x, None, state_in=st2)[:, -1]
        st1 = [patterns[name].clone() for _ in range(n_st)]
        with torch.no_grad():
            lg1 = m(x, None, state_in=st1)[:, -1]
        diff = float((lg1 - lg2).abs().max())
        for row in cal:
            if row["pattern"] == name:
                row["distinguishes_values"] = round(diff, 6)
        say("   %-20s value213 vs value214 -> max|dlogit| %10.6f" % (name, diff))

    out = {"calibration": cal}
    # pick the first pattern that both shifts and distinguishes
    usable = [r["pattern"] for r in cal
              if r.get("max_abs_shift", 0) > 1e-4 and r.get("distinguishes_values", 0) > 1e-4]
    out["usable_patterns"] = usable
    say("\n   usable patterns: %s" % (usable if usable else "NONE"))

    if not usable:
        out["verdict"] = "NO_WRITE_PATTERN_REACHES_READOUT"
        say("   VERDICT: NO_WRITE_PATTERN_REACHES_READOUT")
        json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
        say("DONE -> %s" % OUT)
        return

    # ---------------- run the loop with the winning pattern ----------------
    def make_state(vhat, pattern):
        S = torch.zeros(st_shape, device=dev)
        if pattern == "P1 rows = value":
            for s in range(st_shape[1]):
                S[0, s] = vhat.unsqueeze(0).expand(st_shape[2], -1)
        elif pattern == "P2 diag = value":
            for s in range(st_shape[1]):
                S[0, s] = torch.diag(vhat)
        elif pattern == "P3 outer(v,v)":
            o = torch.outer(vhat, vhat)
            for s in range(st_shape[1]):
                S[0, s] = o
        else:
            for s in range(st_shape[1]):
                S[0, s, 0] = vhat
        return [S.clone() for _ in range(n_st)]

    pattern = usable[0]
    say("\n-- using pattern: %s --" % pattern)

    def state_for(key, Mx, Vx):
        j, sim, vhat = read(Mx, code(key), Vx)
        return make_state(vhat, pattern), j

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

    tk = random.sample(range(1, 60), 16)
    tv = random.sample(range(200, 400), 16)
    Mt, Kt, Vt = build_memory(tk, tv)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-4)
    ce = torch.nn.CrossEntropyLoss()
    STEPS = 500
    hist = []
    say("training state->answer, %d steps" % STEPS)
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
        dd = len(set(preds))
        say("   %-32s exact %5.3f  distinct %2d  %s" % (tag, ok / len(ek), dd, preds[:6]))
        return {"arm": tag, "exact": round(ok / len(ek), 3), "distinct": dd, "preds": preds[:6]}

    arms = [score(Mg, Vg, "correct M"), score(Mw, Vw, "wrong M")]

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

    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
