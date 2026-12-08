"""loop.1b: the same end-to-end loop, with the readout bug fixed.

loop.1 failed HALF A at 0.062, and the failure was mine, not the architecture's:

  wrong  w = solve(G, K @ (M @ q))          # K @ M @ q is not G^-1 K M q
  right  v_hat = M @ q, cosine against the  # exact when keys are orthonormal
         written values

When keys are one-hot (orthonormal), M @ k_j is EXACTLY v_j, so the projection
readout is exact and no solve is needed. Both readouts are reported so a "1.000"
can be attributed to the mechanism rather than to a lucky formula:
  R1  projection   v_hat = M @ q, argmax_i cos(v_hat, V_i)
  R2  gram         V_all = (M K^T) G^-1, argmax_j cos(M@q, V_all[:,j])

HALF B: does the model answer FROM the state? Prompt names the key and never holds
the value, so a correct answer can only come from M. Three arms: correct M, wrong M
(same keys other values), zero state. distinct-prediction count is printed beside
the accuracy because a single distinct answer makes accuracy meaningless (P0.87).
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
OUT = os.path.join(RUNS, "v2_loop_1b_endtoend.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
CHUNK = 50
SIZE = dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
DS = 64


def say(*a):
    print(*a, flush=True)


def token_code(t, ds=DS, device="cuda"):
    """Distinct deterministic code. One-hot while t < ds -> orthonormal."""
    v = torch.zeros(ds, device=device)
    v[t % ds] = 1.0
    if t >= ds:
        v[(t // ds) % ds] = 0.5
    return v


def build_memory(keys, vals, ds=DS, device="cuda"):
    K = torch.stack([token_code(k, ds, device) for k in keys])
    V = torch.stack([token_code(v, ds, device) for v in vals])
    return V.T @ K, K, V


def read_R1(M, q, V):
    vhat = M @ q
    sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), V, dim=1)
    j = int(sims.argmax())
    return j, float(sims[j]), vhat


def read_R2(M, q, K, V, eps=1e-6):
    G = K @ K.T + eps * torch.eye(K.shape[0], device=K.device)
    Vall = (M @ K.T) @ torch.linalg.inv(G)
    vhat = M @ q
    sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
    j = int(sims.argmax())
    return j, float(sims[j]), Vall


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import v2_p0_19_eval as EV
    import sod_layer as SL
    from sod_v1_config import SODConfig

    say("== loop.1b: compressed knowledge -> model's own state ==")
    out = {"ds": DS}

    # ============================== HALF A ==============================
    say("\n-- HALF A: can M hold and return K facts? --")

    def acc(keys, vals, reader, M=None, K=None, V=None):
        if M is None:
            M, K, V = build_memory(keys, vals)
        hit = 0
        for i, k in enumerate(keys):
            if reader == "R1":
                j, _, _ = read_R1(M, token_code(k), V)
            else:
                j, _, _ = read_R2(M, token_code(k), K, V)
            hit += (j == i)
        return hit / len(keys)

    ladder = []
    for N in (4, 8, 16, 32, 64, 96, 128):
        keys = random.sample(range(1, 200), N)
        vals = random.sample(range(200, 400), N)
        r1 = acc(keys, vals, "R1")
        r2 = acc(keys, vals, "R2")
        ladder.append({"K": N, "R1": round(r1, 3), "R2": round(r2, 3)})
        say("   K=%-4d R1(projection) %.3f   R2(gram) %.3f" % (N, r1, r2))
    out["half_a_capacity"] = ladder

    keys32 = random.sample(range(1, 60), 32)
    vals32 = random.sample(range(200, 400), 32)
    M, K, V = build_memory(keys32, vals32)

    absent = [k for k in range(1, 60) if k not in keys32][:8]
    cos_absent = []
    for k in absent:
        _, s, _ = read_R1(M, token_code(k), V)
        cos_absent.append(round(s, 3))
    say("   control: never-written keys -> best cos %s" % cos_absent[:5])
    out["control_absent_cos"] = cos_absent

    more_k = [k for k in range(1, 60) if k not in keys32][:32]
    more_v = random.sample(range(200, 400), len(more_k))
    Mall, Kall, Vall = build_memory(keys32 + more_k, vals32 + more_v)
    hit = sum(1 for i, k in enumerate(keys32)
              if read_R1(Mall, token_code(k), Vall)[0] == i)
    say("   context swap: first 32 after %d total writes -> %d/32 = %.3f"
        % (len(keys32) + len(more_k), hit, hit / 32))
    out["after_extension_first_half"] = round(hit / 32, 3)

    # ============================== HALF B ==============================
    say("\n-- HALF B: does the model answer FROM the state? --")
    torch.manual_seed(0)
    cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZE)
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    m = SL.SODModel(cfg).cuda()
    npar = sum(p.numel() for p in m.parameters()) / 1e6
    say("   model %.1fM params" % npar)

    m.train()
    probe = torch.tensor([EV.encode("ab", EV.STOI)], device=dev)
    with torch.no_grad():
        _, sp = m(probe, None, state_in=None, return_state=True)
    # Measured: the persistent state is a LIST of one [1,slots,ds,ds] matrix per layer.
    if isinstance(sp, (list, tuple)):
        st_shape = tuple(sp[0].shape)
        n_states = len(sp)
    else:
        st_shape = tuple(sp.shape)
        n_states = 1
    say("   persistent state: %d tensor(s) of %s (measured)" % (n_states, st_shape))
    out["state_shape"] = "%d x %s" % (n_states, st_shape)

    def make_item(key, val):
        return (EV.encode("key %d = ?" % key, EV.STOI),
                EV.encode(str(val), EV.STOI), str(val))

    def state_for(key, Mx, Vx):
        """Fill EVERY layer's matrix state with the memory read-out.

        The state is a per-layer [1,slots,ds,ds] matrix. We write the retrieved
        value into it as an outer product on the diagonal slot, which is the same
        algebra the matrix sea itself uses (M = sum v k^T): here the "key" is a
        fixed slot selector, so the read-out is exactly v on the diagonal.
        """
        j, sim, vhat = read_R1(Mx, token_code(key), Vx)
        states = []
        for _ in range(n_states):
            S = torch.zeros(st_shape, device=dev)
            slots = st_shape[1]
            for s in range(slots):
                S[0, s] = torch.diag(vhat)
            states.append(S)
        return states, j

    def gen(model, pids, St, max_new=3):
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

    tk = random.sample(range(1, 60), 24)
    tv = random.sample(range(200, 400), 24)
    Mt, Kt, Vt = build_memory(tk, tv)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    ce = torch.nn.CrossEntropyLoss()
    m.train()
    STEPS = 400
    hist = []
    say("   training state->answer (%d steps)..." % STEPS)
    for step in range(STEPS):
        i = step % len(tk)
        pids, aid, _ = make_item(tk[i], tv[i])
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
            say("      step %3d  loss %.4f" % (step + 1, sum(hist[-50:]) / 50))

    m.eval()
    tkeys = random.sample(range(1, 60), 16)
    tvals = random.sample(range(200, 400), 16)
    Mg, Kg, Vg = build_memory(tkeys, tvals)
    other = random.sample(range(200, 400), 16)
    Mw, Kw, Vw = build_memory(tkeys, other)

    def score(Mx, Vx, tag):
        ok, preds = 0, []
        for i, k in enumerate(tkeys):
            pids, aid, ans = make_item(k, tvals[i])
            St, _ = state_for(k, Mx, Vx)
            p = gen(m, pids, St).strip()
            preds.append(p)
            ok += (p == ans.strip())
        d = len(set(preds))
        say("   %-30s exact %5.3f  distinct %d  %s" % (tag, ok / len(tkeys), d, preds[:6]))
        return {"arm": tag, "exact": round(ok / len(tkeys), 3), "distinct": d,
                "preds": preds[:6]}

    arms = [score(Mg, Vg, "B1 correct M"), score(Mw, Vw, "B2 wrong M")]

    zero = [torch.zeros(st_shape, device=dev) for _ in range(n_states)]
    ok0, p0 = 0, []
    for i, k in enumerate(tkeys):
        pids, aid, ans = make_item(k, tvals[i])
        p = gen(m, pids, zero).strip()
        p0.append(p)
        ok0 += (p == ans.strip())
    say("   %-30s exact %5.3f  distinct %d  %s"
        % ("B3 zero state", ok0 / len(tkeys), len(set(p0)), p0[:6]))
    arms.append({"arm": "B3 zero state", "exact": round(ok0 / len(tkeys), 3),
                 "distinct": len(set(p0)), "preds": p0[:6]})

    out["half_b"] = {"params_M": npar, "steps": STEPS,
                     "loss_first50": round(sum(hist[:50]) / 50, 4),
                     "loss_last50": round(sum(hist[-50:]) / 50, 4), "arms": arms}

    b1, b2, b3 = arms[0]["exact"], arms[1]["exact"], arms[2]["exact"]
    if arms[0]["distinct"] <= 1:
        verdict = "MODEL_OUTPUT_CONSTANT"
    elif b1 >= 0.8 and b3 <= 0.2:
        verdict = "M_IS_THE_SOURCE"
    elif b1 >= 0.8 and b2 >= 0.8:
        verdict = "STATE_IGNORED"
    else:
        verdict = "INCONCLUSIVE"
    out["verdict"] = verdict
    say("\n   VERDICT: %s" % verdict)

    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
