"""loop.12: the content signal dies at the LM head (loop.11: 0.52 at R -> 0.068 at
logits). loop.11 also showed every stage BEFORE that keeps 0.46-0.70, so nothing is
wrong with the matrix sea, the write, or the readout.

So train only the parts that sit between R and the answer, leave everything else frozen:
    trainable:   wo_r, s_R, alpha_r, lm_head, final norm weight
    frozen:      embedding, attention, FFN, W_w/W_k/wq_r/wv_r, all sea internals

Two questions, and they must not be mixed:
  Q1 can the content be READ AT ALL?      measure content/absence ratio at the logits
                                          after training, same metric as loop.11
  Q2 can it answer correctly?             exact-match on held-out keys, with the three
                                          arms (correct M / wrong M / zero state) that
                                          failed to distinguish before

The write pattern is fixed to P1 (rows = value), already calibrated in loop.9 as both
shifting and value-discriminating.

Pre-registered verdict, same rules as loop.7/loop.9 so results stay comparable.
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
OUT = os.path.join(RUNS, "v2_loop_12_head_only.json")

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
    return int(sims.argmax()), float(sims.max()), vhat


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

    xp = torch.tensor([EV.encode("ab", EV.STOI)], device=dev)
    m.train()
    with torch.no_grad():
        _, sp = m(xp, None, state_in=None, return_state=True)
    st_shape = tuple(sp[0].shape)
    n_st = len(sp)
    say("== loop.12: train only the head that reads the state ==")
    say("state %d x %s, alpha_r init %s" % (n_st, st_shape,
        [round(float(c.alpha_r), 2) for c in m.sea_cells]))

    def mk(vhat):
        S = torch.zeros(st_shape, device=dev)
        for s in range(st_shape[1]):
            S[0, s] = vhat.unsqueeze(0).expand(st_shape[2], -1)
        return [S.clone() for _ in range(n_st)]

    zero = [torch.zeros(st_shape, device=dev) for _ in range(n_st)]

    def make(key, val):
        return (EV.encode("键 %d 的值。只输出数字。" % key, EV.STOI),
                EV.encode(str(val), EV.STOI), str(val))

    def gen(model, pids, St, max_new=4):
        st = St
        x = torch.tensor([pids], device=dev)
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

    # ---------------- choose trainable set ----------------
    # NOTE: these are the names as actually registered (verified by printing
    # named_parameters). The first attempt guessed "lm_head.weight" / "norm.w" and
    # matched only 384 params -- lm_head is weight-tied to emb.weight, so it is only
    # reachable through "emb.weight", and wo_r lives under "layers.{i}.sea.".
    def is_trainable(name):
        if name in ("emb.weight", "norm.w"):
            return True
        if name.startswith("layers.") and name.endswith(
                (".sea.wo_r.weight", ".sea.s_R", ".sea.alpha_r")):
            return True
        return False

    n_train, n_total = 0, 0
    trainable_found = []
    for name, p in m.named_parameters():
        keep = is_trainable(name)
        p.requires_grad_(keep)
        n_total += p.numel()
        if keep:
            n_train += p.numel()
            trainable_found.append(name)
    say("trainable: %d / %d params (%.2f%%) across %d tensors"
        % (n_train, n_total, 100 * n_train / n_total, len(trainable_found)))
    say("  includes: %s ..." % ", ".join(trainable_found[:4]))
    say("frozen: attention, FFN, W_w/W_k/wq_r/wv_r, sea internals")

    # ---------------- Q1 baseline: content ratio BEFORE training ----------------
    def content_ratio():
        keys = [11, 12, 13, 14]
        Ma, _, Va = build_memory(keys, [211, 212, 213, 214])
        Mb, _, Vb = build_memory(keys, [311, 312, 313, 314])
        _, _, va = read(Ma, code(13), Va)
        _, _, vb = read(Mb, code(13), Vb)
        x = torch.tensor([EV.encode("键 13 的值。只输出数字。", EV.STOI)], device=dev)
        lgs = {}
        for nm, st in (("a", mk(va)), ("b", mk(vb)), ("z", zero)):
            m.eval()
            with torch.no_grad():
                lgs[nm] = m(x, None, state_in=st)[:, -1]
        cab = float((lgs["a"] - lgs["b"]).abs().max())
        caz = float((lgs["a"] - lgs["z"]).abs().max())
        return cab, caz, cab / caz if caz > 1e-12 else float("nan")

    cab0, caz0, r0 = content_ratio()
    say("\nQ1 before training: content %.6f  absence %.6f  ratio %.4f"
        % (cab0, caz0, r0))

    # ---------------- train ----------------
    tk = random.sample(range(1, 60), 16)
    tv = random.sample(range(200, 400), 16)
    Mt, Kt, Vt = build_memory(tk, tv)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-4)
    ce = torch.nn.CrossEntropyLoss()
    STEPS = 600
    hist = []
    m.train()
    say("\ntraining %d steps (head only)" % STEPS)
    for step in range(STEPS):
        i = step % len(tk)
        pids, aid, _ = make(tk[i], tv[i])
        _, _, vhat = read(Mt, code(tk[i]), Vt)
        St = mk(vhat)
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
        if (step + 1) % 150 == 0:
            say("   step %3d  loss %.4f" % (step + 1, sum(hist[-50:]) / 50))

    cab1, caz1, r1 = content_ratio()
    say("\nQ1 after training:  content %.6f  absence %.6f  ratio %.4f"
        % (cab1, caz1, r1))
    say("   -> content/absence ratio %.4f -> %.4f (%.1fx)"
        % (r0, r1, r1 / r0 if r0 else float("nan")))

    # ---------------- Q2: three arms, held-out keys ----------------
    m.eval()
    ek = random.sample(range(1, 60), 16)
    ev = random.sample(range(200, 400), 16)
    Mg, _, Vg = build_memory(ek, ev)
    Mw, _, Vw = build_memory(ek, random.sample(range(200, 400), 16))

    def score(Mx, Vx, tag):
        ok, preds = 0, []
        for i, k in enumerate(ek):
            pids, aid, ans = make(k, ev[i])
            _, _, vhat = read(Mx, code(k), Vx)
            p = gen(m, pids, mk(vhat)).strip()
            preds.append(p)
            ok += (p == ans.strip())
        dd = len(set(preds))
        say("   %-30s exact %5.3f  distinct %2d  %s" % (tag, ok / len(ek), dd, preds[:6]))
        return {"arm": tag, "exact": round(ok / len(ek), 3), "distinct": dd,
                "preds": preds[:6]}

    say("\nQ2 held-out evaluation")
    arms = [score(Mg, Vg, "correct M"), score(Mw, Vw, "wrong M")]
    ok0, p0 = 0, []
    for i, k in enumerate(ek):
        pids, aid, ans = make(k, ev[i])
        p = gen(m, pids, zero).strip()
        p0.append(p)
        ok0 += (p == ans.strip())
    say("   %-30s exact %5.3f  distinct %2d  %s"
        % ("zero state", ok0 / len(ek), len(set(p0)), p0[:6]))
    arms.append({"arm": "zero state", "exact": round(ok0 / len(ek), 3),
                 "distinct": len(set(p0)), "preds": p0[:6]})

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

    out = {"trainable_params": n_train, "trainable_pct": round(100 * n_train / n_total, 2),
           "Q1_ratio_before": round(r0, 4), "Q1_ratio_after": round(r1, 4),
           "Q1_gain": round(r1 / r0, 2) if r0 else None,
           "loss_first50": round(sum(hist[:50]) / 50, 4),
           "loss_last50": round(sum(hist[-50:]) / 50, 4),
           "arms": arms, "verdict": v}
    say("\n   loss %.4f -> %.4f" % (out["loss_first50"], out["loss_last50"]))
    say("   VERDICT Q2: %s" % v)
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
