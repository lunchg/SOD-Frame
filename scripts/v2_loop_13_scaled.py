"""loop.13: same head-only training, but with a training set big enough that held-out
means something.

loop.12 established the pipeline works:
    content/absence ratio at the logits: 0.075 -> 0.933  (12.4x)
but held-out exact was 0.000, and the reason is visible in the setup: only 16 training
keys, 600 steps, 189K trainable params. Learning to map a state to an answer on 16
examples is memorisation, and D7 says a held-out set that small cannot distinguish
"learned" from "remembered".

This run keeps everything identical except the data:
    training keys   16 -> 1500   (keys drawn from 1..2000, values from 2000..4000)
    test keys       disjoint, 200
    steps           600 -> 3000
    verdict needs the three arms to separate, which memorisation cannot fake,
    because the test keys were never written during training.

Pre-registered criteria (unchanged from loop.7/loop.9/loop.12 so all runs compare):
    MODEL_OUTPUT_CONSTANT   distinct <= 1
    M_IS_THE_SOURCE         correct >= 0.80 and zero <= 0.20 and wrong <= 0.30
    STATE_IGNORED_OR_LEAK   correct >= 0.80 and wrong >= 0.80
    PARTIAL_STATE_USE       correct > zero + 0.20
    INCONCLUSIVE            otherwise

Two new diagnostics, because the last run's failure mode deserves a direct readout:
    TRAIN exact on the 1500 training keys   (sanity: can it fit at all)
    key-collision count                      (how many distinct keys map to one code)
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
OUT = os.path.join(RUNS, "v2_loop_13_scaled.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
SIZE = dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
DS = 64
CHUNK = 50

N_TRAIN = 1500
N_TEST = 200
KEY_RANGE = (1, 2000)
VAL_RANGE = (2000, 4000)


def say(*a):
    print(*a, flush=True)


def code(t, ds=DS, device="cuda"):
    """Distinct-ish code for arbitrary token ids.

    With ds=64 and t up to 4000 there are more ids than dimensions, so codes MUST
    collide. We measure the collision count instead of pretending it does not happen;
    if collisions are the reason for failure, that is the finding.
    """
    v = torch.zeros(ds, device=device)
    v[t % ds] = 1.0
    v[(t // ds) % ds] += 0.5
    v[(t // (ds * ds)) % ds] += 0.25
    return v


def collision_stats(ids):
    seen = {}
    for i in ids:
        k = tuple(code(i, device="cpu").tolist())
        seen.setdefault(k, []).append(i)
    dup = {k: v for k, v in seen.items() if len(v) > 1}
    return len(seen), len(dup), max((len(v) for v in dup.values()), default=1)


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

    say("== loop.13: head-only training, scaled data ==")

    trk = random.sample(range(*KEY_RANGE), N_TRAIN)
    trv = random.sample(range(*VAL_RANGE), N_TRAIN)
    tek = random.sample([k for k in range(*KEY_RANGE) if k not in set(trk)], N_TEST)
    tev = random.sample(range(*VAL_RANGE), N_TEST)

    u_k, d_k, m_k = collision_stats(trk + tek)
    u_v, d_v, m_v = collision_stats(trv + tev)
    say("keys %d -> %d distinct codes (%d collide, max bucket %d)"
        % (len(trk + tek), u_k, d_k, m_k))
    say("vals %d -> %d distinct codes (%d collide, max bucket %d)"
        % (len(trv + tev), u_v, d_v, m_v))

    torch.manual_seed(0)
    cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZE)
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda()
    # Break the emb/lm_head weight tie so the output projection can be trained without
    # disturbing the input embedding (see is_trainable below).
    m.lm_head.weight = torch.nn.Parameter(m.lm_head.weight.detach().clone())
    say("lm_head untied from emb: %s vs %s"
        % (tuple(m.lm_head.weight.shape), tuple(m.emb.weight.shape)))

    def is_trainable(name):
        # loop.13a FAILED with MODEL_OUTPUT_CONSTANT on 1500 keys while loop.12 fitted
        # 16 keys to loss 1.83. The difference that matters: emb.weight is weight-tied
        # to lm_head, so training it pulls the INPUT embedding and the OUTPUT projection
        # with one gradient. With many keys that coupling has no cheap solution and the
        # model collapses to a constant (the P0.87 failure shape again).
        # Fix: emb is untied above, emb stays frozen, lm_head trains on its own.
        if name in ("norm.w", "lm_head.weight"):
            return True
        if name.startswith("layers.") and name.endswith(
                (".sea.wo_r.weight", ".sea.s_R", ".sea.alpha_r")):
            return True
        return False

    n_train, n_total = 0, 0
    for name, p in m.named_parameters():
        keep = is_trainable(name)
        p.requires_grad_(keep)
        n_total += p.numel()
        n_train += p.numel() if keep else 0
    say("trainable %d / %d (%.2f%%)" % (n_train, n_total, 100 * n_train / n_total))

    m.train()
    xp = torch.tensor([EV.encode("ab", EV.STOI)], device=dev)
    with torch.no_grad():
        _, sp = m(xp, None, state_in=None, return_state=True)
    st_shape = tuple(sp[0].shape)
    n_st = len(sp)
    zero = [torch.zeros(st_shape, device=dev) for _ in range(n_st)]

    def mk(vhat):
        S = torch.zeros(st_shape, device=dev)
        for s in range(st_shape[1]):
            S[0, s] = vhat.unsqueeze(0).expand(st_shape[2], -1)
        return [S.clone() for _ in range(n_st)]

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

    # ---- train ----
    Mt, Kt, Vt = build_memory(trk, trv)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-4)
    ce = torch.nn.CrossEntropyLoss()
    STEPS = 3000
    hist = []
    say("training %d steps on %d keys" % (STEPS, N_TRAIN))
    for step in range(STEPS):
        i = step % N_TRAIN
        pids, aid, _ = make(trk[i], trv[i])
        _, _, vhat = read(Mt, code(trk[i]), Vt)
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
        if (step + 1) % 500 == 0:
            say("   step %4d  loss %.4f" % (step + 1, sum(hist[-100:]) / 100))

    m.eval()
    say("\nloss %.4f -> %.4f" % (sum(hist[:100]) / 100, sum(hist[-100:]) / 100))

    # ---- diagnostics ----
    say("\n-- TRAIN sanity (can it fit the training keys at all?) --")
    tr_ok = 0
    for i in range(0, N_TRAIN, max(1, N_TRAIN // 100)):
        pids, aid, ans = make(trk[i], trv[i])
        _, _, vhat = read(Mt, code(trk[i]), Vt)
        pred = gen(m, pids, mk(vhat)).strip()
        tr_ok += (pred == ans.strip())
    n_s = len(range(0, N_TRAIN, max(1, N_TRAIN // 100)))
    say("   train exact %.3f (%d sampled)" % (tr_ok / n_s, n_s))

    # ---- held-out, three arms ----
    Mg, _, Vg = build_memory(tek, tev)
    Mw, _, Vw = build_memory(tek, random.sample(range(*VAL_RANGE), N_TEST))

    def score(Mx, Vx, tag):
        ok, preds = 0, []
        for i, k in enumerate(tek):
            pids, aid, ans = make(k, tev[i])
            _, _, vhat = read(Mx, code(k), Vx)
            p = gen(m, pids, mk(vhat)).strip()
            preds.append(p)
            ok += (p == ans.strip())
        dd = len(set(preds))
        say("   %-30s exact %5.3f  distinct %3d  %s"
            % (tag, ok / len(tek), dd, preds[:5]))
        return {"arm": tag, "exact": round(ok / len(tek), 3), "distinct": dd,
                "preds": preds[:5]}

    say("\n-- held-out (%d unseen keys) --" % N_TEST)
    arms = [score(Mg, Vg, "correct M"), score(Mw, Vw, "wrong M")]
    ok0, p0 = 0, []
    for i, k in enumerate(tek):
        pids, aid, ans = make(k, tev[i])
        p = gen(m, pids, zero).strip()
        p0.append(p)
        ok0 += (p == ans.strip())
    say("   %-30s exact %5.3f  distinct %3d  %s"
        % ("zero state", ok0 / len(tek), len(set(p0)), p0[:5]))
    arms.append({"arm": "zero state", "exact": round(ok0 / len(tek), 3),
                 "distinct": len(set(p0)), "preds": p0[:5]})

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
    say("\n   VERDICT: %s" % v)

    out = {"n_train": N_TRAIN, "n_test": N_TEST, "steps": STEPS,
           "trainable": n_train, "collisions": {"keys": [u_k, d_k, m_k],
                                                "vals": [u_v, d_v, m_v]},
           "loss_first100": round(sum(hist[:100]) / 100, 4),
           "loss_last100": round(sum(hist[-100:]) / 100, 4),
           "train_sanity_exact": round(tr_ok / n_s, 3),
           "arms": arms, "verdict": v}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
