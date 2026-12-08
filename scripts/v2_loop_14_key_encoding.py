"""loop.14: the key encoding was wrong, and that is why 1500 keys would not train.

Diagnosis (measured):
  Every prompt's first character "键" maps to <UNK> -- the 108-token vocab has no such
  character. That is the same in loop.12 and loop.13, so it cannot explain the difference.

  The difference is the KEY RANGE. loop.12 used keys 1..59; loop.13 used 1..2000.

  My code() mapped a whole integer to one slot:  code(t)[t % 64] = 1.0.
    - For t in 1..59 this is accidentally injective AND coincides with the token id of
      the decimal digit pair the model actually reads... but the model never sees "55"
      as one token, it sees '5','5'. So even loop.12's success was leaning on an
      accident plus the tiny key set.
    - For t up to 2000, t % 64 collides: 1847 % 64 = 55, same slot as key 55.
      Distinct keys therefore produced identical state encodings, which is exactly
      "train exact = 0.000, loss stuck at 7.83, distinct predictions rising" -- the
      model is guessing because the state does not carry which key was asked.

Fix: encode the key the way the MODEL reads it -- as its digit tokens -- by summing
each digit's token embedding direction into the code. That is injective for keys whose
digits differ, and it matches the prompt the model actually receives.

This probe is a controlled A/B on the SAME data:
    ENC-A  old:  code(t) one-hot at t % ds              (the broken one)
    ENC-B  new:  code = sum over digit tokens of one-hot(token_id(digit)) / n_digits
and reports train exact, held-out exact and the three arms for each, at 300 keys
(small enough to fit quickly, large enough that t % 64 collides: 300 > 64).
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
OUT = os.path.join(RUNS, "v2_loop_14_key_encoding.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
SIZE = dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
DS = 64
CHUNK = 50

N_TRAIN = 120
N_TEST = 60
KEY_RANGE = (1, 300)         # > ds, so t % 64 collides by construction
VAL_RANGE = (300, 900)


def say(*a):
    print(*a, flush=True)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import v2_p0_19_eval as EV
    import sod_layer as SL
    from sod_v1_config import SODConfig

    say("== loop.14: key encoding A/B (old modulo vs digit-sum) ==")
    say("vocab %d tokens; digits have ids %s"
        % (len(EV.TOKS), [EV.STOI.get(str(d)) for d in range(10)]))

    def enc_old(t, device=dev):
        v = torch.zeros(DS, device=device)
        v[t % DS] = 1.0
        return v

    def enc_new(t, device=dev):
        """Sum the one-hot of each DIGIT token, normalised. This is what the model reads."""
        s = str(t)
        v = torch.zeros(DS, device=device)
        for ch in s:
            tid = EV.STOI.get(ch)
            if tid is not None and tid < DS:
                v[tid] += 1.0
        return v / max(1.0, len(s))

    for name, fn in (("old(t%ds)", enc_old), ("new(digit-sum)", enc_new)):
        codes = {}
        for t in range(*KEY_RANGE):
            codes.setdefault(tuple(fn(t, "cpu").tolist()), []).append(t)
        dup = [(k, v) for k, v in codes.items() if len(v) > 1]
        say("   %-14s distinct codes for %d keys: %d   collisions: %d   max bucket %d"
            % (name, KEY_RANGE[1] - KEY_RANGE[0], len(codes), len(dup),
               max((len(v) for v in dup), default=1)))

    trk = random.sample(range(*KEY_RANGE), N_TRAIN)
    trv = random.sample(range(*VAL_RANGE), N_TRAIN)
    tek = random.sample([k for k in range(*KEY_RANGE) if k not in set(trk)], N_TEST)
    tev = random.sample(range(*VAL_RANGE), N_TEST)

    results = {}
    for enc_name, enc in (("old_t_mod_ds", enc_old), ("new_digit_sum", enc_new)):
        say("\n=== ENC: %s ===" % enc_name)
        torch.manual_seed(0)
        cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZE)
        for k, v in EXTRA.items():
            setattr(cfg, k, v)
        cfg.wo_r_zero_init = False
        m = SL.SODModel(cfg).cuda()
        m.lm_head.weight = torch.nn.Parameter(m.lm_head.weight.detach().clone())

        def is_trainable(name):
            if name in ("norm.w", "lm_head.weight"):
                return True
            return name.startswith("layers.") and name.endswith(
                (".sea.wo_r.weight", ".sea.s_R", ".sea.alpha_r"))

        ntr = 0
        for name, p in m.named_parameters():
            keep = is_trainable(name)
            p.requires_grad_(keep)
            ntr += p.numel() if keep else 0
        say("   trainable %d params" % ntr)

        def build(keys, vals):
            K = torch.stack([enc(k) for k in keys])
            V = torch.stack([enc(v) for v in vals])
            return V.T @ K, K, V

        def read(M, q, V):
            vhat = M @ q
            sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), V, dim=1)
            return int(sims.argmax()), vhat

        m.train()
        xp = torch.tensor([EV.encode("ab", EV.STOI)], device=dev)
        with torch.no_grad():
            _, sp = m(xp, None, state_in=None, return_state=True)
        st_shape = tuple(sp[0].shape)
        n_st = len(sp)

        def mk(vhat):
            S = torch.zeros(st_shape, device=dev)
            for s in range(st_shape[1]):
                S[0, s] = vhat.unsqueeze(0).expand(st_shape[2], -1)
            return [S.clone() for _ in range(n_st)]

        zero = [torch.zeros(st_shape, device=dev) for _ in range(n_st)]

        def make(key, val):
            return (EV.encode("k %d = ?" % key, EV.STOI),
                    EV.encode(str(val), EV.STOI), str(val))

        def gen(model, pids, St, max_new=4):
            st = St
            x = torch.tensor([pids], device=dev)
            with torch.no_grad():
                for s in range(0, x.shape[1], CHUNK):
                    lg, st = model(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
                    last = lg[:, -1]
                out, cur = [], last
                for _ in range(max_new):
                    nx = int(cur[0].argmax())
                    if nx == EV.EOS or nx in (0, 1):
                        break
                    out.append(nx)
                    lg2, _ = model(torch.tensor([[nx]], device=dev), None, state_in=st,
                                   return_state=True)
                    cur = lg2[:, -1]
            return "".join(EV.TOKS[i] for i in out if 0 <= i < len(EV.TOKS))

        Mt, _, Vt = build(trk, trv)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-4)
        ce = torch.nn.CrossEntropyLoss()
        STEPS = 1200
        hist = []
        for step in range(STEPS):
            i = step % N_TRAIN
            pids, aid, _ = make(trk[i], trv[i])
            _, vhat = read(Mt, enc(trk[i]), Vt)
            st = mk(vhat)
            x = torch.tensor([pids], device=dev)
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
            if (step + 1) % 400 == 0:
                say("   step %4d loss %.4f" % (step + 1, sum(hist[-100:]) / 100))

        m.eval()
        tr_ok = 0
        for i in range(0, N_TRAIN, max(1, N_TRAIN // 40)):
            pids, aid, ans = make(trk[i], trv[i])
            _, vhat = read(Mt, enc(trk[i]), Vt)
            tr_ok += (gen(m, pids, mk(vhat)).strip() == ans.strip())
        n_s = len(range(0, N_TRAIN, max(1, N_TRAIN // 40)))

        Mg, _, Vg = build(tek, tev)
        Mw, _, Vw = build(tek, random.sample(range(*VAL_RANGE), N_TEST))

        def score(Mx, Vx, tag):
            ok, preds = 0, []
            for i, k in enumerate(tek):
                pids, aid, ans = make(k, tev[i])
                _, vhat = read(Mx, enc(k), Vx)
                p = gen(m, pids, mk(vhat)).strip()
                preds.append(p)
                ok += (p == ans.strip())
            say("   %-12s %-22s exact %5.3f  distinct %2d  %s"
                % (enc_name, tag, ok / len(tek), len(set(preds)), preds[:4]))
            return {"arm": tag, "exact": round(ok / len(tek), 3),
                    "distinct": len(set(preds)), "preds": preds[:4]}

        arms = [score(Mg, Vg, "correct M"), score(Mw, Vw, "wrong M")]
        ok0, p0 = 0, []
        for i, k in enumerate(tek):
            pids, aid, ans = make(k, tev[i])
            p = gen(m, pids, zero).strip()
            p0.append(p)
            ok0 += (p == ans.strip())
        say("   %-12s %-22s exact %5.3f  distinct %2d  %s"
            % (enc_name, "zero state", ok0 / len(tek), len(set(p0)), p0[:4]))
        arms.append({"arm": "zero state", "exact": round(ok0 / len(tek), 3),
                     "distinct": len(set(p0)), "preds": p0[:4]})

        results[enc_name] = {
            "train_exact": round(tr_ok / n_s, 3),
            "loss_first": round(sum(hist[:100]) / 100, 4),
            "loss_last": round(sum(hist[-100:]) / 100, 4),
            "arms": arms}
        del m, opt
        torch.cuda.empty_cache()

    say("\n== reading ==")
    for k, v in results.items():
        say("   %-14s train %.3f  loss %.2f->%.2f  held-out correct %.3f  zero %.3f"
            % (k, v["train_exact"], v["loss_first"], v["loss_last"],
               v["arms"][0]["exact"], v["arms"][2]["exact"]))

    json.dump(results, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
