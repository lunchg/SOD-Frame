"""n3: is exact=0 a state problem or a decoding problem?

Every loop run so far ends with exact = 0.000 and predictions that are longer than the
target (values are 3 digits, predictions are 4). If EOS is never emitted, exact can
never be true no matter how well the state is read -- that is a different failure from
"the state is not read", and the two need different fixes.

This probe separates them with numbers that need no training:
  D1  is EOS ever the argmax at the answer position?         (teacher-forced, correct prefix)
  D2  what is the FIRST-token accuracy?                      (the state read-out's job)
  D3  is the first token a digit at all, and does it match?  (the read-out's job, stricter)
  D4  how many tokens does the model generate before EOS?    (free-running)

D2 is the key split: if the first token is often right while D1 says EOS never fires,
then the state pathway works and only the stopping criterion is broken.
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
OUT = os.path.join(RUNS, "v2_n3_decode_vs_state.json")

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
        v[(t // ds) % ds] += 0.5
    return v


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    say("== n3: decode vs state ==")
    say("vocab %d, EOS id %d, UNK id %d"
        % (len(enc), enc.stoi.get("</s>"), enc.unk))

    torch.manual_seed(0)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, **SIZE)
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
    say("trainable %d params" % ntr)

    # ---- data: 24 keys, values chosen so the length is FIXED (all 3 digits) ----
    keys = random.sample(range(1, 200), 24)
    vals = random.sample(range(300, 900), 24)      # every value is exactly 3 chars
    say("values all 3 digits: %s" % (all(len(str(v)) == 3 for v in vals)))

    K = torch.stack([code(k, DS, dev) for k in keys])
    V = torch.stack([code(v, DS, dev) for v in vals])
    M = V.T @ K

    m.train()
    xp = torch.tensor([enc.encode("ab")], device=dev)
    with torch.no_grad():
        _, sp = m(xp, None, state_in=None, return_state=True)
    st_shape = tuple(sp[0].shape)
    n_st = len(sp)

    def mk(vhat):
        S = torch.zeros(st_shape, device=dev)
        for s in range(st_shape[1]):
            S[0, s] = vhat.unsqueeze(0).expand(st_shape[2], -1)
        return [S.clone() for _ in range(n_st)]

    def read(k):
        vhat = M @ code(k, DS, dev)
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), V, dim=1)
        return int(sims.argmax()), vhat

    def prompt_of(k):
        return enc.encode("值 %d ?" % k)           # short, 100%% in-vocab, no template

    def ans_of(v):
        return enc.encode(str(v)) + [enc.stoi["</s>"]]

    # ---- train with EOS explicitly supervised ----
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-4)
    ce = torch.nn.CrossEntropyLoss()
    STEPS = 1500
    hist = []
    say("training %d steps (EOS supervised)" % STEPS)
    for step in range(STEPS):
        i = step % len(keys)
        pids = prompt_of(keys[i])
        aid = ans_of(vals[i])
        _, vhat = read(keys[i])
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
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        hist.append(float(loss.detach()))
        if (step + 1) % 300 == 0:
            say("   step %4d loss %.4f" % (step + 1, sum(hist[-100:]) / 100))

    m.eval()
    eos = enc.stoi["</s>"]
    say("\n== D1-D3: teacher-forced, 24 training keys ==")
    d1_eos = d1_ok = d3_ok = 0
    first_preds = []
    for i, k in enumerate(keys):
        pids = prompt_of(k)
        aid = ans_of(vals[i])
        _, vhat = read(k)
        st = mk(vhat)
        x = torch.tensor([pids], device=dev)
        with torch.no_grad():
            for s in range(0, x.shape[1], CHUNK):
                lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
                cur = lg[:, -1]
            # first token
            t0 = int(cur[0].argmax())
            first_preds.append(t0)
            d1_ok += (t0 == aid[0])
            # walk the TRUE prefix, ask for EOS at the end
            for j in range(len(aid) - 1):
                lg2, _ = m(torch.tensor([[aid[j]]], device=dev), None, state_in=st,
                           return_state=True)
                cur = lg2[:, -1]
            d1_eos += (int(cur[0].argmax()) == eos)
            # is the first token a digit at all?
            d3_ok += (t0 in [enc.stoi[d] for d in "0123456789"])

    say("   D1 first-token correct : %d/%d = %.3f" % (d1_ok, len(keys), d1_ok / len(keys)))
    say("   D2 EOS fires after 3 digits: %d/%d = %.3f"
        % (d1_eos, len(keys), d1_eos / len(keys)))
    say("   D3 first token is a digit   : %d/%d = %.3f"
        % (d3_ok, len(keys), d3_ok / len(keys)))
    say("   first predicted tokens: %s"
        % [(enc.tokens[t] if t < len(enc.tokens) else "?") for t in first_preds[:8]])
    say("   true first tokens     : %s" % [str(v)[0] for v in vals[:8]])

    say("\n== D4: free-running length ==")
    lens = []
    for i, k in enumerate(keys[:8]):
        pids = prompt_of(k)
        _, vhat = read(k)
        st = mk(vhat)
        x = torch.tensor([pids], device=dev)
        out = []
        with torch.no_grad():
            for s in range(0, x.shape[1], CHUNK):
                lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
                cur = lg[:, -1]
            for _ in range(8):
                nx = int(cur[0].argmax())
                if nx == eos:
                    break
                out.append(nx)
                lg2, _ = m(torch.tensor([[nx]], device=dev), None, state_in=st,
                           return_state=True)
                cur = lg2[:, -1]
        lens.append(len(out))
    say("   generated lengths (max 8): %s" % lens)

    out = {"vocab": len(enc), "trainable": ntr,
           "loss_first100": round(sum(hist[:100]) / 100, 4),
           "loss_last100": round(sum(hist[-100:]) / 100, 4),
           "D1_first_token_acc": round(d1_ok / len(keys), 3),
           "D2_eos_fires": round(d1_eos / len(keys), 3),
           "D3_first_is_digit": round(d3_ok / len(keys), 3),
           "D4_lengths": lens}
    if out["D2_eos_fires"] < 0.2 and out["D1_first_token_acc"] > 0.3:
        out["verdict"] = "STOPPING_IS_BROKEN_STATE_IS_READ"
    elif out["D1_first_token_acc"] < 0.1:
        out["verdict"] = "STATE_NOT_READ"
    else:
        out["verdict"] = "MIXED"
    say("\n   VERDICT: %s" % out["verdict"])

    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
