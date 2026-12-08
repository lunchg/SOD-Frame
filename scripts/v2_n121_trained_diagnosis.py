"""n121: train the model for real, save it, then re-run n120's diagnosis.

n120 was run on a freshly initialised model and concluded that states do not track their
texts (text-state correlation -0.074). The obvious objection is "it was untrained", and
this project's rule is that such an objection gets tested, not assumed. Two outcomes:

  correlation rises    -> the address space becomes content-bearing with training, and
                          n119/n120's negative was a property of the random init
  correlation stays low -> the state layout itself does not carry content, and the
                          address must come from a separate mechanism (the adapter layer)

This also fixes a standing gap: n106/n107 trained 4000 steps and threw the result away
because neither script calls torch.save.

Corpus split is physical, as in n107: train on offset 0, hold out at 30 MB and 600 MB.
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n121_trained_diagnosis.json")
CKPT = os.path.join(RUNS, "ckpt_n121_trained.pt")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def say(*a):
    print(*a, flush=True)


def read_text(nchars, offset):
    with io.open(CORPUS, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(int(nchars * 3.2))
    for cut in range(4):
        try:
            return raw[:len(raw) - cut].decode("utf-8")[:nchars]
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")[:nchars]


def build_cfg(vocab):
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=vocab, grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    return cfg


def diagnose(model, enc, text, tag, nchunks=120, nprobe=60):
    """the same three measurements as n120, on whatever model is passed in"""
    chunks = [text[i * 1024:(i + 1) * 1024] for i in range(nchunks)]
    chunks = [c for c in chunks if len(c) > 100]

    def state_of(ids, T=512):
        st = None
        with torch.no_grad():
            for s in range(0, len(ids), T):
                ch = ids[s:s + T]
                if len(ch) < 8:
                    break
                x = torch.tensor([ch], device="cuda")
                _, st = model(x, None, state_in=st, return_state=True)
        return st

    def flat(st):
        return torch.cat([s[0].reshape(-1) for s in st if s is not None]).detach()

    states = [flat(state_of(enc.encode(c))) for c in chunks]
    M = torch.stack(states)
    Mn = M / M.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    S = Mn @ Mn.T
    off = S[~torch.eye(S.shape[0], dtype=torch.bool, device=S.device)]

    def bigrams(t):
        return set(t[i:i + 2] for i in range(len(t) - 1))
    B = [bigrams(c) for c in chunks]
    td, sd = [], []
    for i in range(0, min(60, len(B))):
        for j in range(i + 1, min(60, len(B))):
            inter = len(B[i] & B[j])
            union = len(B[i] | B[j]) or 1
            td.append(1.0 - inter / union)
            sd.append(1.0 - float(S[i, j]))
    td_t = torch.tensor(td)
    sd_t = torch.tensor(sd)
    corr = (float(torch.corrcoef(torch.stack([td_t, sd_t]))[0, 1])
            if float(td_t.std()) > 1e-9 and float(sd_t.std()) > 1e-9 else float("nan"))

    hits = 0
    own_sum = other_sum = 0.0
    for i in range(min(nprobe, len(chunks))):
        ch = chunks[i]
        start = len(ch) // 3
        qs = flat(state_of(enc.encode(ch[start:start + 60])))
        qn = qs / qs.norm().clamp_min(1e-9)
        sims = Mn @ qn
        own = float(sims[i])
        others = torch.cat([sims[:i], sims[i + 1:]])
        hits += int(own > float(others.max()))
        own_sum += own
        other_sum += float(others.max())
    np_ = min(nprobe, len(chunks))
    say("   [%s] mean block cosine %.4f | text-state corr %+.4f | own wins %d/%d"
        % (tag, float(off.mean()), corr, hits, np_))
    return {"tag": tag, "mean_pairwise_cosine": round(float(off.mean()), 4),
            "text_state_correlation": round(corr, 4),
            "own_wins": hits, "n_probe": np_,
            "own_sim": round(own_sum / np_, 4),
            "best_other_sim": round(other_sum / np_, 4)}


def main(steps=4000, T=128, B=8, lr=3e-4):
    import oc_enc
    import sod_layer as SL

    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    torch.manual_seed(0)
    cfg = build_cfg(len(enc))
    model = SL.SODModel(cfg).cuda()

    # ---- training corpus (offset 0) ----
    train_text = read_text(4_000_000, 0)
    ids = torch.tensor(enc.encode(train_text), dtype=torch.long)
    say("train tokens %d, T=%d B=%d" % (len(ids), T, B))
    ntile = len(ids) // (T + 1)
    say("tiles available %d, one epoch would be %d steps" % (ntile, ntile // B))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
    ce = torch.nn.CrossEntropyLoss()
    model.train()

    hold_text = read_text(200_000, 30_000_000)
    hold_ids = torch.tensor(enc.encode(hold_text), dtype=torch.long)

    def holdout_loss(nb=8):
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for b in range(nb):
                s = b * (T + 1) * 97 % max(1, len(hold_ids) - T - 1)
                x = hold_ids[s:s + T].unsqueeze(0).cuda()
                y = hold_ids[s + 1:s + T + 1].unsqueeze(0).cuda()
                lg, _ = model(x, None, state_in=None, return_state=True)
                tot += float(ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)))
        model.train()
        return tot / nb

    say("\ntraining %d steps..." % steps)
    t0 = time.time()
    acc = []
    for step in range(1, steps + 1):
        offs = (torch.randint(0, max(1, ntile - B), (B,)) * (T + 1)).tolist()
        x = torch.stack([ids[o:o + T] for o in offs]).cuda()
        y = torch.stack([ids[o + 1:o + T + 1] for o in offs]).cuda()
        lg, _ = model(x, None, state_in=None, return_state=True)
        loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        acc.append(float(loss.detach()))
        if step % 500 == 0:
            el = time.time() - t0
            say("   step %5d  train %.4f  holdout %.4f  %.0fs (%.0f tok/s)"
                % (step, sum(acc[-100:]) / len(acc[-100:]), holdout_loss(),
                   el, step * T * B / el))
    torch.cuda.synchronize()
    dt = time.time() - t0
    say("trained in %.0fs (%.1f min)" % (dt, dt / 60))

    # ---- save it: the thing n106/n107 never did ----
    torch.save({"model": model.state_dict(), "cfg": vars(cfg),
                "steps": steps, "vocab": len(enc),
                "train_loss": sum(acc[-100:]) / 100}, CKPT)
    say("saved -> %s (%.1f MB)" % (CKPT, os.path.getsize(CKPT) / 1e6))

    # ---- re-diagnose BEFORE and AFTER ----
    say("\n== diagnosis: random init vs trained ==")
    torch.manual_seed(0)
    fresh = SL.SODModel(build_cfg(len(enc))).cuda().eval()
    diag_text = read_text(160_000, 30_000_000)
    before = diagnose(fresh, enc, diag_text, "random init")
    del fresh
    torch.cuda.empty_cache()
    model.eval()
    after = diagnose(model, enc, diag_text, "trained %d" % steps)

    say("\n== reading ==")
    d_corr = after["text_state_correlation"] - before["text_state_correlation"]
    say("   text-state correlation: %+.4f (init) -> %+.4f (trained), delta %+.4f"
        % (before["text_state_correlation"], after["text_state_correlation"], d_corr))
    say("   own-chunk-wins: %d/%d -> %d/%d"
        % (before["own_wins"], before["n_probe"], after["own_wins"], after["n_probe"]))
    if after["text_state_correlation"] > 0.3:
        verdict = ("TRAINING FIXES IT -- the state becomes content-bearing. The address "
                   "space is real and the adapter layer can be a light reranker.")
    elif d_corr > 0.15:
        verdict = ("TRAINING MOVES IT -- correlation rises %+.3f but stays below the 0.3 "
                   "bar. The state carries some content; addressing needs a real adapter." % d_corr)
    else:
        verdict = ("TRAINING DOES NOT FIX IT -- correlation %+.3f after %d steps. The state "
                   "layout does not carry content at this scale; addressing must come from a "
                   "separate mechanism, not from the state vector."
                   % (after["text_state_correlation"], steps))
    say("   -> %s" % verdict)

    res = {"steps": steps, "train_minutes": round(dt / 60, 1),
           "ckpt": CKPT, "ckpt_MB": round(os.path.getsize(CKPT) / 1e6, 1),
           "train_loss_end": round(sum(acc[-100:]) / 100, 4),
           "before": before, "after": after,
           "corr_delta": round(d_corr, 4), "verdict": verdict}
    json.dump(res, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
