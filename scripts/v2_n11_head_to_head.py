"""n11: the measured head-to-head -- two-track (OC store + token extract) vs
model-generate, on the SAME questions, measuring peak VRAM, training, and accuracy.

Why this must be measured rather than reasoned about:
    the claim is "two-track drops VRAM by an order of magnitude". A paper comparison
    would repeat P2.15's mistake (predicted 70%, measured 31%). So both routes run the
    same questions in the same process, and torch.cuda.max_memory_reserved() is read
    after a synchronise -- no algebra.

Route B  two-track
    store  M = sum v_i k_i^T          (v = token embedding projected to ds)
    locate q = key
    read   v_hat = M q                (Gram, closed form)
    emit   token = argmax cos(v_hat, Ed)
    trained: ZERO

Route A  model generates
    the model receives the value only through state_in and must emit the digits
    trained: the head (emb is untied; lm_head/norm/wo_r/s_R/alpha_r)

Same questions both ways: (key -> 3-digit value), K stored pairs, Q queried.
Criterion: exact string match. Controls: an unwritten key must be refused, or the
accuracy is not trustworthy -- n10's control came back cos=1.000 for an unwritten key,
which is exactly the failure this probe has to avoid, so the refusal test is fixed here:
an unwritten key is refused when its best cosine falls below a threshold that is
calibrated from the written keys' own cosine distribution.

Outputs per route: peak_reserved_MB, trained_params, train_steps, exact, refuse_rate.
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
OUT = os.path.join(RUNS, "v2_n11_head_to_head.json")

DS = 64
CHUNK = 50
K_STORE = 32          # inside ds, so the OC side is in its exact zone
Q_QUERY = 32
N_TRAIN_KEYS = 32


def say(*a):
    print(*a, flush=True)


def peak():
    torch.cuda.synchronize()
    return torch.cuda.max_memory_reserved() / 1e6


def clean():
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    digit_ids = [enc.stoi[d] for d in "0123456789"]

    # questions: key k has a 3-digit value made of single-token digits
    keys = random.sample(range(1, 400), K_STORE)
    vals = ["".join(random.choice("0123456789") for _ in range(3)) for _ in range(K_STORE)]

    say("== n11: two-track vs model-generate, same questions ==")
    say("stored %d pairs, queried %d; values are 3-digit strings" % (K_STORE, Q_QUERY))

    cfg = SODConfig(vocab_size=len(enc), d_model=384, n_layers=6, n_heads=6,
                    d_state=DS, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True),
                 ("no_sea", False), ("no_ffn", False), ("state_direct", False),
                 ("grad_checkpoint", False)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False

    # shared token side: the same embedding table for both routes
    torch.manual_seed(0)
    m = SL.SODModel(cfg).cuda()
    E = m.emb.weight.detach().clone()
    torch.manual_seed(1)
    P = torch.randn(384, DS, device=dev) / (384 ** 0.5)
    Ed = E @ P
    Ed = Ed / Ed.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    say("token table %s -> ds projection %s (shared by both routes)"
        % (tuple(E.shape), tuple(Ed.shape)))

    def key_code(i):
        v = torch.zeros(DS, device=dev)
        v[i % DS] = 1.0
        if i >= DS:
            v[(i // DS) % DS] += 0.5 / (1 + i // (DS * DS))
            v = v / v.norm()
        return v

    def value_vec(s):
        """3 digit tokens -> one ds vector by summing their projected directions."""
        ids = [enc.stoi[ch] for ch in s]
        return Ed[ids].sum(0) / len(ids)

    # ================= ROUTE B: two-track =================
    say("\n-- ROUTE B: OC store + token-side extract (zero training) --")
    clean()
    Kt = torch.stack([key_code(k) for k in keys])
    Vt = torch.stack([value_vec(s) for s in vals])
    M = Vt.T @ Kt
    G = Kt @ Kt.T + 1e-6 * torch.eye(K_STORE, device=dev)
    Vall = (M @ Kt.T) @ torch.linalg.inv(G)

    def b_answer(k):
        q = key_code(k)
        vhat = M @ q
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
        j = int(sims.argmax())
        tv = Vall[:, j]
        ts = torch.nn.functional.cosine_similarity(tv.unsqueeze(0), Ed, dim=1)
        # take the top 3 distinct digit tokens
        order = torch.argsort(ts, descending=True)
        out = []
        for tid in order.tolist():
            if tid in digit_ids and tid not in out:
                out.append(tid)
            if len(out) == 3:
                break
        return "".join(enc.tokens[t] for t in out), float(sims[j])

    b_ok = 0
    b_cos_written = []
    b_preds = []
    for i, k in enumerate(keys[:Q_QUERY]):
        pred, c = b_answer(k)
        b_preds.append(pred)
        b_cos_written.append(c)
        b_ok += (pred == vals[i])
    b_peak = peak()
    b_exact = b_ok / Q_QUERY
    say("   exact %.3f  peak %.1f MB  trained 0" % (b_exact, b_peak))
    say("   sample preds %s vs truth %s" % (b_preds[:4], vals[:4]))

    # refusal: calibrate threshold from the written keys' own cosines, then test unwritten
    thr = min(b_cos_written) - 0.05 if b_cos_written else 0.5
    unwritten = [k for k in range(1, 400) if k not in set(keys)][:32]
    refused = 0
    for k in unwritten:
        _, c = b_answer(k)
        refused += (c < thr)
    b_refuse = refused / len(unwritten)
    say("   refusal on unwritten keys: %.3f (threshold cos<%.3f, written min %.4f)"
        % (b_refuse, thr, min(b_cos_written) if b_cos_written else -1))

    # ================= ROUTE A: model generates =================
    say("\n-- ROUTE A: model generates from state (trained head) --")
    clean()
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

    def prompt_of(k):
        return enc.encode("值 %d ?" % k)

    def ans_of(s):
        return enc.encode(s) + [enc.stoi["</s>"]]

    def gen(pids, St, max_new=5):
        x = torch.tensor([pids], device=dev)
        st = St
        out = []
        with torch.no_grad():
            for s in range(0, x.shape[1], CHUNK):
                lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
                cur = lg[:, -1]
            for _ in range(max_new):
                nx = int(cur[0].argmax())
                if nx == enc.stoi["</s>"] and out:
                    break
                if nx in (0, 1):
                    break
                out.append(nx)
                lg2, _ = m(torch.tensor([[nx]], device=dev), None, state_in=st,
                           return_state=True)
                cur = lg2[:, -1]
        return "".join(enc.tokens[i] for i in out if 0 <= i < len(enc.tokens))

    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-4)
    ce = torch.nn.CrossEntropyLoss()
    STEPS = 1500
    say("   training %d steps, %d params (head only)" % (STEPS, ntr))
    for step in range(STEPS):
        i = step % K_STORE
        pids = prompt_of(keys[i])
        aid = ans_of(vals[i])
        st = mk(value_vec(vals[i]))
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
        if (step + 1) % 500 == 0:
            say("      step %4d loss %.4f" % (step + 1, float(loss.detach())))

    m.eval()
    a_ok = 0
    a_preds = []
    for i, k in enumerate(keys[:Q_QUERY]):
        p = gen(prompt_of(k), mk(value_vec(vals[i])))
        a_preds.append(p)
        a_ok += (p == vals[i])
    a_peak = peak()
    a_exact = a_ok / Q_QUERY
    say("   exact %.3f  peak %.1f MB  trained %d params x %d steps"
        % (a_exact, a_peak, ntr, STEPS))
    say("   sample preds %s vs truth %s" % (a_preds[:4], vals[:4]))

    out = {
        "stored": K_STORE, "queried": Q_QUERY,
        "route_B_two_track": {"exact": round(b_exact, 3), "peak_MB": round(b_peak, 1),
                              "trained_params": 0, "train_steps": 0,
                              "refuse_rate_unwritten": round(b_refuse, 3),
                              "refusal_threshold_cos": round(thr, 4)},
        "route_A_generate": {"exact": round(a_exact, 3), "peak_MB": round(a_peak, 1),
                             "trained_params": ntr, "train_steps": STEPS},
        "peak_ratio": round(a_peak / b_peak, 2) if b_peak else None,
    }
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== head to head ==")
    say("   %-18s %8s %10s %12s" % ("route", "exact", "peak_MB", "trained"))
    say("   %-18s %8.3f %10.1f %12s" % ("B two-track", b_exact, b_peak, "0"))
    say("   %-18s %8.3f %10.1f %12d" % ("A generate", a_exact, a_peak, ntr))
    say("   peak ratio A/B = %.2f" % (out["peak_ratio"] or -1))
    say("   B refusal on unwritten keys: %.3f" % b_refuse)

    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
