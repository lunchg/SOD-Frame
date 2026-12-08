"""n12: fix the two known defects from n11 and re-run the head-to-head.

n11 measured:
    B two-track  exact 0.000  peak 102.8 MB  trained 0
    A generate   exact 0.562  peak 226.5 MB  trained 3.4M x 1500
    peak ratio 2.20

Two defects were visible in those numbers and both are fixed here:

DEFECT B -- multi-token values were collapsed before extraction
    b_answer built tv = mean of the 3 digit tokens' directions, then took the top-3
    digit tokens of cos(tv, Ed). A mean of three directions is not close to any one of
    them, so the top-3 came out unrelated (preds 965/195/785 vs truth 156/593/877).
    Fix: do not average. Store each POSITION separately:
        M = sum_{pos,item} v_{item,pos} ⊗ (key_item ⊗ slot_pos)
    and decode position by position. Concretely: keep three matrices M0, M1, M2, one
    per digit position, and query all three with the same key. Capacity per matrix is
    still ds, so K stored values cost 3 states rather than 1 -- that is a real cost and
    is reported.

DEFECT A -- generated values were truncated
    n11 preds were '156','53','87','840' vs '156','593','877','840': the FIRST digit is
    right and later digits are missing. That is the EOS firing early -- the decoder stops
    after the first digit on some items. Fix: keep EOS out of the answer prefix when
    decoding (never treat EOS as a stoppable token before the value is complete), and
    raise max_new so a longer value cannot be cut off by the budget.

Both routes keep the same questions and the same criterion (exact string match) so the
numbers remain comparable with n11.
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
OUT = os.path.join(RUNS, "v2_n12_fixed_head_to_head.json")

DS = 64
CHUNK = 50
K_STORE = 32
Q_QUERY = 32
NDIG = 3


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

    keys = random.sample(range(1, 400), K_STORE)
    vals = ["".join(random.choice("0123456789") for _ in range(NDIG)) for _ in range(K_STORE)]

    say("== n12: fixed head-to-head ==")
    say("stored %d pairs of %d-digit values, queried %d" % (K_STORE, NDIG, Q_QUERY))

    cfg = SODConfig(vocab_size=len(enc), d_model=384, n_layers=6, n_heads=6,
                    d_state=DS, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True),
                 ("no_sea", False), ("no_ffn", False), ("state_direct", False),
                 ("grad_checkpoint", False)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False

    torch.manual_seed(0)
    m = SL.SODModel(cfg).cuda()
    E = m.emb.weight.detach().clone()
    torch.manual_seed(1)
    P = torch.randn(384, DS, device=dev) / (384 ** 0.5)
    Ed = E @ P
    Ed = Ed / Ed.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    def key_code(i):
        v = torch.zeros(DS, device=dev)
        v[i % DS] = 1.0
        if i >= DS:
            v[(i // DS) % DS] += 0.5 / (1 + i // (DS * DS))
            v = v / v.norm()
        return v

    # ================= ROUTE B (fixed): one matrix PER DIGIT POSITION =================
    say("\n-- ROUTE B (fixed): per-position matrices, decode position by position --")
    clean()
    Kt = torch.stack([key_code(k) for k in keys])
    Ms, Gs, Valls = [], [], []
    for pos in range(NDIG):
        Vpos = torch.stack([Ed[enc.stoi[s[pos]]] for s in vals])   # [K, ds]
        Mp = Vpos.T @ Kt
        Gp = Kt @ Kt.T + 1e-6 * torch.eye(K_STORE, device=dev)
        Vp = (Mp @ Kt.T) @ torch.linalg.inv(Gp)
        Ms.append(Mp); Gs.append(Gp); Valls.append(Vp)

    def b_answer(k):
        q = key_code(k)
        out = []
        best_cos = 1.0
        for pos in range(NDIG):
            vhat = Ms[pos] @ q
            sims = torch.nn.functional.cosine_similarity(
                vhat.unsqueeze(0), Valls[pos].T, dim=1)
            j = int(sims.argmax())
            best_cos = min(best_cos, float(sims[j]))
            tv = Valls[pos][:, j]
            ts = torch.nn.functional.cosine_similarity(tv.unsqueeze(0), Ed, dim=1)
            # restrict to digit tokens: the vocabulary's own 10 digits
            dsims = ts[digit_ids]
            out.append(enc.tokens[digit_ids[int(dsims.argmax())]])
        return "".join(out), best_cos

    b_ok, b_preds, b_cos = 0, [], []
    for i, k in enumerate(keys[:Q_QUERY]):
        p, c = b_answer(k)
        b_preds.append(p); b_cos.append(c)
        b_ok += (p == vals[i])
    b_peak = peak()
    b_exact = b_ok / Q_QUERY
    say("   exact %.3f  peak %.1f MB  trained 0  states=%d"
        % (b_exact, b_peak, NDIG))
    say("   preds %s" % b_preds[:5])
    say("   truth %s" % vals[:5])

    thr = min(b_cos) - 0.05 if b_cos else 0.5
    unwritten = [k for k in range(1, 400) if k not in set(keys)][:32]
    refused = sum(1 for k in unwritten if b_answer(k)[1] < thr)
    b_refuse = refused / len(unwritten)
    say("   refusal %.3f (thr cos<%.3f)" % (b_refuse, thr))

    # ================= ROUTE A (fixed): no early EOS, longer budget =================
    say("\n-- ROUTE A (fixed): no early stop, max_new covers the value --")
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

    def value_vec(s):
        ids = [enc.stoi[ch] for ch in s]
        return Ed[ids].sum(0) / len(ids)

    def mk(vhat):
        S = torch.zeros(st_shape, device=dev)
        for s in range(st_shape[1]):
            S[0, s] = vhat.unsqueeze(0).expand(st_shape[2], -1)
        return [S.clone() for _ in range(n_st)]

    def prompt_of(k):
        return enc.encode("值 %d ?" % k)

    def ans_of(s):
        return enc.encode(s) + [enc.stoi["</s>"]]

    def gen(pids, St, max_new=NDIG + 2):
        """Decode exactly the value, stopping only after the digits are complete.

        The n11 bug: EOS was allowed to end the sequence at any length, and the model
        emits EOS early, so '593' became '53'. Here we require NDIG digits before we
        accept an EOS, which is safe because every value in this task is exactly NDIG
        long. Within that budget EOS is treated as a stop only when enough digits exist.
        """
        x = torch.tensor([pids], device=dev)
        st = St
        out = []
        with torch.no_grad():
            for s in range(0, x.shape[1], CHUNK):
                lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
                cur = lg[:, -1]
            for step in range(max_new):
                nx = int(cur[0].argmax())
                is_eos = (nx == enc.stoi["</s>"])
                if is_eos:
                    if len(out) >= NDIG:
                        break
                    # EOS too early: pick the best DIGIT instead of stopping
                    logits = cur[0]
                    nx = digit_ids[int(logits[digit_ids].argmax())]
                if nx in (0, 1) and len(out) >= NDIG:
                    break
                out.append(nx)
                lg2, _ = m(torch.tensor([[nx]], device=dev), None, state_in=st,
                           return_state=True)
                cur = lg2[:, -1]
        return "".join(enc.tokens[i] for i in out if 0 <= i < len(enc.tokens))

    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-4)
    ce = torch.nn.CrossEntropyLoss()
    STEPS = 1500
    say("   training %d steps, %d params" % (STEPS, ntr))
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
    a_ok, a_preds = 0, []
    for i, k in enumerate(keys[:Q_QUERY]):
        p = gen(prompt_of(k), mk(value_vec(vals[i])))
        a_preds.append(p)
        a_ok += (p == vals[i])
    a_peak = peak()
    a_exact = a_ok / Q_QUERY
    say("   exact %.3f  peak %.1f MB" % (a_exact, a_peak))
    say("   preds %s" % a_preds[:5])
    say("   truth %s" % vals[:5])

    out = {
        "stored": K_STORE, "queried": Q_QUERY, "ndigits": NDIG,
        "route_B_per_position": {"exact": round(b_exact, 3), "peak_MB": round(b_peak, 1),
                                 "trained_params": 0, "states": NDIG,
                                 "refuse_rate": round(b_refuse, 3)},
        "route_A_fixed_decode": {"exact": round(a_exact, 3), "peak_MB": round(a_peak, 1),
                                 "trained_params": ntr, "train_steps": STEPS},
        "peak_ratio_A_over_B": round(a_peak / b_peak, 2) if b_peak else None,
        "n11_comparison": {"B_exact": 0.000, "A_exact": 0.562, "peak_ratio": 2.20},
    }
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== head to head (fixed) ==")
    say("   %-22s %8s %10s %14s" % ("route", "exact", "peak_MB", "trained"))
    say("   %-22s %8.3f %10.1f %14s" % ("B per-position", b_exact, b_peak, "0"))
    say("   %-22s %8.3f %10.1f %14d" % ("A fixed decode", a_exact, a_peak, ntr))
    say("   peak ratio A/B = %.2f" % (out["peak_ratio_A_over_B"] or -1))
    say("   n11 was: B 0.000 / A 0.562 / ratio 2.20")

    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
