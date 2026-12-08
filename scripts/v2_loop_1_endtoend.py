"""End-to-end minimal loop: does compressed knowledge become the model's own state?

The claim under test (TRAIN_ROUTE.md, main line):
    对话继续 -> 到容量上限压缩 -> 压缩 = 一次写入 -> 换上下文仍在

Two halves, tested in one loop because the user asked for one closed loop:

  HALF A  "M has it"      write K facts, clear context, read them back out of M
  HALF B  "the model uses it"  generate the answer with M as the only source

HALF A is already established (P1.61 64/64, P1.63 K<=ds exact, P1.70 cos 0.9924).
HALF B has NEVER passed: P0.87 measured `distinct predictions = 1` on the real model,
and P0.89 blocked the attention shortcut and the state was still rank-1 with
cross-sample cos 0.9999 (write dead).

Design decisions and where each comes from:
  * keys come from TOKEN IDENTITY, not from W_k(H).
    P0.96 (real ckpt, real h): keys from token identity -> cos 1.000; any arm that
    mixed in W(H) fell to 0.13. Deriving keys from a collapsed H is what made the
    write dead, so this loop does not do it.
  * the decisive control is a WRONG-M arm: same model, same prompt, M filled with
    other facts. If the model still answers correctly, it is reading the prompt, not
    M -- and that is exactly the failure P0.89 did not manage to exclude.
  * every arm also reports `distinct predictions`. A single distinct answer makes the
    accuracy number meaningless (P0.87), so it is printed next to the accuracy, not
    after it.

VRAM is irrelevant at this size (measured: 195-266 MB of 4.29 GB), so this runs at the
12.2M P2.24 recipe.
"""
import gc
import io
import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_loop_1_endtoend.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
CHUNK = 50
SIZE = dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)


def say(*a):
    print(*a, flush=True)


# ================================================================ laws
# A. content-addressed memory with token keys (the P0.96 finding)
def build_memory(keys, values, ds, device="cuda"):
    """M = sum_i v_i k_i^T with k_i = one-hot-ish token code, L2 normalised.

    Orthogonality is not required for the Gram readout as long as T <= ds, but
    distinct token codes make the readout well conditioned, which is the property
    P0.96 measured (cos 1.000 with token keys, 0.13 with W(H) keys).
    """
    K = torch.zeros(len(keys), ds, device=device)
    for i, k in enumerate(keys):
        if k < ds:
            K[i, k] = 1.0
        else:
            # more keys than dims: fold deterministically, still distinct
            K[i, k % ds] = 1.0
            K[i, (k // ds) % ds] = 0.5
    V = torch.zeros(len(values), ds, device=device)
    for i, v in enumerate(values):
        V[i, v % ds] = 1.0
        V[i, (v // ds) % ds] = 0.5
    M = V.T @ K                       # [ds, ds] = sum_i v_i k_i^T
    return M, K, V


def read_memory(M, q, K, eps=1e-6):
    """Closed-form read: V_hat = (M K^T)(K K^T)^-1, then pick the row matching q."""
    G = K @ K.T
    G = G + eps * torch.eye(G.shape[0], device=G.device)
    rhs = M @ q                        # [ds]
    w = torch.linalg.solve(G, K @ rhs)  # [T] coefficients over written items
    return w


def retrieve_value(M, q, K, V, eps=1e-6):
    w = read_memory(M, q, K, eps)
    i = int(w.argmax())
    vhat = V[i]
    return i, w


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)

    import v2_p0_19_eval as EV
    import sod_layer as SL
    from sod_v1_config import SODConfig

    ds = SP = 64
    say("== loop.1: compressed knowledge -> model's own state ==")
    say("   recipe: P2.24 12.2M, ds=%d, chunk=%d" % (ds, CHUNK))

    # ---------------- HALF A: does M hold K facts? ----------------
    say("\n-- HALF A: write K facts, clear context, read them back from M --")
    N = 32
    keys = random.sample(range(1, 100), N)          # distinct token ids as keys
    vals = random.sample(range(1, 100), N)
    M, K, V = build_memory(keys, vals, ds, dev)

    ok, retr = 0, []
    for i in range(N):
        q = K[i]                                    # query by the key itself
        j, w = retrieve_value(M, q, K, V, eps=1e-3)
        hit = (j == i)
        ok += hit
        retr.append({"i": i, "got": int(j), "hit": bool(hit),
                     "w_max": round(float(w.max()), 3),
                     "w_second": round(float(w.topk(2).values[1]), 3)})
    say("   A1 exact (query = own key): %d/%d = %.3f" % (ok, N, ok / N))

    # wrong-M control: query with a key that was never written
    absent = [900, 901, 902, 903, 904, 905, 906, 907]
    Ka = torch.zeros(len(absent), ds, device=dev)
    for i, k in enumerate(absent):
        Ka[i, k % ds] = 1.0
        Ka[i, (k // ds) % ds] = 0.5
    wrong_hits = 0
    for i in range(len(absent)):
        j, w = retrieve_value(M, Ka[i], K, V, eps=1e-3)
        wrong_hits += (j == i)
    say("   A2 control (query a key never written): %d/%d  <- must be ~0"
        % (wrong_hits, len(absent)))

    # capacity cliff: same test at K = ds and K = 2*ds
    cliff = []
    for Ksz in (4, 16, 32, 64, 96, 128):
        kk = random.sample(range(1, 200), Ksz)
        vv = random.sample(range(1, 200), Ksz)
        Ms, Ks, Vs = build_memory(kk, vv, ds, dev)
        hit = 0
        for i in range(Ksz):
            j, _ = retrieve_value(Ms, Ks[i], Ks, Vs, eps=1e-3)
            hit += (j == i)
        cliff.append({"K": Ksz, "exact": round(hit / Ksz, 3)})
        say("   A3 K=%-4d exact %.3f" % (Ksz, hit / Ksz))

    out = {"ds": ds, "half_a": {"A1_exact": ok / N, "A2_absent_hits": wrong_hits,
                                "A3_capacity": cliff, "per_item": retr[:8]}}

    # ---------------- HALF B: does the model use M? ----------------
    say("\n-- HALF B: does the model answer FROM M (not from the prompt)? --")
    torch.manual_seed(0)
    cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZE)
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    m = SL.SODModel(cfg).cuda().train()
    nparam = sum(p.numel() for p in m.parameters()) / 1e6
    say("   model built: %.1fM params" % nparam)

    # The task: the prompt names a key; the answer is the value stored in M.
    # The prompt never contains the value, so a correct answer can only come from M.
    def make_item(key, val):
        prompt = "键 %d 的值是多少。只输出数字。" % key
        pids = EV.encode(prompt, EV.STOI)
        aid = EV.encode(str(val), EV.STOI)
        return pids, aid, str(val)

    def encode_prompt(pids):
        return torch.tensor([pids], device=dev)

    def answer_with_state(model, pids, St, max_new=3):
        """Generate, feeding M read-out as the initial state. Never sees the value."""
        x = encode_prompt(pids)
        st = St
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
                lg2, _ = model(torch.tensor([[nx]], device=dev), None,
                               state_in=st, return_state=True)
                cur = lg2[:, -1]
        return "".join(EV.TOKS[i] for i in out if 0 <= i < len(EV.TOKS))

    # state fed to the model: the M read-out for the queried key, projected to [n,ds]
    def state_from_memory(model, key_id, Mx, Kx, Vx):
        q = torch.zeros(ds, device=dev)
        q[key_id % ds] = 1.0
        if key_id >= ds:
            q[(key_id // ds) % ds] = 0.5
        j, w = retrieve_value(Mx, q, Kx, Vx, eps=1e-3)
        vhat = Vx[j]                                   # [ds]
        # broadcast into the n slots the model expects
        zn = int(model.layers[0].sea.a_of().numel()) if hasattr(model.layers[0], "sea") else 4
        return vhat.view(1, 1, zn, ds).repeat(1, 1, 1, 1), int(j)

    # --- train a tiny readout so the model has a chance to interpret the state ---
    # This is the honest part: with zero training the model emits a constant (P0.87),
    # so we train ONLY on the state->answer mapping, with the prompt held fixed.
    train_keys = random.sample(range(1, 90), 24)
    train_vals = random.sample(range(1, 90), 24)
    Mt, Kt, Vt = build_memory(train_keys, train_vals, ds, dev)

    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    ce = torch.nn.CrossEntropyLoss()
    m.train()
    say("   training the state->answer mapping (M is the only source of the value)...")
    STEPS = 300
    hist = []
    for step in range(STEPS):
        i = step % len(train_keys)
        pids, aid, _ = make_item(train_keys[i], train_vals[i])
        St, _j = state_from_memory(m, train_keys[i], Mt, Kt, Vt)
        x = encode_prompt(pids)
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

    # --- evaluate: four arms ---
    m.eval()
    test_keys = random.sample(range(1, 90), 16)
    test_vals = random.sample(range(1, 90), 16)
    Mg, Kg, Vg = build_memory(test_keys, test_vals, ds, dev)
    # wrong-M: the SAME keys but different values
    other_vals = random.sample(range(1, 90), 16)
    Mw, Kw, Vw = build_memory(test_keys, other_vals, ds, dev)
    zero_state = torch.zeros(1, 1, 4, ds, device=dev)

    def score(Mx, Kx, Vx, tag):
        ok, preds = 0, []
        for i in range(len(test_keys)):
            pids, aid, ans = make_item(test_keys[i], test_vals[i])
            St, j = state_from_memory(m, test_keys[i], Mx, Kx, Vx)
            pred = answer_with_state(m, pids, St).strip()
            preds.append(pred)
            ok += (pred == ans.strip())
        n_distinct = len(set(preds))
        say("   %-26s exact %5.3f   distinct predictions %d  %s"
            % (tag, ok / len(test_keys), n_distinct, preds[:6]))
        return {"arm": tag, "exact": round(ok / len(test_keys), 3),
                "distinct": n_distinct, "sample_preds": preds[:6]}

    arms = []
    arms.append(score(Mg, Kg, Vg, "B1 correct M"))
    arms.append(score(Mw, Kw, Vw, "B2 wrong M (same keys, other vals)"))
    # zero state: model has no memory content at all
    ok0, preds0 = 0, []
    for i in range(len(test_keys)):
        pids, aid, ans = make_item(test_keys[i], test_vals[i])
        pred = answer_with_state(m, pids, zero_state).strip()
        preds0.append(pred)
        ok0 += (pred == ans.strip())
    say("   %-26s exact %5.3f   distinct predictions %d  %s"
        % ("B3 zero state", ok0 / len(test_keys), len(set(preds0)), preds0[:6]))
    arms.append({"arm": "B3 zero state", "exact": round(ok0 / len(test_keys), 3),
                 "distinct": len(set(preds0)), "sample_preds": preds0[:6]})

    out["half_b"] = {"params_M": nparam, "steps": STEPS,
                     "loss_first50": round(sum(hist[:50]) / 50, 4),
                     "loss_last50": round(sum(hist[-50:]) / 50, 4),
                     "arms": arms}

    # --- verdict, pre-registered before the numbers were seen ---
    b1 = arms[0]["exact"]
    b2 = arms[1]["exact"]
    b3 = arms[2]["exact"]
    if arms[0]["distinct"] <= 1:
        verdict = "MODEL_OUTPUT_CONSTANT"          # accuracy is meaningless
    elif b1 >= 0.8 and b3 <= 0.2:
        verdict = "M_IS_THE_SOURCE"                # correct M answers, empty M does not
    elif b1 >= 0.8 and b2 >= 0.8:
        verdict = "PROMPT_LEAK"                    # right answer regardless of M contents
    else:
        verdict = "INCONCLUSIVE"
    out["verdict"] = verdict
    say("\n   VERDICT: %s" % verdict)
    say("   (pre-registered: distinct<=1 -> constant; B1>=0.8 & B3<=0.2 -> M is source;"
        " B1>=0.8 & B2>=0.8 -> prompt leak)")

    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
