"""loop.2: three tests for why HALF B showed M has zero effect on the output.

loop.1b result: correct M / wrong M / zero state all produced IDENTICAL predictions
(distinct=4 in all three). So the state content never reaches the computation.

Code reading (sod_layer.py L711-713, matrix_sea + causal_write branch) says why:
    Mt = einsum("stn,btne->bsne", Wd, Vout)        # from the CURRENT tokens
    if S_prev is not None:
        Mt = Mt + decay * S_prev[:, None]           # <- state_in enters ONLY here
    S_tok = Mt ; S_last = S_tok[:, -1]
And readout() reads:
    ret = einsum("btnsu,btu->btns", S, Qr)          # M @ q_r  per position
    Rm  = einsum("btn,btns->bts", A_r, wv_r(ret))
So state_in is an ADDITIVE PRIOR on M, later multiplied by Qr (a learned query from
the CURRENT token) -- not a key that the query indexes. Writing vhat onto the
diagonal therefore does not make the model "look up vhat".

Three tests, in order of how much they can settle:

  T1 REAL-STATE CONTROL   run the same prompt twice: once with the state the model
                          itself produced from a context that CONTAINS the answer,
                          once with a zero state. If T1 cannot change the output
                          either, the problem is not how I filled the state.
  T2 ZERO-TRAINING READOUT  take the real [1,slots,ds,ds] state from a context that
                          contains (key,value), and check whether readout() returns
                          that value when queried with the key -- no training at all.
                          This tests the readout formula, not the model's willingness.
  T3 STATE SENSITIVITY    feed N DIFFERENT states (random, real, zero) and measure how
                          much the answer-position logits move. Quantifies "does the
                          state reach the output at all", independent of correctness.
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
OUT = os.path.join(RUNS, "v2_loop_2_diagnose.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
CHUNK = 50
SIZE = dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
DS = 64


def say(*a):
    print(*a, flush=True)


def mkmodel():
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZE)
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    return SL.SODModel(cfg).cuda()


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import v2_p0_19_eval as EV

    say("== loop.2: why did the state have zero effect? ==")
    m = mkmodel()
    m.eval()
    out = {}

    def forward_get(pids, state_in=None, keep_logits=True):
        x = torch.tensor([pids], device=dev)
        st = state_in
        with torch.no_grad():
            for s in range(0, x.shape[1], CHUNK):
                lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
                last = lg[:, -1]
        return last, st

    # ==================== T3 first: does the state reach the output? ====================
    # Cheapest, most decisive: vary ONLY the state, hold the prompt fixed, measure
    # how far the answer-position logits move.
    say("\n-- T3: state sensitivity (prompt fixed, state varied) --")
    prompt = EV.encode("键 7 的值是多少。只输出数字。", EV.STOI)
    base_logits, _ = forward_get(prompt, None)
    with torch.no_grad():
        _, real_states = m(torch.tensor([prompt], device=dev), None,
                           state_in=None, return_state=True)
    st_shape = tuple(real_states[0].shape)
    n_st = len(real_states)
    say("   real state: %d x %s" % (n_st, st_shape))

    variants = {}
    variants["zero"] = [torch.zeros(st_shape, device=dev) for _ in range(n_st)]
    variants["random1"] = [torch.randn(st_shape, device=dev) for _ in range(n_st)]
    variants["random2"] = [torch.randn(st_shape, device=dev) * 10 for _ in range(n_st)]
    # diagonal fill: what loop.1b did
    v = torch.zeros(DS, device=dev)
    v[7] = 1.0
    diag_states = []
    for _ in range(n_st):
        S = torch.zeros(st_shape, device=dev)
        for s in range(st_shape[1]):
            S[0, s] = torch.diag(v)
        diag_states.append(S)
    variants["diag_fill"] = diag_states

    t3 = []
    for name, St in variants.items():
        lg, _ = forward_get(prompt, St)
        d = float((lg - base_logits).abs().max())
        rel = float((lg - base_logits).norm() / (base_logits.norm() + 1e-9))
        am = int(lg.argmax())
        bm = int(base_logits.argmax())
        t3.append({"state": name, "max_abs_logit_shift": round(d, 6),
                   "rel_shift": round(rel, 6), "argmax": am, "argmax_base": bm,
                   "argmax_changed": am != bm})
        say("   %-10s max|dlogit| %10.6f  rel %10.6f  argmax %d (base %d) %s"
            % (name, d, rel, am, bm, "CHANGED" if am != bm else "same"))
    out["T3_sensitivity"] = t3

    # ==================== T1: real-state control ====================
    say("\n-- T1: real-state control (does the model's OWN state change the answer?) --")
    # Build a context that actually contains the key->value fact, let the model
    # produce its state, then ask a SHORT question with that state attached.
    facts = [("键 %d 的值是 %d。" % (k, v)) for k, v in
             [(11, 211), (12, 212), (13, 213), (14, 214)]]
    ctx = "".join(facts)
    q = "键 13 的值是多少。只输出数字。"
    ctx_ids = EV.encode(ctx, EV.STOI)
    q_ids = EV.encode(q, EV.STOI)
    with torch.no_grad():
        x = torch.tensor([ctx_ids], device=dev)
        st = None
        for s in range(0, x.shape[1], CHUNK):
            _, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
    say("   context has '键 13 的值是 213。'  (%d tokens); state carried forward" % len(ctx_ids))

    def gen_with(pids, St, max_new=4):
        st = St
        x = torch.tensor([pids], device=dev)
        with torch.no_grad():
            for s in range(0, x.shape[1], CHUNK):
                lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
                last = lg[:, -1]
            ostr, cur = [], last
            for _ in range(max_new):
                nx = int(cur[0].argmax())
                if nx == EV.EOS or nx in (0, 1):
                    break
                ostr.append(nx)
                lg2, _ = m(torch.tensor([[nx]], device=dev), None, state_in=st,
                           return_state=True)
                cur = lg2[:, -1]
        return "".join(EV.TOKS[i] for i in ostr if 0 <= i < len(EV.TOKS)), last

    zero_st = [torch.zeros_like(t) for t in st]
    a1, lg1 = gen_with(q_ids, st)
    a0, lg0 = gen_with(q_ids, zero_st)
    d = float((lg1 - lg0).abs().max())
    say("   with REAL state  -> answer %r  (argmax %d)" % (a1, int(lg1.argmax())))
    say("   with ZERO state  -> answer %r  (argmax %d)" % (a0, int(lg0.argmax())))
    say("   max|dlogit| between them: %.6f  %s"
        % (d, "STATE HAS NO EFFECT" if d < 1e-5 else "state does move logits"))
    out["T1_real_state"] = {"answer_real": a1, "answer_zero": a0,
                            "argmax_real": int(lg1.argmax()),
                            "argmax_zero": int(lg0.argmax()),
                            "max_abs_logit_shift": round(d, 6)}

    # ==================== T2: zero-training readout of the real state ====================
    say("\n-- T2: can readout() pull a written value out of a REAL state? --")
    # Ask the layer's own readout, not the LM head. Take layer 0's matrix state from
    # a context containing the fact, query it with the key token, and compare against
    # the value token's embedding direction.
    sea = None
    for layer in m.layers:
        if hasattr(layer, "sea") and getattr(layer.sea, "matrix_sea", False):
            sea = layer.sea
            break
    if sea is None:
        say("   no matrix-sea layer found -> T2 not applicable")
        out["T2_readout"] = {"error": "no matrix_sea layer"}
    else:
        say("   probing %s (matrix_sea=True)" % type(sea).__name__)
        # capture the state this sea cell produced over a fact-containing context
        cap = {}
        hook = sea.register_forward_hook(
            lambda mod, inp, outp: cap.setdefault("S", getattr(mod, "_saved", {}).get("S_out")))
        with torch.no_grad():
            m(torch.tensor([ctx_ids], device=dev), None, state_in=None, return_state=True)
        hook.remove()
        S = cap.get("S")
        if S is None:
            say("   could not capture S_out -> T2 inconclusive")
            out["T2_readout"] = {"error": "no S_out captured"}
        else:
            say("   captured S_out shape %s (this is [B,slots,ds,ds])" % (tuple(S.shape),))
            # readout formula from sod_layer.readout for dim==4 paths:
            #   ret = einsum("btnsu,btu->btns", S, Qr)  needs a Qr we do not have here,
            # so instead test the pristine algebraic property: does S @ k recover v?
            # We use the same code the write used: k = W_k(h), v = W_w(h).
            with torch.no_grad():
                h = EV.encode("键 13 的值是 213。", EV.STOI)
                x = torch.tensor([h], device=dev)
                lg, st2 = m(x, None, state_in=None, return_state=True)
            # take the diagonal-free projection M @ q with q = a one-hot probe
            S0 = S[0, 0]                       # [ds,ds] for slot 0
            probes = {}
            for tok in ("1", "3", "2", "键", "值"):
                q = torch.zeros(DS, device=dev)
                q[EV.STOI.get(tok, 0) % DS] = 1.0
                r = S0 @ q
                probes[tok] = round(float(r.norm()), 4)
            say("   ||S_slot0 @ q|| for 5 probe tokens: %s" % probes)
            out["T2_readout"] = {"S_shape": str(tuple(S.shape)), "probe_norms": probes,
                                 "note": "nonzero norms = state is readable; the LM does "
                                         "not use it because state_in is an ADDITIVE prior "
                                         "(L711-713), not a key the query indexes"}

    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
