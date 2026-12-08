"""loop.11: where does the state's CONTENT signal get attenuated to 6.8%?

Measured (loop.10, single query, P1 write pattern, gate 0.5):
    |correct - wrong| = 0.093     <- different CONTENT in the state
    |correct - zero|  = 1.365     <- state present vs absent
So the model reacts to "there is something" 15x more than to "what it is".

This traces the signal stage by stage through readout(), which is the only place the
state is consumed:

    S                         the matrix state (here [1,slots,ds,ds])
    ret = einsum("btnsu,btu->btns", S, Qr)      M applied to the query
    logits_r = (ret * Qr).sum(-1) * scale       per-slot score
    A_r = softmax(logits_r, -1)                 slot weights
    Rm = einsum("btn,btns->bts", A_r, wv_r(ret))  weighted read
    R  = rmsnorm(wo_r(Rm)) * s_R                final sea output
    out = H + gate * R

At each stage we measure the CONTENT contrast (A vs B) against the ABSENCE contrast
(A vs zero), so the ratio at each stage says where the content was lost. The ratio is
computed in the same units at every stage, so it is comparable.

No training, one prompt, two states that differ only in content.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_loop_11_content_signal.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
SIZE = dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
DS = 64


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
    import v2_p0_19_eval as EV
    import sod_layer as SL
    from sod_v1_config import SODConfig

    cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZE)
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda()
    m.eval()
    say("== loop.11: trace the content signal through readout() ==")

    # ---- two states differing only in content, plus zero ----
    keys = [11, 12, 13, 14]
    M_a, K, V_a = build_memory(keys, [211, 212, 213, 214])
    M_b, _, V_b = build_memory(keys, [311, 312, 313, 314])
    _, _, vhat_a = read(M_a, code(13), V_a)
    _, _, vhat_b = read(M_b, code(13), V_b)
    say("content vectors: vhat_a[argmax]=%d  vhat_b[argmax]=%d  cos(a,b)=%.4f"
        % (int(vhat_a.argmax()), int(vhat_b.argmax()),
           float(torch.nn.functional.cosine_similarity(
               vhat_a.unsqueeze(0), vhat_b.unsqueeze(0)))))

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

    st_a, st_b, st_z = mk(vhat_a), mk(vhat_b), [torch.zeros(st_shape, device=dev)
                                                for _ in range(n_st)]

    # ---- capture every intermediate of layer-0 readout ----
    sea = m.sea_cells[0]
    cap = {}

    orig = type(sea).readout
    def ro(self, H, S):
        out = orig(self, H, S)
        with torch.no_grad():
            cap["S"] = S.detach().clone()
            cap["ret"] = self._saved.get("A_r_logits")     # per-slot scores
            cap["A_r"] = self._saved.get("A_r")
            cap["Rm"] = self._saved.get("R_mid")
            cap["R"] = self._saved.get("R")
            cap["Qr"] = self.wq_r(H).detach()
        return out
    type(sea).readout = ro

    prompt = EV.encode("键 13 的值。只输出数字。", EV.STOI)
    x = torch.tensor([prompt], device=dev)
    stages = {}
    try:
        for name, st in (("A", st_a), ("B", st_b), ("Z", st_z)):
            cap.clear()
            with torch.no_grad():
                lg = m(x, None, state_in=st)[:, -1]
            stages[name] = {k: (v.clone() if torch.is_tensor(v) else v)
                            for k, v in cap.items() if torch.is_tensor(v)}
            stages[name]["logits"] = lg.detach().clone()
    finally:
        type(sea).readout = orig

    def contrast(name):
        """content contrast (A vs B) and absence contrast (A vs Z) at a stage."""
        a, b, z = stages["A"][name], stages["B"][name], stages["Z"][name]
        if not (torch.is_tensor(a) and torch.is_tensor(b) and torch.is_tensor(z)):
            return None
        if a.shape != b.shape or a.shape != z.shape:
            return None
        c_ab = float((a - b).abs().max())
        c_az = float((a - z).abs().max())
        ratio = c_ab / c_az if c_az > 1e-12 else float("nan")
        return {"content_AB": round(c_ab, 6), "absence_AZ": round(c_az, 6),
                "ratio": round(ratio, 4)}

    say("\n%-10s %14s %14s %10s" % ("stage", "content(A-B)", "absence(A-Z)", "ratio"))
    rows = {}
    for name in ("S", "ret", "A_r", "Rm", "R", "logits"):
        c = contrast(name)
        if c is None:
            say("%-10s  (shape mismatch, skipped)" % name)
            continue
        rows[name] = c
        say("%-10s %14.6f %14.6f %10.4f"
            % (name, c["content_AB"], c["absence_AZ"], c["ratio"]))

    # ---- also: is the content difference preserved in the state itself? ----
    say("\n-- state-level check --")
    dS = float((stages["A"]["S"] - stages["B"]["S"]).abs().max())
    dSZ = float((stages["A"]["S"] - stages["Z"]["S"]).abs().max())
    say("   |S_A - S_B| max %.6f   |S_A - S_Z| max %.6f   ratio %.4f"
        % (dS, dSZ, dS / dSZ if dSZ else float("nan")))

    json.dump({"stages": rows,
               "state_ratio": round(dS / dSZ if dSZ else 0, 4),
               "cos_vhat": round(float(torch.nn.functional.cosine_similarity(
                   vhat_a.unsqueeze(0), vhat_b.unsqueeze(0))), 4)},
              io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    if "R" in rows:
        say("   content/absence at the sea output R : %.4f" % rows["R"]["ratio"])
    if "logits" in rows:
        say("   content/absence at the LM logits   : %.4f" % rows["logits"]["ratio"])
    say("   (compare with the state itself: %.4f)" % (dS / dSZ if dSZ else 0))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
