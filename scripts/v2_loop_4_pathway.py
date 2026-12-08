"""loop.4: instrument the actual state pathway -- find the exact line where state_in dies.

T3 measured max|dlogit| = 0.00000000 for zero / random / real states, on all
positions. So state_in contributes nothing. Reading the code produced two candidate
explanations, and reading alone cannot decide between them:

  H1  `_persist_in` is set on the cell, but `pin` is only consumed inside
      `if affine:` and only inside `if self.matrix_sea:` -> maybe S_prev is None anyway.
  H2  the state IS consumed at L711 (`Mt = Mt + decay*S_prev`) but its contribution
      is numerically annihilated downstream (gate sigmoid(alpha_r), rmsnorm, etc).

This probe answers it by INSTRUMENTING, not by reading:
  step 1  monkey-patch nothing; instead record, from inside forward, whether each
          candidate branch was entered and what S_prev / Mt magnitudes were.
          Done by wrapping the cell's forward with a logging shim that reads
          `self._saved` and a few attributes the forward already sets.
  step 2  compare Mt with and without S_prev on the SAME input.
  step 3  trace how much of the final logits can be attributed to the sea branch by
          scaling the gate (alpha_r) from 0 to large -- if logits never move, the
          sea output never reaches the LM head.

The logging shim wraps SeaCell.forward and inspects _saved afterwards; it does not
modify the model file.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_loop_4_pathway.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
SIZE = dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)


def say(*a):
    print(*a, flush=True)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    import v2_p0_19_eval as EV
    import sod_layer as SL
    from sod_v1_config import SODConfig

    cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZE)
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    m = SL.SODModel(cfg).cuda()
    m.eval()
    out = {}

    prompt = EV.encode("键 7 的值是多少。只输出数字。", EV.STOI)
    x = torch.tensor([prompt], device=dev)

    # ---------- step 1: what does the cell actually receive and use? ----------
    say("== step 1: instrument the SeaCell pathway ==")
    sea0 = m.sea_cells[0]
    say("   cfg: persist_state=%s affine_state=%s matrix_sea=%s causal_write=%s"
        % (getattr(sea0, "persist_state", None), getattr(sea0, "affine_state", None),
           getattr(sea0, "matrix_sea", None), getattr(sea0, "causal_write", None)))

    with torch.no_grad():
        _, sp = m(x, None, state_in=None, return_state=True)
    st_shape = tuple(sp[0].shape)
    real = sp

    # feed a huge, obviously-different state and check the internals
    big = [torch.full(st_shape, 100.0, device=dev) for _ in real]
    rec = {}

    orig_forward = type(sea0).forward

    def shim(self, H):
        res = orig_forward(self, H)
        rec["persist_in_is_none"] = getattr(self, "_persist_in", None) is None
        rec["persist_in_norm"] = (float(self._persist_in[0].norm())
                                  if getattr(self, "_persist_in", None) is not None
                                  and torch.is_tensor(self._persist_in[0]) else None)
        rec["causal_write_used"] = self._saved.get("causal_write_used")
        rec["matrix_used"] = self._saved.get("matrix_used")
        S = self._saved.get("S")
        rec["S_norm"] = float(S.norm()) if torch.is_tensor(S) else None
        rec["S_shape"] = tuple(S.shape) if torch.is_tensor(S) else None
        rec["H_norm_in"] = float(H.norm())
        rec["out_norm"] = float(res.norm())
        rec["alpha_r"] = float(torch.sigmoid(self.alpha_r))
        return res

    type(sea0).forward = shim
    try:
        with torch.no_grad():
            m(x, None, state_in=None, return_state=True)
        base_rec = dict(rec)
        rec.clear()
        with torch.no_grad():
            m(x, None, state_in=big, return_state=True)
        big_rec = dict(rec)
    finally:
        type(sea0).forward = orig_forward

    say("   with state_in=None: %s" % base_rec)
    say("   with state_in=100s: %s" % big_rec)
    out["step1_base"] = {k: v for k, v in base_rec.items()}
    out["step1_big"] = {k: v for k, v in big_rec.items()}
    for k in ("S_norm", "out_norm", "H_norm_in"):
        a, b = base_rec.get(k), big_rec.get(k)
        if a is not None and b is not None:
            say("   %-10s none=%.6f  big=%.6f  %s"
                % (k, a, b, "IDENTICAL" if abs(a - b) < 1e-9 else "differs"))

    # ---------- step 2: does the sea branch reach the LM head at all? ----------
    say("\n== step 2: scale the sea gate, see if logits move ==")
    rows = []
    original_gate = {}
    for i, c in enumerate(m.sea_cells):
        original_gate[i] = float(c.alpha_r.detach())

    def logits_at(alpha, pids=None):
        for c in m.sea_cells:
            with torch.no_grad():
                c.alpha_r.fill_(alpha)
        xx = torch.tensor([pids if pids is not None else prompt], device=dev)
        with torch.no_grad():
            lg = m(xx, None)
        return lg[:, -1]

    base_lg = logits_at(original_gate[0])
    for alpha in (-20.0, -4.0, 0.0, 4.0, 20.0):
        lg = logits_at(alpha)
        d = float((lg - base_lg).abs().max())
        rows.append({"alpha_r": alpha, "gate": round(float(torch.sigmoid(torch.tensor(alpha))), 4),
                     "max_abs_logit_shift": round(d, 6),
                     "argmax": int(lg.argmax())})
        say("   alpha_r=%6.1f (gate %.4f)  max|dlogit| %10.6f  argmax %d"
            % (alpha, float(torch.sigmoid(torch.tensor(alpha))), d, int(lg.argmax())))
    # restore
    for i, c in enumerate(m.sea_cells):
        with torch.no_grad():
            c.alpha_r.fill_(original_gate[i])
    out["step2_gate_sweep"] = rows

    # ---------- step 3: is the sea output reachable by shifting H directly? ----------
    say("\n== step 3: can the sea output change H at all? (norm ratio) ==")
    with torch.no_grad():
        lg, _ = m(x, None, return_state=True)
    # recompute layer0 sea contribution explicitly
    h0 = m.emb(x)
    h_att = h0 + m.layers[0].att(m.layers[0].n1(h0))
    if m.layers[0].ffn is not None:
        h_att = h_att + m.layers[0].ffn(m.layers[0].n2(h_att))
    h_after = m.layers[0].sea(h_att)
    delta = h_after - h_att
    say("   ||H_before_sea|| %.6f   ||sea_output|| %.6f   ||delta|| %.6f   ratio %.6f"
        % (float(h_att.norm()), float(h_after.norm()), float(delta.norm()),
           float(delta.norm() / (h_att.norm() + 1e-12))))
    out["step3_sea_contribution"] = {
        "H_before_norm": round(float(h_att.norm()), 6),
        "H_after_norm": round(float(h_after.norm()), 6),
        "delta_norm": round(float(delta.norm()), 6),
        "delta_over_H": round(float(delta.norm() / (h_att.norm() + 1e-12)), 6)}

    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
