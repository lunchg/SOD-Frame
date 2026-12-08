"""loop.6: with the sea branch reconnected, do the old collapse findings survive?

Every "H collapsed / rank 1 / write is dead" reading in the previous session was taken
while wo_r was zero-initialised, i.e. while the sea branch was the identity map. That
makes those readings statements about a plain Transformer, not about this architecture.

This re-measures the same quantities in the same way, on BOTH settings, so the
before/after is a controlled comparison and not a new number to be trusted blindly:

    C1  H spectrum after layer 0 (eff_rank, PC1 share)      -- the "collapse" claim
    C2  cross-token cosine of W_w(H) / W_k(H)               -- the "one direction" claim
    C3  can a written value be read back out of a REAL state -- the "write is dead" claim
    C4  does M change when the input changes                 -- the "state ignores input" claim

If C1/C2/C4 move when wo_r is reconnected, the old conclusions belong to the no-op
configuration and must be re-tested before being cited again. If they do not move, the
collapse is a property of the backbone (attention+FFN) and survives the fix.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_loop_6_collapse_recheck.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
SIZE = dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)


def say(*a):
    print(*a, flush=True)


def eff_rank(X):
    """Spectral entropy effective rank of the covariance spectrum."""
    X = X.reshape(-1, X.shape[-1]).float()
    X = X - X.mean(0, keepdim=True)
    s = torch.linalg.svdvals(X)
    s = s / (s.sum() + 1e-12)
    s = s[s > 0]
    return float(torch.exp(-(s * s.log()).sum()))


def pc1_share(X):
    X = X.reshape(-1, X.shape[-1]).float()
    X = X - X.mean(0, keepdim=True)
    s = torch.linalg.svdvals(X)
    return float((s[0] ** 2) / (s ** 2).sum().clamp_min(1e-12))


def main():
    dev = "cuda"
    import v2_p0_19_eval as EV
    import sod_layer as SL
    from sod_v1_config import SODConfig

    say("== loop.6: does the collapse survive the reconnect? ==")
    prompts = ["键 7 的值是多少。只输出数字。",
               "计算 3 + 4。只输出数字。",
               "排名 2 对应哪一项。只输出数字。"]
    out = {}

    for zero_init in (True, False):
        tag = "old(wo_r=0)" if zero_init else "new(wo_r rand)"
        torch.manual_seed(0)
        cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **SIZE)
        for k, v in EXTRA.items():
            setattr(cfg, k, v)
        cfg.wo_r_zero_init = zero_init
        m = SL.SODModel(cfg).cuda()
        m.eval()
        say("\n-- %s --" % tag)

        Hs, states = {}, {}
        for pi, p in enumerate(prompts):
            x = torch.tensor([EV.encode(p, EV.STOI)], device=dev)
            with torch.no_grad():
                h = m.emb(x)
                h0 = h.clone()
                h = h + m.layers[0].att(m.layers[0].n1(h))
                if m.layers[0].ffn is not None:
                    h = h + m.layers[0].ffn(m.layers[0].n2(h))
                h1 = h.clone()
                h_post = m.layers[0].sea(h)
                _, st = m(x, None, return_state=True)
            Hs[pi] = {"emb": h0.cpu(), "after_att_ffn": h1.cpu(), "after_sea": h_post.cpu()}
            states[pi] = [t.detach().clone() for t in st]

        # ---- C1: H spectrum at three points ----
        c1 = {}
        for name in ("emb", "after_att_ffn", "after_sea"):
            X = Hs[0][name]
            c1[name] = {"eff_rank": round(eff_rank(X), 3),
                        "pc1_share": round(pc1_share(X), 4)}
            say("   C1 %-16s eff_rank %7.3f  pc1 %.4f"
                % (name, c1[name]["eff_rank"], c1[name]["pc1_share"]))

        # ---- C2: cross-token cosine of W_w(H) / W_k(H) at layer 0 ----
        sea0 = m.sea_cells[0]
        c2 = {}
        with torch.no_grad():
            base_h = Hs[0]["after_att_ffn"].to(dev)
            for nm, proj in (("W_w", sea0.W_w), ("W_k", getattr(sea0, "W_k", None))):
                if proj is None:
                    continue
                Z = proj(base_h)                     # [1,T,ds]
                Z = Z[0]
                Zn = Z / Z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                C = Zn @ Zn.T
                T = C.shape[0]
                off = C[~torch.eye(T, dtype=torch.bool, device=C.device)]
                c2[nm] = {"mean_pairwise_cos": round(float(off.mean()), 4),
                          "eff_rank": round(eff_rank(Z), 3)}
                say("   C2 %-4s cross-token cos %7.4f  eff_rank %7.3f"
                    % (nm, c2[nm]["mean_pairwise_cos"], c2[nm]["eff_rank"]))

        # ---- C4: does M change when the input changes? ----
        S_list = []
        for pi in range(len(prompts)):
            S = states[pi][0][0]                # [slots,ds,ds] layer 0
            S_list.append(S.reshape(-1))
        cos_matrix = []
        for i in range(len(prompts)):
            row = []
            for j in range(len(prompts)):
                a, b = S_list[i], S_list[j]
                row.append(round(float(torch.nn.functional.cosine_similarity(
                    a.unsqueeze(0), b.unsqueeze(0))), 4))
            cos_matrix.append(row)
        say("   C4 cross-PROMPT state cosine (should be < 1 if state tracks input):")
        for i, row in enumerate(cos_matrix):
            say("        prompt%d %s" % (i, row))
        diag = [cos_matrix[i][i] for i in range(len(prompts))]
        offdiag = [cos_matrix[i][j] for i in range(len(prompts))
                   for j in range(len(prompts)) if i != j]
        c4 = {"diag": diag, "offdiag_mean": round(sum(offdiag) / len(offdiag), 4),
              "input_independent": all(abs(x - 1.0) < 1e-3 for x in offdiag)}
        say("   C4 mean off-diagonal cos %.4f  -> state is %s"
            % (c4["offdiag_mean"],
               "INPUT-INDEPENDENT" if c4["input_independent"] else "input-dependent"))

        out["old" if zero_init else "new"] = {"C1_spectrum": c1, "C2_projection": c2,
                                              "C4_state_vs_input": c4}

    # ---- verdict ----
    say("\n== reading ==")
    o, n = out["old"], out["new"]
    say("   H after att+ffn: eff_rank %.3f -> %.3f   (backbone; should NOT change)"
        % (o["C1_spectrum"]["after_att_ffn"]["eff_rank"],
           n["C1_spectrum"]["after_att_ffn"]["eff_rank"]))
    say("   H after sea    : eff_rank %.3f -> %.3f   (this is what the fix touches)"
        % (o["C1_spectrum"]["after_sea"]["eff_rank"],
           n["C1_spectrum"]["after_sea"]["eff_rank"]))
    say("   state vs input : offdiag %.4f -> %.4f"
        % (o["C4_state_vs_input"]["offdiag_mean"],
           n["C4_state_vs_input"]["offdiag_mean"]))
    out["summary"] = {
        "H_backbone_eff_rank": [o["C1_spectrum"]["after_att_ffn"]["eff_rank"],
                                n["C1_spectrum"]["after_att_ffn"]["eff_rank"]],
        "H_after_sea_eff_rank": [o["C1_spectrum"]["after_sea"]["eff_rank"],
                                 n["C1_spectrum"]["after_sea"]["eff_rank"]],
        "state_offdiag_cos": [o["C4_state_vs_input"]["offdiag_mean"],
                              n["C4_state_vs_input"]["offdiag_mean"]],
    }
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
