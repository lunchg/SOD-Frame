"""P0.19 训练后复核：closed_form 与 converge 的 S*/logits 一致性（Gate-1 口径）。

输出 runs/v2_p0_19_closed_form_check.json
"""
from __future__ import annotations

import json
import os
import sys

import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402


def main():
    m, cfg, step, _, _ = V.build(os.path.join(RUNS, "v2_p0_19_coverage_last.pt"))
    _, rows19 = V.load_anchors()
    out = {"experiment": "P0.19 训练后 closed_form vs converge 复核",
           "ckpt": "v2_p0_19_coverage_last.pt", "step": step, "tol": 1e-6,
           "tiers": {}}
    for tier, nmax in ((34, 6), (240, 3)):
        rows = [r for r in rows19 if r["tier"] == tier and r["kind"] == "repeat"][:nmax]
        state_d, logit_d, iters, resid = [], [], [], []
        for r in rows:
            ids = torch.tensor([V.encode(r["prompt"], V.STOI) + [V.EOS]], device="cuda")
            for c in m.sea_cells:
                c.state_mode = "closed_form"
            with torch.no_grad():
                lc, sc, _ = V.prefill(m, ids)
            for c in m.sea_cells:
                c.state_mode = "converge"
                c.max_state_iters = 64
                c.state_tol = 1e-6
            with torch.no_grad():
                lv, sv, _ = V.prefill(m, ids)
            for a, b in zip(sc, sv):
                state_d.append(float((a - b).norm() / (b.norm() + 1e-12)))
            logit_d.append(float((lc - lv).abs().max()))
            iters.append(max(int(c._saved.get("conv_iters", 0)) for c in m.sea_cells))
            resid.append(max(float(c._saved.get("conv_resid", 0)) for c in m.sea_cells))
            for c in m.sea_cells:
                c.max_state_iters = 32
        out["tiers"][str(tier)] = {
            "n": len(rows),
            "tokens_mean": round(sum(r["tokens"] for r in rows) / len(rows), 1),
            "state_rel_diff_max": round(max(state_d), 10),
            "logit_max_abs_diff": round(max(logit_d), 10),
            "conv_iters": iters, "conv_resid_max": round(max(resid), 12)}
    a = [round(float(v), 6) for c in m.sea_cells for v in
         torch.exp(-torch.nn.functional.softplus(c.log_lambda)).detach().cpu()]
    out["a_after_train"] = a
    out["verdict"] = "PASS" if all(v["logit_max_abs_diff"] < 1e-4
                                   for v in out["tiers"].values()) else "FAIL"
    json.dump(out, open(os.path.join(RUNS, "v2_p0_19_closed_form_check.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
