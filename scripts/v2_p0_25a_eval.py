"""P0.25-A 评估：role_binding=off 对照臂（同样训 a_logit + W_w + wo_r）。

判据（用户给定）：
  A ≈ P0.24 的 0.651/1.972/2.090  → CE 改善来自 W_w/wo_r 解冻，不是角色绑定（P0.24 §5 表作废）
  A ≈ P0.21 的 0.901/4.225/3.916  → 角色绑定确实贡献了那 ~50%

同时报 rank(S0)、σ₃/σ₁、样本内槽间 cos（预期回到 2 / 0 / 0.92）。

产物：runs/v2_p0_25a_norb.json
"""
from __future__ import annotations

import json
import os
import statistics
import sys

import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V                        # noqa: E402
import v2_p0_24_eval as E24                      # noqa: E402

ARM = os.path.join(RUNS, "v2_p0_25a_norb_last.pt")
REF = {
    "p0_21_start": {"166": 0.901, "299": 4.225, "499": 3.916},
    "p0_24_rolebind": {"166": 0.651, "299": 1.972, "499": 2.090},
}
TIERS = ((8, "166"), (16, "299"), (28, "499"))
N = 30


def ce_chunked(m, prompt, answer):
    p = V.encode(prompt, V.STOI) + [2]
    a = V.encode(answer, V.STOI) + [2]
    ids = torch.tensor([p + a], device=V.DEV)
    lab = torch.tensor([[-100] * len(p) + a], device=V.DEV)
    parts, st = [], None
    with torch.no_grad():
        for s0 in range(0, ids.shape[1], V.CHUNK):
            lg, st = m(ids[:, s0:s0 + V.CHUNK], None, state_in=st, return_state=True)
            parts.append(lg)
    L = torch.cat(parts, dim=1)
    return float(torch.nn.functional.cross_entropy(
        L[:, :-1].reshape(-1, L.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100))


def main():
    if not os.path.exists(ARM):
        raise SystemExit("缺 ckpt: %s" % ARM)
    m, cfg, step, _, _ = V.build(ARM)
    r16, _ = V.load_anchors()

    ce = {}
    for tier, name in TIERS:
        sub = [x for x in r16 if x["tier"] == tier][:N]
        ce[name] = round(statistics.mean([ce_chunked(m, x["prompt"], x["gold"])
                                          for x in sub]), 3)

    rows = [x for x in r16 if x["tier"] == 8][:N]
    geo = E24.write_geometry(m, rows)
    la = E24.long_anchor(m)
    del m

    # 与两条参照比较（166/299/499 三档平均绝对差）
    d = {k: {t: round(abs(ce[t] - v[t]), 3) for t in ce} for k, v in REF.items()}
    near = "p0_24_rolebind" if sum(d["p0_24_rolebind"].values()) < sum(d["p0_21_start"].values()) \
        else "p0_21_start"
    obj = {
        "experiment": "P0.25-A role_binding=off 对照臂（同样训 a_logit + W_w + wo_r）",
        "arm": os.path.basename(ARM), "step": step,
        "role_binding": bool(getattr(cfg, "role_binding", False)),
        "protocol": "协议 C（答案与 prompt 同处末 chunk）",
        "ce": ce,
        "reference": REF,
        "abs_diff_to_ref": d,
        "nearer_to": near,
        "geometry": geo,
        "long_anchor_exact": {k: la[k]["exact"] for k in ("166", "299", "499")},
        "conclusion": (
            "CE 改善来自 W_w/wo_r 解冻，角色绑定无独立贡献（P0.24 §5 表作废）"
            if near == "p0_24_rolebind" else
            "角色绑定确实贡献了 CE 改善（可写进规格书）"),
        "three_axes": {"exact_long166": la["166"]["exact"]},
    }
    json.dump(obj, open(os.path.join(RUNS, "v2_p0_25a_norb.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"ce": ce, "abs_diff_to_ref": d, "nearer_to": near,
                      "geometry": geo, "exact": obj["long_anchor_exact"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
