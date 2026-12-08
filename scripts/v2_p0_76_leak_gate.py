# -*- coding: utf-8 -*-
"""
P0.76 G0b 泄漏门：写入端是否能看到「答案之后/答案本身」

判据（写死，不事后改）：
  affine 路径：   Δ = ‖out_t(完整) − out_t(答案被替换)‖ / ‖out_t‖ = 0    ← 必须精确 0
  非 affine 路径： 同一指标 ≫ 0（记录当前值，作为「泄漏量」基线）

为什么比 out_t 就够：
  SeaCell.forward 返回 x = H + gate·R。H_t 在两个变体里逐元素相同，
  所以 out_t 的差就等于 R_t 的差，而 R_t 只由写入的状态决定 → 直接反映写入是否泄漏。

G0b-1：affine 与非 affine 两个分支都报（只测一个会分不清「修好了」和「那条路径没走到」）
G0b-2：替换答案段时用「长度相同、内容无关」的随机向量，不用截断
       （截断会改 T，mean(H[0..t]) 的分母变化，两次不同就无法归因到泄漏）

只读：不改 sod_layer.py、不训练、不写 ckpt。
用法： py -3.11 scripts/v2_p0_76_leak_gate.py
"""
from __future__ import annotations

import json
import os
import sys
import copy

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RUNS = os.path.join(os.path.dirname(HERE), "runs")

import sod_layer as SL              # noqa: E402
from sod_v1_config import get_config  # noqa: E402

T = 48           # 总长度
ANS_START = 32   # [0,32) = prompt，[32,48) = 答案段
D = 384
SEED = 0


def build_paths():
    """三种路径：非 affine（泄漏嫌疑）/ affine 向量海 / affine 矩阵海。"""
    base = copy.deepcopy(get_config("0.25oc"))
    base.vocab_size = 108
    base.d_model = D
    out = {}

    c = copy.deepcopy(base)
    c.persist_state = False
    c.affine_state = False
    c.matrix_sea = False
    c.causal_write = False
    out["P1_nonaffine_causalwrite_off"] = c

    c = copy.deepcopy(base)
    c.persist_state = True
    c.affine_state = True
    c.matrix_sea = False
    c.causal_write = True
    out["P2_affine_vec_causalwrite_on"] = c

    c = copy.deepcopy(base)
    c.persist_state = True
    c.affine_state = True
    c.matrix_sea = True
    c.causal_write = True
    c.write_mode = "inst"
    out["P3_affine_matrix_causalwrite_on"] = c

    # 对照：affine 但 causal_write 关（应泄漏 → 证明这个门检得出问题）
    c = copy.deepcopy(base)
    c.persist_state = True
    c.affine_state = True
    c.matrix_sea = False
    c.causal_write = False
    out["P4_affine_vec_causalwrite_off"] = c
    return out


def run_path(cfg):
    torch.manual_seed(SEED)
    cell = SL.SeaCell(cfg).cuda()
    cell.eval()
    # ⚠️ 关键：初始状态下读出端是「双重断开」的——
    #    (a) s_R 初始化为 0（L537 `R = rmsnorm_R(wo_r(Rm)) * s_R`）
    #    (b) wo_r.weight 零初始化（|w|max = 0.0 实测）
    # → 初始化时 R ≡ 0，海流块是严格 no-op，门会测出「全部 Δ=0」的假 CAUSAL_OK。
    # 所以门必须先把读出端「接上」（模拟训练后的状态），否则量具失效。
    with torch.no_grad():
        cell.s_R.fill_(1.0)
        torch.nn.init.normal_(cell.wo_r.weight, std=0.02)

    g = torch.Generator().manual_seed(SEED)
    H = torch.randn(1, T, D, generator=g).cuda()
    # G0b-2：同长度、内容无关的替换（不是截断）
    H2 = H.clone()
    H2[0, ANS_START:, :] = torch.randn(T - ANS_START, D, generator=g).cuda()

    with torch.no_grad():
        outA = cell(H.clone())
        outB = cell(H2.clone())

    diff = (outA - outB).abs()
    scale = outA.abs().mean(dim=-1).clamp_min(1e-12)          # [1,T]
    rel = (diff.mean(dim=-1) / scale)[0]                       # [T]

    prompt_rel = rel[:ANS_START]
    ans_rel = rel[ANS_START:]
    return {
        "delta_prompt_max": float(prompt_rel.max()),
        "delta_prompt_mean": float(prompt_rel.mean()),
        "delta_answer_mean": float(ans_rel.mean()),
        "replacement_took_effect": bool(float(ans_rel.mean()) > 1e-6),
        "verdict": ("CAUSAL_OK" if float(prompt_rel.max()) == 0.0 else "LEAK"),
    }


def main() -> int:
    res = {}
    print(f"{'path':34s} {'Δprompt_max':>13s} {'Δprompt_mean':>13s} {'Δanswer_mean':>13s}  verdict")
    for name, cfg in build_paths().items():
        try:
            r = run_path(cfg)
        except Exception as e:                     # 该路径不可建（配置组合不支持）
            r = {"error": f"{type(e).__name__}: {e}"}
        res[name] = r
        if "error" in r:
            print(f"{name:34s}   [ERROR] {r['error'][:70]}")
        else:
            print(f"{name:34s} {r['delta_prompt_max']:13.3e} {r['delta_prompt_mean']:13.3e} "
                  f"{r['delta_answer_mean']:13.3e}  {r['verdict']}")

    out = {
        "experiment": "P0.76 G0b 泄漏门",
        "script": "scripts/v2_p0_76_leak_gate.py",
        "setup": {"T": T, "ans_start": ANS_START, "d_model": D, "seed": SEED,
                  "replacement": "同长度随机向量（G0b-2），非截断"},
        "criterion": {
            "affine": "Δprompt_max 必须精确 0",
            "non_affine": "Δprompt_max ≫ 0 = 泄漏",
            "note": "Δanswer_mean 应 ≫ 0，用来证明替换确实生效",
        },
        "results": res,
    }
    p = os.path.join(RUNS, "v2_p0_76_leak_gate.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n[out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
