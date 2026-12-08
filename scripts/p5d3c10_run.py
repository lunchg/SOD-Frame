"""SOD V1.0 0.25OC · P5d3c10: widened token_soft write + L_contrast.

Single variable (方案A): SeaCell.wq_t / wk_t  d -> write_hidden(128) -> d_state(64), GELU,
no LayerNorm.  d_state stays 64, wv_t untouched, everything else identical to
scripts/sod_v1_train4800.py (same seed 0, same data order step % len(data), same LR 3e-4,
same lam_write 0.5 / ent 1.95 / div 0.1, no input noise).

L_contrast (cross-sample, tau = 0.1):
    L = 0.2 * L_S0 + 0.1 * L_S8
    L_S0 / L_S8 = mean over pairs of  tau * log(1 + exp((cos - m) / tau))   with m = 0.3
i.e. the tau-sharpened hinge form of -log softmax(sim / tau).  NOTE the sign: the spec
in the handoff writes `-log softmax(S0_i . S0_j^T / tau)`, which *maximises* similarity
between different samples and would drive cos -> 1; the stated objective (cross-sample
divergence, final gate S0 cos < 0.85) needs the negative similarity, which is what this
implements.  The margin m = 0.3 stops the push once cos is under the target band.

B = 1 is kept (VRAM), so cross-sample pairs come from a detached queue of the previous
N samples' S0/S8 slot-mean vectors -- QUEUE IMPLEMENTATION, not true in-batch pairs; the
gradient only flows through the current sample (asymmetric anchor).  A warning is recorded.

Every --probe-every steps: per-token CE (train batch + 12-sample probe mean), S0 cross-sample
cos, per-sample spectrum of S0 (top-6 normalised singular values, sigma2/sigma1, sigma3/sigma1,
rank = #{sv > 1% max}), S8 slot cos, K rel change, L_write, L_contrast_S0/S8, plus write-path
diagnostics (slot attention entropy / max weight, ||q_slot|| / ||w_bias(H.mean)||).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from sod_v1_config import get_config      # noqa: E402
from sod_layer import SODModel            # noqa: E402
from sod_v1_vocab import encode           # noqa: E402

PROBE_N = 12
RANK_FRAC = 0.01


def _aff_param_items(c):
    """P0.20：覆盖律参数（a 的参数化随 cfg.a_param 变）。"""
    items = [("W_w", c.W_w.weight), ("route_w", c.route_w.weight),
             ("alpha", c.alpha), ("wo_r", c.wo_r.weight)]
    items.append(("a_logit", c.a_logit) if getattr(c, "a_param", "softplus") == "logit"
                 else ("log_lambda", c.log_lambda))
    return items


# ---------------------------------------------------------------- metric helpers
def vec_cos(mats):
    M = np.stack([m.reshape(-1) for m in mats])
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    return float((C.sum() - n) / (n * (n - 1)))


def slot_cos(mats):
    A = np.stack(mats)
    A = A / (np.linalg.norm(A, axis=2, keepdims=True) + 1e-12)
    n = A.shape[0]
    vals = []
    for i in range(A.shape[1]):
        C = A[:, i, :] @ A[:, i, :].T
        vals.append(float((C.sum() - n) / (n * (n - 1))))
    return float(np.mean(vals))


def spectrum(mats, k=6):
    """Per-sample SVD of the [slots, d_state] state; averaged normalised spectrum."""
    svs, ranks, s21, s31 = [], [], [], []
    for m in mats:
        s = np.linalg.svd(m, compute_uv=False)
        if s[0] <= 0:
            continue
        sn = s / s[0]
        svs.append(sn)
        ranks.append(int((sn > RANK_FRAC).sum()))
        s21.append(float(sn[1]) if len(sn) > 1 else 0.0)
        s31.append(float(sn[2]) if len(sn) > 2 else 0.0)
    out = np.zeros(k)
    for sn in svs:
        out[:min(k, len(sn))] += sn[:k]
    out = out / max(1, len(svs))
    return {
        "sv_top6": [round(float(x), 4) for x in out],
        "rank_ge_2": bool(int(round(np.mean(ranks))) >= 2),
        "rank_mean": round(float(np.mean(ranks)), 2),
        "rank_min": int(min(ranks)),
        "sigma2_over_1": round(float(np.mean(s21)), 4),
        "sigma3_over_1": round(float(np.mean(s31)), 4),
        "sigma2_over_1_min": round(float(min(s21)), 4),
    }


# ---------------------------------------------------------------- L_contrast
def slot_mean_norm(S):
    """[B, slots, ds] -> normalised slot-mean vector [ds] (kept on graph)."""
    v = S[0].float().mean(dim=0)
    return v / (v.norm() + 1e-12)


def contrast_terms(model, queue, tau, margin, band=False, lower=0.3, upper=0.7):
    """Cross-sample contrast between the current sample and the detached queue anchors.

    hinge (P5d3c10, G):  tau * softplus((cos - margin)/tau)          -- one-sided, pushes cos down
    band  (P5d3c11):     max(0, cos - upper)^2 + max(0, lower - cos)^2
                         -- zero inside [lower, upper], so it stops pulling once the pair is
                            in the healthy band instead of driving cos to negative values.
    """
    if not queue:
        z = torch.zeros((), device="cuda")
        return z, z, 0
    l0 = l8 = None
    cnt = 0
    for c in model.sea_cells:
        st = c._saved.get("states")
        if st is None:
            continue
        v0 = slot_mean_norm(st[0])
        v8 = slot_mean_norm(st[-1])
        for q0, q8 in queue:
            c0 = v0 @ q0
            c8 = v8 @ q8
            if band:
                t0 = torch.clamp(c0 - upper, min=0.0) ** 2 + torch.clamp(lower - c0, min=0.0) ** 2
                t8 = torch.clamp(c8 - upper, min=0.0) ** 2 + torch.clamp(lower - c8, min=0.0) ** 2
            else:
                t0 = tau * F.softplus((c0 - margin) / tau)
                t8 = tau * F.softplus((c8 - margin) / tau)
            l0 = t0 if l0 is None else l0 + t0
            l8 = t8 if l8 is None else l8 + t8
            cnt += 1
    if l0 is None:
        z = torch.zeros((), device="cuda")
        return z, z, 0
    return l0 / cnt, l8 / cnt, cnt


# ---------------------------------------------------------------- probe
def probe(model, data, n=PROBE_N):
    model.eval()
    if not model.sea_cells:
        # P0 对照（纯 Transformer / no_sea）：没有海流块可诊断，只报 CE
        ces = []
        with torch.no_grad():
            for i in range(n):
                p, a = data[i]
                ids = torch.tensor([p + a], device="cuda")
                labels = torch.tensor([[-100] * len(p) + a], device="cuda")
                loss, _ = model(ids, labels)
                ces.append(float(loss))
        model.train()
        return {"ce_probe": round(float(np.mean(ces)), 4), "no_sea": True}
    for c in model.sea_cells:          # attention-geometry diagnostics only during probing
        c.diag = True
    if getattr(model.sea_cells[0], "affine_state", False):
        # P0.19 仿射路径没有 write()，A_write_*/tok 诊断不存在；只报与 S 直接相关的量
        S0, S8, rel, ces, ar_ent, ar_max, gates, alphas = ([] for _ in range(8))
        with torch.no_grad():
            for i in range(n):
                p, a = data[i]
                ids = torch.tensor([p + a], device="cuda")
                labels = torch.tensor([[-100] * len(p) + a], device="cuda")
                loss, _ = model(ids, labels)
                ces.append(float(loss))
                c = model.sea_cells[0]
                st = c._saved["states"]
                v0 = st[1] if len(st) > 1 else st[0]

                def _flat(x):
                    """P0.26：矩阵海的状态是 [n,ds,ds]，展平成 [n,ds*ds] 供既有诊断使用。"""
                    arr = x[0].detach().float().cpu().numpy()
                    return arr.reshape(arr.shape[0], -1) if arr.ndim > 2 else arr

                S0.append(_flat(v0))
                S8.append(_flat(st[-1]))
                rel.append(float((st[-1][0] - v0[0]).norm() / (v0[0].norm() + 1e-12)))
                Ar = c._saved.get("A_r")
                if Ar is not None:
                    pa = Ar.clamp_min(1e-30)
                    ar_ent.append(float((-(pa * pa.log()).sum(-1)).mean()))
                    n_ans = len(a)
                    ar_max.append(float(Ar[0, -n_ans:, :].max(dim=-1).values.mean()))
                gates.append(float(torch.sigmoid(c.alpha_r)))
                alphas.append(float(c.alpha_r))
        model.train()
        for c in model.sea_cells:
            c.diag = False
        sp = spectrum(S0)
        # P0.26 矩阵海诊断：单槽 ds×ds 的 rank / σ₂σ₁ / 秩1 退化率（判「是否退化成向量海」）
        if model.sea_cells and getattr(model.sea_cells[0], "matrix_sea", False):
            Mm = model.sea_cells[0]._saved["states"][-1][0].detach().float().cpu().numpy()
            if Mm.ndim == 3:
                rr, ss, r1 = [], [], []
                for i in range(Mm.shape[0]):
                    sv = np.linalg.svd(Mm[i], compute_uv=False)
                    svn = sv / (sv[0] + 1e-12)
                    rr.append(int((svn > RANK_FRAC).sum()))
                    ss.append(float(svn[1]) if len(svn) > 1 else 0.0)
                    r1.append(bool(float(svn[1]) < 0.1) if len(svn) > 1 else True)
                sp.update({"matrix_rank_mean": round(float(np.mean(rr)), 2),
                           "matrix_rank_min": int(min(rr)),
                           "matrix_sigma2_over_1": round(float(np.mean(ss)), 4),
                           "matrix_rank1_frac": round(float(np.mean(r1)), 3)})
        sp.update({
            "ce_probe": round(float(np.mean(ces)), 4),
            "S0_cos": round(vec_cos(S0), 4),
            "S8_slot_cos": round(slot_cos(S8), 4),
            "S0_slot_cos": round(slot_cos(S0), 4),
            "K_rel": round(float(np.mean(rel)), 4),
            "A_write_ent": 0.0, "A_write_ent_norm": 0.0, "A_write_max": 0.0,
            "att_tok_ent_norm": 0.0, "logit_tok_std": 0.0, "logit_slot_std": 0.0,
            "q_bias_ratio": 0.0, "tok_rank": 0, "tok_sigma2_over_1": 0.0,
            "E_ent": 0.0, "E_ent_norm": 0.0, "E_logit_std": 0.0,
            "U_slot_cos": 0.0, "state_slot_cos": [0.0, 0.0, 0.0, 0.0],
            "alpha_r": round(float(np.mean(alphas)), 4),
            "gate": round(float(np.mean(gates)), 5),
            "R_over_H_raw": 0.0, "R_over_H_gated": 0.0,
            "A_r_ent": round(float(np.mean(ar_ent)), 4) if ar_ent else None,
            "A_r_max": round(float(np.mean(ar_max)), 4) if ar_max else None,
            "affine_probe": True,
        })
        return sp
    S0, S8, rel, ces = [], [], [], []
    a_ent, a_max, qbr = [], [], []
    t_ent, t_std, s_std = [], [], []
    e_ent, e_std, u_cos, state_cos = [], [], [], []
    gates, alphas, r_raw, r_gated = [], [], [], []
    ar_ent, ar_cos = [], []
    with torch.no_grad():
        for i in range(n):
            p, a = data[i]
            ids = torch.tensor([p + a], device="cuda")
            labels = torch.tensor([[-100] * len(p) + a], device="cuda")
            loss, _ = model(ids, labels)
            ces.append(float(loss))
            c = model.sea_cells[0]
            st = c._saved["states"]
            S0.append(st[0][0].float().cpu().numpy())
            S8.append(st[-1][0].float().cpu().numpy())
            rel.append(float((st[-1][0] - st[0][0]).norm() / (st[0][0].norm() + 1e-12)))
            Ar = c._saved.get("A_r")
            if Ar is not None:
                pa = Ar.clamp_min(1e-30)
                ar_ent.append(float((-(pa * pa.log()).sum(-1)).mean()))
                # 选槽集中度：答案位置上的最大权重均值（越接近 1 越"选得准"）
                n_ans = len(a)
                ar_cos.append(float(Ar[0, -n_ans:, :].max(dim=-1).values.mean()))
            a_ent.append(c._saved["A_write_ent"])
            a_max.append(c._saved["A_write_max"])
            qbr.append(c._saved["q_bias_ratio"])
            t_ent.append(c._saved["att_tok_ent"])
            t_std.append(c._saved["logit_tok_std"])
            s_std.append(c._saved["logit_slot_std"])
            e_ent.append(c._saved["E_ent"])
            e_std.append(c._saved["E_logit_std"])
            u_cos.append(c._saved["U_slot_cos"])
            state_cos.append(c._saved["state_slot_cos"])
            gates.append(c._saved.get("gate", 0.0))
            alphas.append(c._saved.get("alpha_r", 0.0))
            r_raw.append(c._saved.get("R_over_H_raw", 0.0))
            r_gated.append(c._saved.get("R_over_H_gated", 0.0))
    model.train()
    for c in model.sea_cells:
        c.diag = False
    sp = spectrum(S0)
    tlen = float(np.mean([len(data[i][0]) + len(data[i][1]) for i in range(n)]))
    tk = model.sea_cells[0]._saved["tok"]
    tk = tk[0] if tk.dim() == 3 else tk
    tokm = tk.float().cpu().numpy()                                   # [T, ds]
    tok_sv = np.linalg.svd(tokm, compute_uv=False)
    sp.update({
        "ce_probe": round(float(np.mean(ces)), 4),
        "S0_cos": round(vec_cos(S0), 4),
        "S8_slot_cos": round(slot_cos(S8), 4),
        "S0_slot_cos": round(slot_cos(S0), 4),
        "K_rel": round(float(np.mean(rel)), 4),
        "A_write_ent": round(float(np.mean(a_ent)), 3),
        "A_write_ent_norm": round(float(np.mean(a_ent)) / float(np.log(tlen)), 3),
        "A_write_max": round(float(np.mean(a_max)), 4),
        "att_tok_ent_norm": round(float(np.mean(t_ent)) / float(np.log(tlen)), 3),
        "logit_tok_std": round(float(np.mean(t_std)), 4),
        "logit_slot_std": round(float(np.mean(s_std)), 4),
        "q_bias_ratio": round(float(np.mean(qbr)), 4),
        "tok_rank": int((tok_sv > RANK_FRAC * tok_sv[0]).sum()) if tok_sv[0] > 0 else 0,
        "tok_sigma2_over_1": round(float(tok_sv[1] / tok_sv[0]), 4) if len(tok_sv) > 1 else 0.0,
        "E_ent": round(float(np.mean(e_ent)), 4),
        "E_ent_norm": round(float(np.mean(e_ent)) / float(np.log(4.0)), 4),
        "E_logit_std": round(float(np.mean(e_std)), 4),
        "U_slot_cos": round(float(np.mean(u_cos)), 4),
        "state_slot_cos": [round(float(x), 4) for x in np.mean(np.array(state_cos), axis=0)],
        "alpha_r": round(float(np.mean(alphas)), 4),
        "gate": round(float(np.mean(gates)), 5),
        "R_over_H_raw": round(float(np.mean(r_raw)), 5),
        "R_over_H_gated": round(float(np.mean(r_gated)), 5),
        "A_r_ent": round(float(np.mean(ar_ent)), 4) if ar_ent else None,
        "A_r_max": round(float(np.mean(ar_cos)), 4) if ar_cos else None,
    })
    return sp


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--preset", default="0.25oc",
                    choices=["0.25oc", "0.5oc", "1.0oc_lite"],
                    help="capacity preset; 0.5oc/1.0oc_lite keep the architecture identical "
                         "(single-variable)")
    ap.add_argument("--write-hidden", type=int, default=None,
                    help="token_soft q/k hidden width (default from preset)")
    ap.add_argument("--d-state", type=int, default=None)
    ap.add_argument("--slots", type=int, default=None)
    ap.add_argument("--attn-temp", type=float, default=0.0,
                    help=">0 -> cosine attention with this temperature (方案C)")
    ap.add_argument("--wv-slot-write", action="store_true",
                    help="方案D: slot-specific write value projection")
    ap.add_argument("--u-center", action="store_true",
                    help="方案E: centre U over slots in the update")
    ap.add_argument("--u-center-norm", action="store_true",
                    help="方案E2: centre U and rescale it to the state magnitude")
    ap.add_argument("--l-s0", type=float, default=0.2)
    ap.add_argument("--l-s8", type=float, default=0.1)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--contrast-band", action="store_true",
                    help="P5d3c11: soft target band instead of the one-sided hinge")
    ap.add_argument("--lower", type=float, default=0.3, help="band lower edge (P5d3c11)")
    ap.add_argument("--upper", type=float, default=0.7, help="band upper edge (P5d3c11)")
    ap.add_argument("--osc-std", type=float, default=0.05,
                    help="oscillation gate: S8 std must stay under this")
    ap.add_argument("--osc-jump", type=float, default=0.15,
                    help="oscillation gate: max |S8_{t+1}-S8_t| must stay under this")
    ap.add_argument("--variance-out", default=None, help="write L_contrast mean/var stats here")
    ap.add_argument("--compare-prefix", default=None,
                    help="stage prefix whose contrast curve is the variance baseline")
    ap.add_argument("--final-ckpt", default=None,
                    help="name of the ckpt to write when every gate passes "
                         "(default: ckpt_<prefix>.pt; set explicitly to avoid clobbering)")
    ap.add_argument("--contrast-grad-clip", type=float, default=0.0,
                    help="P5d3c11b: cap the norm of the contrast-term gradient (0 = off)")
    ap.add_argument("--r-ema-decay", type=float, default=0.99,
                    help="readout centring EMA decay (default 0.99); diagnostic knob for the "
                         "slow S0/S8 regime flips")
    ap.add_argument("--alpha-r-init", type=float, default=-4.0,
                    help="readout gate init (gate = sigmoid(alpha_r)); -4 = 0.018 (muted), "
                         "-2 = 0.119 (gate fix)")
    ap.add_argument("--aux-state", action="store_true",
                    help="P5d3c5 auxiliary state head (training only)")
    ap.add_argument("--aux-state-src", choices=["r_state", "s_k"], default="r_state",
                    help="aux head input: read path (R_state) or write path (S_K.mean)")
    ap.add_argument("--wq-min", type=float, default=0.05,
                    help="gate-fix: absolute lower bound on the wq_t gradient norm")
    ap.add_argument("--aux-s0", action="store_true",
                    help="做法 2: bypass head on S0 (write output) -> CE")
    ap.add_argument("--lambda-s0", type=float, default=0.0,
                    help="weight of the S0 bypass CE")
    ap.add_argument("--lambda-state", type=float, default=0.0,
                    help="weight of the auxiliary L_state term")
    ap.add_argument("--init", default=None,
                    help="start from this checkpoint instead of random init (model weights only)")
    ap.add_argument("--lambda-readout", type=float, default=0.0,
                    help="C2: weight of 1 - cos(R_pooled, mean answer-token embedding)")
    ap.add_argument("--lambda-ar", type=float, default=0.0,
                    help="C1: weight of the A_r slot-selection CE on answer positions")
    ap.add_argument("--rope-theta", type=float, default=0.0,
                    help="V2.0: >0 enables standard RoPE on Q/K (10000 = Llama-style); "
                         "0 keeps the position-free baseline")
    ap.add_argument("--gate-fix", action="store_true",
                    help="judge/ckpt by the gate-fix criteria instead of the sea-state gates")
    ap.add_argument("--gate-min", type=float, default=0.08)
    ap.add_argument("--rh-min", type=float, default=0.05)
    ap.add_argument("--wq-wv-min", type=float, default=0.1)
    ap.add_argument("--queue", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-every", type=int, default=50)
    ap.add_argument("--save-ckpt", action="store_true", help="save the final stage checkpoint")
    ap.add_argument("--save-every", action="store_true", help="also save one ckpt per probe")
    ap.add_argument("--train-file", default="simple_train.jsonl",
                    help="training jsonl under runs/ (default simple_train.jsonl; "
                         "use simple_train_4800.jsonl for the data-scaled variant)")
    ap.add_argument("--ce-only", action="store_true",
                    help="P0 实验：总损失只保留 CE，去掉 L_write/ent/div/L_contrast/"
                         "L_state/L_readout/L_ar（用于验证辅助损失是否压过 CE）")
    ap.add_argument("--no-sea", action="store_true",
                    help="P0 对照：不插海流块，退化为纯 Transformer（同样的 Attention+FFN）")
    ap.add_argument("--tag", default="")
    # ---- V3.0 原生框架预研（三个组件，各 10000 步小规模验证）----
    ap.add_argument("--no-ffn", action="store_true",
                    help="V3.0 组件①：去掉 FFN，由海流块承担逐 token 变换")
    ap.add_argument("--sea-all", action="store_true",
                    help="V3.0 组件①：每层都插海流块（配合 --no-ffn）")
    ap.add_argument("--state-direct", action="store_true",
                    help="V3.0 组件②：OC→OC 直连（64->64 投影，跳过 H）")
    # ---- P0.16A：选择性写入 + 槽精度分档 ----
    ap.add_argument("--selective-write", action="store_true",
                    help="P0.16A：写门控 v_t=sigmoid(W_v h_t)，<0.5 的 token 不参与写")
    ap.add_argument("--anchor-slots", type=int, default=0,
                    help="P0.16A：前 N 个槽为锚点槽（K 步递推中冻结）")
    ap.add_argument("--anchor-precision", default="fp16",
                    choices=["fp16", "int4", "1bit", "none"],
                    help="P0.16A：锚点槽精度（fake quant）")
    ap.add_argument("--work-precision", default="none",
                    choices=["none", "int4", "1bit", "fp16"],
                    help="P0.16A：工作槽精度（fake quant）")
    ap.add_argument("--overwrite-rule", default="none", choices=["none", "norm"],
                    help="P0.16A：工作槽覆盖判据（norm = 只有 ||new||>||old|| 才替换）")
    ap.add_argument("--no-grad-checkpoint", action="store_true",
                    help="P0.16A：关闭 gradient checkpointing（数值等价，训练更快、显存更高）")
    # ---- P0.19：仿射覆盖律 / 跨 chunk 持续状态（默认全关，老 ckpt 行为不变）----
    ap.add_argument("--affine-state", action="store_true",
                    help="P0.19：SeaCell 用仿射不动点算子 F(S)=a⊙S+b（需同时 --persist-state）")
    ap.add_argument("--persist-state", action="store_true",
                    help="P0.19：SeaCell 接收 state_in / 产出 state_out（跨 chunk 持续状态）")
    ap.add_argument("--state-mode", default="fixed_k",
                    choices=["fixed_k", "converge", "closed_form"],
                    help="P0.19：fixed_k=旧固定 K（默认）/ converge=真迭代到 tol / closed_form=闭式")
    ap.add_argument("--state-tol", type=float, default=1e-4,
                    help="P0.19：converge 的相对残差阈值")
    ap.add_argument("--max-state-iters", type=int, default=32,
                    help="P0.19：converge 的最大迭代步数")
    ap.add_argument("--state-damping", type=float, default=0.0,
                    help="P0.19：阻尼系数（0=不阻尼；仿射算子固定点与阻尼无关）")
    ap.add_argument("--chunk-len", type=int, default=0,
                    help="P0.19：>0 时把每条训练序列切成 <=N 的连续 chunk 并沿 state 传递"
                         "（0=单 chunk，向后兼容）")
    ap.add_argument("--state-probe-every", type=int, default=0,
                    help="P0.19：>0 时每隔 N 步记录覆盖律各参数的梯度范数（0=不记）")
    ap.add_argument("--detach-state", action="store_true",
                    help="P0.19 关断对照：覆盖状态只前向（S.detach() 进读出），写参数收不到梯度")
    ap.add_argument("--a-param", default="softplus", choices=["softplus", "logit"],
                    help="P0.20：a 的参数化。softplus=旧 exp(-softplus(λ))；"
                         "logit=新 sigmoid(a_logit)（从旧 ckpt 精确映射）")
    ap.add_argument("--causal-write", action="store_true",
                    help="P0.21：h_t=mean(H[0..t]) 因果写入（默认关；修训练/推理泄漏）")
    ap.add_argument("--role-binding", action="store_true",
                    help="P0.24：写入端角色绑定 w = R(±1 角色表) ⊙ W_w(h) + α·route（默认关）")
    ap.add_argument("--matrix-sea", action="store_true",
                    help="P0.26：矩阵海写入（状态 [n,ds]->[n,ds,ds]，M = a·M_prev + (R⊙v)⊗k，读出 M@q；默认关）")
    ap.add_argument("--readout", default="inverse", choices=["inverse", "orth"],
                    help="P0.39：矩阵海读出方式 inverse=现状（M@q，隐含依赖 G 可逆）/ "
                         "orth=Hadamard 码相关读出（不求逆）")
    ap.add_argument("--write-mode", default="mean", choices=["mean", "inst", "diff"],
                    help="P0.27：矩阵写入内容 mean=累积均值（默认）/ inst=H_t / diff=H_t-H_{t-1}")
    ap.add_argument("--a-fixed", type=float, default=None,
                    help="P0.27：把 a 固定为该值（不训练 a_logit），用于避免 P0.23 的「a 训不上去」")
    ap.add_argument("--readout-reverse", action="store_true",
                    help="P0.27：评测时使用反推读出（训练仍用正向 CE）")
    ap.add_argument("--answer-tokenwise", action="store_true",
                    help="P0.25-B：答案 token 各自单独成 chunk（T=1 逐个传状态），使训练时只能靠 S 读，"
                         "与推理端单步解码对齐（默认关）")
    ap.add_argument("--train-only", default="all",
                    choices=["all", "wo_r", "wo_r_norm", "a_logit", "rolebind", "matrixsea"],
                    help="P0.21 θ 读出实验：all=全参；wo_r=只训读出；"
                         "wo_r_norm=读出+最终 RMSNorm(norm.w) 的最小解冻；"
                         "a_logit=P0.23 单变量只训覆盖律 a（2 cell x 4 槽 = 8 个参数）；"
                         "rolebind=P0.24 训 a_logit + W_w + wo_r（角色绑定后重校准写入与读出）；"
                         "matrixsea=P0.26 训 a_logit + W_w + W_k + wo_r（矩阵海）")
    ap.add_argument("--max-seq-len", type=int, default=384,
                    help="P0.23：训练样本 prompt+answer 的最大 token 数（默认 384，"
                         "老实验不变；长锚点 499 档需调高到 640 左右）")
    ap.add_argument("--param-delta-out", default=None,
                    help="P0.19：训练前后覆盖律参数变化 / a 分布的 JSON 输出路径（runs/ 下）")
    args = ap.parse_args()

    prefix = args.prefix or ("p5d3c10_s%d" % args.steps)
    toks = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"), encoding="utf-8"))["tokens"]
    stoi = {t: i for i, t in enumerate(toks)}
    cfg = copy.deepcopy(get_config(args.preset))
    cfg.vocab_size = len(toks)
    # 0.25oc 默认 write_hidden=128；0.5oc/1.0oc_lite 按 d_model 同比例放大（单变量：只放大容量）
    if args.write_hidden is not None:
        cfg.write_hidden = args.write_hidden
    elif args.preset == "0.5oc":
        cfg.write_hidden = 170
    elif args.preset == "1.0oc_lite":
        cfg.write_hidden = 256
    cfg.attn_temp = args.attn_temp
    cfg.wv_slot_write = args.wv_slot_write
    cfg.u_center = args.u_center
    cfg.u_center_norm = args.u_center_norm
    cfg.r_ema_decay = args.r_ema_decay
    cfg.alpha_r_init = args.alpha_r_init
    cfg.aux_state = args.aux_state
    cfg.aux_state_src = args.aux_state_src
    cfg.aux_s0 = args.aux_s0
    cfg.rope_theta = args.rope_theta
    cfg.no_sea = args.no_sea
    cfg.no_ffn = bool(args.no_ffn)
    cfg.sea_all = bool(args.sea_all)
    cfg.state_direct = bool(args.state_direct)
    cfg.grad_checkpoint = not bool(args.no_grad_checkpoint)
    cfg.selective_write = bool(args.selective_write)
    cfg.anchor_slots = int(args.anchor_slots)
    cfg.anchor_precision = args.anchor_precision
    cfg.work_precision = args.work_precision
    cfg.overwrite_rule = args.overwrite_rule
    cfg.affine_state = bool(args.affine_state)
    cfg.persist_state = bool(args.persist_state)
    cfg.state_mode = args.state_mode
    cfg.state_tol = float(args.state_tol)
    cfg.max_state_iters = int(args.max_state_iters)
    cfg.state_damping = float(args.state_damping)
    cfg.recompute_on = (args.state_mode != "closed_form")
    cfg.detach_state = bool(args.detach_state)
    cfg.a_param = args.a_param
    cfg.causal_write = bool(args.causal_write)
    cfg.role_binding = bool(getattr(args, "role_binding", False))
    cfg.matrix_sea = bool(getattr(args, "matrix_sea", False))
    cfg.write_mode = str(getattr(args, "write_mode", "mean"))
    cfg.readout = str(getattr(args, "readout", "inverse"))
    cfg.readout_reverse = bool(getattr(args, "readout_reverse", False))
    if cfg.affine_state and not cfg.persist_state:
        raise SystemExit("--affine-state 需要 --persist-state（仿射分支只在 persist_state 下启用）")
    if args.chunk_len > 0 and not cfg.persist_state:
        raise SystemExit("--chunk-len 需要 --persist-state")
    if args.d_state:
        cfg.d_state = args.d_state
    if args.slots:
        cfg.slots = args.slots
    items = [json.loads(x) for x in open(os.path.join(RUNS, args.train_file),
                                         encoding="utf-8")]
    data = []
    for it in items:
        p = encode(it["prompt"], stoi) + [2]
        a = encode(it["answer"], stoi) + [2]
        if len(p) + len(a) <= args.max_seq_len:
            data.append((p, a))
    print("train seqs %d | vocab %d | write_hidden %d | d_state %d | steps %d"
          % (len(data), len(toks), cfg.write_hidden, cfg.d_state, args.steps), flush=True)

    torch.manual_seed(args.seed)
    model = SODModel(cfg).cuda()
    model.train()
    if getattr(args, "a_fixed", None) is not None:
        # P0.27：把 a 固定（不训练），绕开 P0.23 的「a 训不上去」
        _lg = math.log(args.a_fixed / (1.0 - args.a_fixed))
        with torch.no_grad():
            for c in model.sea_cells:
                c.a_vec_param().fill_(_lg)
        print("  [p0.27] a 固定为 %.4f（a_logit=%.4f，不参与训练）"
              % (args.a_fixed, _lg), flush=True)
    # ---- P0.21 θ 读出实验：只训读出（或 + 最小解冻项），其余冻结 ----
    if args.train_only != "all":
        for p in model.parameters():
            p.requires_grad_(False)
        n_tr = 0
        if args.train_only == "matrixsea":
            # P0.26：矩阵海把状态换成 ds×ds，写入(W_w/W_k)与读出(wo_r)都要重校准，外加 a_logit。
            # P0.27：若 --a-fixed 则 a 不训练（只训 W_w/W_k/wo_r）。
            for c in model.sea_cells:
                pars = [c.W_w.weight, c.W_k.weight, c.wo_r.weight]
                if getattr(args, "a_fixed", None) is None:
                    pars.insert(0, c.a_vec_param())
                for par in pars:
                    par.requires_grad_(True)
                    n_tr += par.numel()
        elif args.train_only == "rolebind":
            # P0.24：角色绑定改变状态分布 -> 写入(W_w)与读出(wo_r)必须同时重校准，
            # 外加 a_logit。主干 / route_w / alpha / R 仍然冻结。
            for c in model.sea_cells:
                for par in (c.a_vec_param(), c.W_w.weight, c.wo_r.weight):
                    par.requires_grad_(True)
                    n_tr += par.numel()
        elif args.train_only == "a_logit":
            # P0.23：单变量只训覆盖律 a（每 cell 4 槽；旧 ckpt 可能是 log_lambda）
            for c in model.sea_cells:
                par = c.a_vec_param()
                par.requires_grad_(True)
                n_tr += par.numel()
        else:
            for c in model.sea_cells:
                c.wo_r.weight.requires_grad_(True)
                n_tr += c.wo_r.weight.numel()
            if args.train_only == "wo_r_norm":
                model.norm.w.requires_grad_(True)
                n_tr += model.norm.w.numel()
        tot = sum(p.numel() for p in model.parameters())
        print("  [p0.21] train_only=%s -> %d trainable params (%.4f%% of %.2fM) | "
              "causal_write=%s" % (args.train_only, n_tr, 100.0 * n_tr / tot,
                                   tot / 1e6, cfg.causal_write), flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)

    warnings = []
    # ---- 数据打散检查（P0.7 教训）----
    # 训练循环是 data[step % len(data)]：不 shuffle、按文件顺序循环。
    # 若数据按 (a,b) 升序写盘，模型每轮先看完所有 1+x 再看所有 2+x，
    # 会造成以 len(data) 为周期的灾难性遗忘（实测 CE 1.3~4.3 振荡、train 10%）。
    # 训练前显式报前 20 条 a 值，疑似升序时告警。
    def _first_int(prompt):
        digits = []
        for ch in prompt:
            if ch.isdigit():
                digits.append(ch)
            elif digits:
                break
        return int("".join(digits)) if digits else None

    _a_vals = [v for v in (_first_int(it.get("prompt", "")) for it in items)
               if v is not None]
    if len(_a_vals) > 20:
        print("  [shuffle-check] 前 20 条 a 值: %s" % _a_vals[:20], flush=True)
        _desc = sum(1 for i in range(1, len(_a_vals)) if _a_vals[i] < _a_vals[i - 1])
        _head_asc = all(_a_vals[i] >= _a_vals[i - 1] for i in range(1, 20))
        _ratio = _desc / max(1, len(_a_vals) - 1)
        print("  [shuffle-check] a 递减 %d/%d (%.1f%%)"
              % (_desc, len(_a_vals) - 1, 100 * _ratio), flush=True)
        if _desc == 0 or (_head_asc and _ratio < 0.05):
            warnings.append(
                "DATA_NOT_SHUFFLED：前 20 条 a 值疑似升序（递减 %d/%d）。"
                "训练循环不 shuffle，升序数据会造成周期性灾难性遗忘，"
                "请先打散 %s。" % (_desc, len(_a_vals) - 1, args.train_file))
            print("  [shuffle-check] 警告: %s" % warnings[-1], flush=True)
        else:
            print("  [shuffle-check] OK：数据已打散", flush=True)
    if args.queue > 0:
        warnings.append("L_contrast 用的是 B=1 + detached 队列实现（缓存上 %d 条样本的 S0/S8 槽均值），"
                        "不是真正的 batch 内跨样本 pair：梯度只流经当前样本，队列一侧是对称锚点。" % args.queue)

    if args.init:
        blob = torch.load(args.init, map_location="cuda", weights_only=False)
        sd = blob["model"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # P0.20：旧 ckpt 的 log_lambda -> 新参数化 a_logit（逐元素精确映射 a 不变）
        conv = []
        if cfg.a_param == "logit" and cfg.affine_state:
            with torch.no_grad():
                for k, v in sd.items():
                    if not k.endswith(".sea.log_lambda"):
                        continue
                    a_old = torch.exp(-F.softplus(v.float().cuda()))
                    ac = a_old.clamp(1e-6, 1 - 1e-6)
                    a_logit = torch.log(ac / (1 - ac))
                    tgt = k[:-len("log_lambda")] + "a_logit"
                    model.get_parameter(tgt).copy_(a_logit)
                    conv.append({"key": tgt, "a_min": round(float(a_old.min()), 6),
                                 "a_max": round(float(a_old.max()), 6),
                                 "map_max_abs_err": round(float((torch.sigmoid(a_logit) - a_old)
                                                                .abs().max()), 9)})
            missing = [k for k in missing if not k.endswith(".a_logit")]
            unexpected = [k for k in unexpected if not k.endswith(".log_lambda")]
        if conv:
            print("  [p0.20] a 映射 log_lambda->a_logit: %s" % conv, flush=True)
        if missing:
            print("  [init] missing keys: %s" % missing, flush=True)
        if unexpected:
            print("  [init] unexpected keys: %s" % unexpected, flush=True)
        warnings.append("initialised from %s (step %s)" % (os.path.basename(args.init),
                                                          blob.get("step")))
        print("  [init] loaded %s (step %s)" % (os.path.basename(args.init),
                                                blob.get("step")), flush=True)

    # ---- P0.19/P0.20：覆盖律参数的训练前快照（训练后算相对变化 / 梯度饥饿判据）----
    init_state = {}
    state_grad_rows = []
    if cfg.affine_state:
        with torch.no_grad():
            for ci, c in enumerate(model.sea_cells):
                for nm, par in _aff_param_items(c):
                    init_state["cell%d.%s" % (ci, nm)] = par.detach().clone()
        print("  [p0.19] 覆盖律参数快照 %d 个 | a_param=%s state_mode=%s tol=%g iters=%d chunk_len=%d"
              % (len(init_state), cfg.a_param, cfg.state_mode, cfg.state_tol,
                 cfg.max_state_iters, args.chunk_len), flush=True)

    w_s0, w_s8 = args.l_s0, args.l_s8
    if args.ce_only:
        # P0：只留 CE -> 所有辅助项的权重归零，确保 backward 只走 CE
        w_s0 = w_s8 = 0.0
        args.lambda_state = 0.0
        args.lambda_readout = 0.0
        args.lambda_ar = 0.0
        args.lambda_s0 = 0.0
        warnings.append("CE-ONLY (P0): 总损失 = CE，已去掉 L_write/ent/div/"
                        "L_contrast/L_state/L_readout/L_ar")
    s8_strikes = 0
    queue = []          # list of (v0, v8) detached, cell-0 based
    curve, spec_rows, contrast_rows = [], [], []
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    last_lc = (0.0, 0.0, 0)
    grad_probe = {}
    per_step_lc0, per_step_lc8 = [], []
    gn_c, gn_main = [], []
    last_grad = {}

    def push(q):
        if not model.sea_cells:
            return q
        c = model.sea_cells[0]
        st = c._saved.get("states")
        if st is None:
            return q
        entry = (slot_mean_norm(st[0]).detach(), slot_mean_norm(st[-1]).detach())
        q.append(entry)
        while len(q) > args.queue:
            q.pop(0)
        return q

    for step in range(args.steps):
        p, a = data[step % len(data)]
        ids = torch.tensor([p + a], device="cuda")
        labels = torch.tensor([[-100] * len(p) + a], device="cuda")
        if args.answer_tokenwise and cfg.persist_state:
            # P0.25-B 读出对齐：答案 token 各自单独成一个 chunk（T=1、状态逐个传递）。
            # 训练时答案就只能通过 S 读，不能借 chunk 内注意力看到 prompt 原文或别的答案 token
            # —— 与推理端单步解码同口径（协议 A/B）。不改结构、不改 ckpt 格式。
            st = None
            lg = None
            for s0 in range(0, len(p), args.chunk_len):
                lg, st = model(torch.tensor([p[s0:s0 + args.chunk_len]], device="cuda"),
                               None, state_in=st, return_state=True)
            prev = lg[:, -1]
            ce_sum = 0.0
            for tok in a:
                ce_sum = ce_sum + F.cross_entropy(
                    prev, torch.tensor([tok], device="cuda"))
                lg, st = model(torch.tensor([[tok]], device="cuda"), None,
                               state_in=st, return_state=True)
                prev = lg[:, -1]
            loss = ce_sum / max(1, len(a))
        elif cfg.persist_state and args.chunk_len > 0 and ids.shape[1] > args.chunk_len:
            # P0.19：跨 chunk 持续状态。单 chunk（S_prev=0）时 a 不出现在不动点里
            # （S*=W_w·h+α·route），log_lambda 的结构梯度恒为 0；切成连续 chunk 才能训练慢模态。
            parts, st = [], None
            for s0 in range(0, ids.shape[1], args.chunk_len):
                lg, st = model(ids[:, s0:s0 + args.chunk_len], None,
                               state_in=st, return_state=True)
                parts.append(lg)
            logits = torch.cat(parts, dim=1)
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        else:
            loss, _ = model(ids, labels)
        lw, ent, div = model.sea_losses()
        if args.ce_only:
            # P0.26：--ce-only 下 contrast 不进 loss；且它假设状态是 [n,ds]（矩阵海是 [n,ds,ds]），
            # 直接跳过——既省时间，也避免在 5D 状态下崩掉。
            lc0 = lc8 = torch.zeros((), device="cuda")
            npair = 0
        else:
            lc0, lc8, npair = contrast_terms(model, queue, args.tau, args.margin,
                                             band=args.contrast_band,
                                             lower=args.lower, upper=args.upper)
        last_lc = (float(lc0.detach()), float(lc8.detach()), npair)
        per_step_lc0.append(last_lc[0])
        per_step_lc8.append(last_lc[1])
        total = (loss + 0.5 * lw + 0.1 * (ent - cfg.ent_target) ** 2 + cfg.lambda_div * div
                 + w_s0 * lc0 + w_s8 * lc8)
        # P0 实验：只留 CE。清掉所有辅助项（L_write/ent/div/L_contrast），
        # 用来验证「辅助损失压过 CE」的假设。--ce-only 时下面 lambda_* 也必须为 0。
        if args.ce_only:
            total = loss
            # 无 sea 时 sea_losses 返回 float 0.0，要兼容
            def _zero(x):
                return x.detach() * 0 if torch.is_tensor(x) else x
            lw = _zero(lw)
            ent = _zero(ent)
            div = _zero(div)
        # P5d3c5 auxiliary state head: gives the state a gradient that bypasses the gate
        l_state = None
        if args.lambda_state > 0 and any(getattr(c, "w_lm_state", None) is not None
                                         for c in model.sea_cells):
            tgt = labels[0][labels[0] != -100]
            ls = None
            for c in model.sea_cells:
                if getattr(c, "w_lm_state", None) is None:
                    continue
                rs = (c._saved["S"].mean(dim=1) if args.aux_state_src == "s_k"
                      else c._saved["R_state"])                 # [B, ds]
                logits_s = c.w_lm_state(rs)[0]                 # [V]
                term = F.cross_entropy(logits_s.unsqueeze(0).expand(tgt.numel(), -1), tgt)
                ls = term if ls is None else ls + term
            if ls is not None:
                l_state = ls / max(1, len(model.sea_cells))
                total = total + args.lambda_state * l_state
        l_s0 = None
        if args.lambda_s0 > 0 and any(getattr(c, "w_lm_s0", None) is not None
                                      for c in model.sea_cells):
            tgt0 = labels[0][labels[0] != -100]
            ls0 = None
            for c in model.sea_cells:
                if getattr(c, "w_lm_s0", None) is None:
                    continue
                vec0 = c._saved["S0"].mean(dim=1)              # [B, ds] (write output)
                lg0 = c.w_lm_s0(vec0)[0]                       # [V]
                term0 = F.cross_entropy(lg0.unsqueeze(0).expand(tgt0.numel(), -1), tgt0)
                ls0 = term0 if ls0 is None else ls0 + term0
            if ls0 is not None:
                l_s0 = ls0 / max(1, len(model.sea_cells))
                total = total + args.lambda_s0 * l_s0
        # ---- C2: 监督读出方向 (L_readout = 1 - cos(R_pooled, mean answer-token embedding))
        l_readout = None
        cos_readout = None
        if args.lambda_readout > 0:
            ans_ids = labels[0][labels[0] != -100]          # [n_ans]
            # 答案 token 的 embedding 均值（lm_head 与 emb 权重共享 -> 同一组行）
            emb_w = model.lm_head.weight                     # tied with emb.weight
            tgt_emb = emb_w[ans_ids].detach().float().mean(0)   # [d_model]，目标不进梯度
            tgt_emb = tgt_emb / (tgt_emb.norm() + 1e-12)
            lr_terms, cs = [], []
            for c in model.sea_cells:
                Rk = c._saved.get("R")
                if Rk is None:
                    continue
                # R 在答案位置池化：R 已投影回 d_model（wo_r 之后），与 embedding 同空间
                # 注意 ans_ids 是 token id，位置要用序列末尾的 n_ans 个下标
                n_ans = ans_ids.numel()
                pos = torch.arange(Rk.shape[1] - n_ans, Rk.shape[1], device=Rk.device)
                R_pool = Rk[0, pos].float().mean(0)           # [d_model]
                R_hat = R_pool / (R_pool.norm() + 1e-12)
                cosv = (R_hat * tgt_emb).sum()
                cs.append(float(cosv.detach()))
                lr_terms.append(1.0 - cosv)
            if lr_terms:
                l_readout = sum(lr_terms) / len(lr_terms)
                cos_readout = sum(cs) / len(cs)
                total = total + args.lambda_readout * l_readout
        # ---- C1: A_r 弱监督（修语义 bug：不再强制 slot 0）
        # 原实现的 bug：把「答案位置必须选第 0 槽」当监督，命中率必然饱和到 1.0，
        # 既不能反映选槽质量，也把 A_r 往单槽上推。
        # 修正版语义：让答案位置的 A_r 分布【更集中】（低熵），但不指定槽号；
        # 用「答案位置熵」相对「非答案位置熵」的差距做弱监督，保留槽选择的自由度。
        l_ar = None
        ar_hit = None
        if args.lambda_ar > 0:
            n_ans = int((labels[0] != -100).sum())
            ar_terms = []
            ent_ans_all, ent_ctx_all = [], []
            for c in model.sea_cells:
                lg = c._saved.get("A_r_logits")
                if lg is None:
                    continue
                p_ans = torch.softmax(lg[0, -n_ans:, :], dim=-1)      # [n_ans, slots]
                ent_ans = -(p_ans.clamp_min(1e-30).log() * p_ans).sum(-1).mean()
                if lg.shape[1] > n_ans:
                    p_ctx = torch.softmax(lg[0, :-n_ans, :], dim=-1)
                    ent_ctx = -(p_ctx.clamp_min(1e-30).log() * p_ctx).sum(-1).mean()
                else:
                    ent_ctx = ent_ans.detach()
                # 只压答案位置的熵，不动上下文位置；目标上界取均匀熵的一半
                n_slots = lg.shape[-1]
                target_ent = 0.5 * float(np.log(n_slots))
                ar_terms.append(torch.clamp(ent_ans - target_ent, min=0.0))
                ent_ans_all.append(float(ent_ans.detach()))
                ent_ctx_all.append(float(ent_ctx.detach()))
            if ar_terms:
                l_ar = sum(ar_terms) / len(ar_terms)
                ar_hit = float(np.mean(ent_ans_all))     # 现在报的是答案位置熵，不是假命中率
                total = total + args.lambda_ar * l_ar
        if args.contrast_grad_clip > 0 and (w_s0 * lc0 + w_s8 * lc8).requires_grad:
            # P5d3c11b: backprop the task/sea terms normally, then add the contrast gradient
            # with a hard norm cap so a single sample pair cannot wrench the states.
            main = (loss + 0.5 * lw + 0.1 * (ent - cfg.ent_target) ** 2 + cfg.lambda_div * div)
            main.backward(retain_graph=True)
            gcs = torch.autograd.grad(w_s0 * lc0 + w_s8 * lc8, params,
                                      retain_graph=False, allow_unused=True)
            gnorm_c = float(torch.sqrt(sum((g.detach() ** 2).sum() for g in gcs
                                           if g is not None)))
            gnorm_main = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in params
                                              if p.grad is not None)))
            gn_c.append(gnorm_c)
            gn_main.append(gnorm_main)
            scale_c = min(1.0, args.contrast_grad_clip / (gnorm_c + 1e-12))
            for p, g in zip(params, gcs):
                if g is None:
                    continue
                if p.grad is None:
                    p.grad = g * scale_c
                else:
                    p.grad.add_(g, alpha=scale_c)
        else:
            total.backward()
        # ---- P0.19：覆盖律梯度范数（梯度饥饿判据的原料；只读，不参与更新）----
        if cfg.affine_state and args.state_probe_every > 0 and \
                (step == 0 or (step + 1) % args.state_probe_every == 0):
            row = {"step": step + 1}
            for ci, c in enumerate(model.sea_cells):
                for nm, par in _aff_param_items(c):
                    row["cell%d.%s" % (ci, nm)] = (
                        float(par.grad.norm()) if par.grad is not None else 0.0)
            state_grad_rows.append(row)
        if step == 0 and model.sea_cells:
            named = dict(model.named_parameters())
            for k in ("layers.2.sea.wq_t.0.weight", "layers.2.sea.wk_t.0.weight",
                      "layers.2.sea.wq_t.2.weight", "layers.2.sea.wv_t.weight",
                      "layers.2.sea.q_slot", "layers.2.sea.w_bias.weight"):
                g = named[k].grad
                grad_probe[k.split(".sea.")[-1]] = None if g is None else round(float(g.norm()), 6)
        if (step + 1) % args.probe_every == 0:
            gn = {}
            if not model.sea_cells:
                # P0 对照（无海流块）：只记录主干梯度
                last_grad = {"wq_t": None, "wv_t": None}
            else:
                cell = model.sea_cells[0]
                wq = (cell.wq_t[0].weight if isinstance(cell.wq_t, torch.nn.Sequential)
                      else cell.wq_t.weight)
                wv = cell.wv_t_slot if getattr(cell, "wv_t_slot", None) is not None \
                    else cell.wv_t.weight
                gn["wq_t"] = None if wq.grad is None else round(float(wq.grad.norm()), 6)
                gn["wv_t"] = None if wv.grad is None else round(float(wv.grad.norm()), 6)
                last_grad = gn
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if args.queue > 0:
            queue = push(queue)

        if (step + 1) % args.probe_every == 0:
            pr = probe(model, data)
            rec = {"step": step + 1, "ce_train": round(float(loss.detach()), 4),
                   "l_write": round(float(lw.detach()), 4),
                   "l_div": round(float(div.detach()), 4), "ent": round(float(ent.detach()), 4),
                   "L_contrast_S0": round(last_lc[0], 4),
                   "L_contrast_S8": round(last_lc[1], 4),
                   "pairs": last_lc[2], "w_s0": w_s0, "w_s8": w_s8,
                   "l_state": (round(float(l_state.detach()), 4) if l_state is not None
                               else None),
                   "l_s0": (round(float(l_s0.detach()), 4) if l_s0 is not None else None),
                   "l_readout": (round(float(l_readout.detach()), 4)
                                 if l_readout is not None else None),
                   "cos_readout": (round(float(cos_readout), 4)
                                   if cos_readout is not None else None),
                   "l_ar": (round(float(l_ar.detach()), 4) if l_ar is not None else None),
                   "ar_hit": (round(float(ar_hit), 4) if ar_hit is not None else None),
                   "wq_grad": last_grad.get("wq_t"), "wv_grad": last_grad.get("wv_t"),
                   "wq_over_wv": (round(last_grad["wq_t"] / last_grad["wv_t"], 4)
                                  if last_grad.get("wq_t") and last_grad.get("wv_t") else None),
                   "a_vec": ([round(float(x), 6) for x in torch.cat(
                       [c.a_of().detach().reshape(-1) for c in model.sea_cells])]
                             if model.sea_cells else None),
                   "a_max": (round(float(torch.cat([c.a_of().detach().reshape(-1)
                                                    for c in model.sea_cells]).max()), 6)
                             if model.sea_cells else None),
                   "tau_eff": (round(-1.0 / math.log(float(torch.cat(
                       [c.a_of().detach().reshape(-1) for c in model.sea_cells]).max())), 3)
                               if model.sea_cells and 0.0 < float(torch.cat(
                                   [c.a_of().detach().reshape(-1)
                                    for c in model.sea_cells]).max()) < 1.0 else None),
                   "grad_norm_contrast": round(gn_c[-1], 4) if gn_c else None,
                   "grad_norm_main": round(gn_main[-1], 4) if gn_main else None,
                   "elapsed_s": round(time.time() - t0, 1)}
            rec.update(pr)
            curve.append(rec)
            spec_rows.append({"step": step + 1, **{k: pr.get(k) for k in
                              ("sv_top6", "sigma2_over_1", "sigma3_over_1",
                               "sigma2_over_1_min", "rank_mean", "rank_min")}})
            contrast_rows.append({"step": step + 1, "L_contrast_S0": rec["L_contrast_S0"],
                                  "L_contrast_S8": rec["L_contrast_S8"], "pairs": rec["pairs"]})
            print(json.dumps({k: rec.get(k) for k in
                              ("step", "ce_probe", "S0_cos", "rank_mean", "sigma2_over_1",
                               "sigma3_over_1", "S8_slot_cos", "K_rel", "l_write",
                               "L_contrast_S0", "L_contrast_S8", "tok_rank",
                               "logit_tok_std", "A_write_ent_norm", "a_max", "tau_eff",
                               "matrix_rank_mean", "matrix_sigma2_over_1",
                               "matrix_rank1_frac")},
                             ensure_ascii=False), flush=True)
            # S8 rebound guard (spec: if S8 slot cos > 0.85, drop w_s8 to 0.05, then to 0)
            if rec.get("S8_slot_cos", 0.0) > 0.85:
                s8_strikes += 1
                if w_s8 > 0.05:
                    w_s8 = 0.05
                    msg = ("step %d S8 槽间 cos %.4f > 0.85 (回弹) -> w_s8 %.2f -> 0.05"
                           % (step + 1, rec["S8_slot_cos"], args.l_s8))
                    warnings.append(msg)
                    print("  [guard] " + msg, flush=True)
                elif s8_strikes >= 3 and w_s8 > 0.0:
                    w_s8 = 0.0
                    msg = ("step %d S8 槽间 cos %.4f 连续 %d 次 > 0.85 -> 去掉 L_contrast_S8"
                           % (step + 1, rec["S8_slot_cos"], s8_strikes))
                    warnings.append(msg)
                    print("  [guard] " + msg, flush=True)
            else:
                s8_strikes = 0
            if args.save_every:
                torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": step + 1},
                           os.path.join(RUNS, "%s_ckpt_%05d.pt" % (prefix, step + 1)))

    last = curve[-1]
    _no_sea = not model.sea_cells
    pass500 = bool((last.get("rank_mean") or 0) >= 2
                   and (last.get("sigma2_over_1") or 0) > 0.3)
    # oscillation gate (P5d3c11): S8 std over the probe series and the largest consecutive jump
    s8_series = [r.get("S8_slot_cos") for r in curve if r.get("S8_slot_cos") is not None]
    s8_std = float(np.std(s8_series)) if len(s8_series) > 1 else 0.0
    s8_jumps = [abs(s8_series[i + 1] - s8_series[i]) for i in range(len(s8_series) - 1)]
    s8_max_jump = float(max(s8_jumps)) if s8_jumps else 0.0
    osc_ok = bool(s8_std < args.osc_std and s8_max_jump < args.osc_jump)
    final_ok = bool(pass500 and last["S0_cos"] < 0.85 and last["S8_slot_cos"] < 0.70 and osc_ok)
    # gate-fix criteria (P5d3c12 方案2): the sea branch must actually be in the circuit
    gate_fix = {
        "gate_gt": bool(last.get("gate", 0.0) > args.gate_min),
        "R_over_H_gated_gt": bool(last.get("R_over_H_gated", 0.0) > args.rh_min),
        "wq_over_wv_gt": bool((last.get("wq_over_wv") or 0.0) > args.wq_wv_min),
        "wq_gt_abs": bool((last.get("wq_grad") or 0.0) > args.wq_min),
    }
    gate_fix_pass = all(gate_fix.values())
    # ---- C2/C1 五条判据（用户 2026-11-30 定稿；swap / probe 由探针脚本补，这里先出三条可训练的）
    crit5 = {
        "gate_gt": bool(last.get("gate", 0.0) > 0.08),
        "R_over_H_gated_gt": bool(last.get("R_over_H_gated", 0.0) > 0.05),
        "rank_ge_2": bool((last.get("rank_mean") or 0) >= 2),
        "sigma2_over_1_gt_0_3": bool((last.get("sigma2_over_1") or 0) > 0.3),
        "swap_gt_5of10": None,        # 训练后由 v2_c2c1_probe.py 填写
        "probe_cv_ge_0_59": None,     # 同上（基线 0.540 + 0.05）
        "note": "swap / probe 两条在 500 步后由探针脚本补；"
                "其余三条与槽分化两条在此判定",
    }
    train_side_pass = bool(crit5["gate_gt"] and crit5["R_over_H_gated_gt"]
                          and crit5["rank_ge_2"] and crit5["sigma2_over_1_gt_0_3"])
    ok_for_ckpt = (train_side_pass if (args.lambda_readout > 0 or args.lambda_ar > 0)
                   else (gate_fix_pass if args.gate_fix else final_ok))
    ckpt_path = None
    if args.save_ckpt:
        ckpt_path = os.path.join(RUNS, "%s_last.pt" % prefix)
        torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": last["step"]}, ckpt_path)
        if ok_for_ckpt:
            final_ckpt = os.path.join(RUNS, args.final_ckpt or ("ckpt_%s.pt" % prefix))
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__,
                        "step": last["step"], "stage": prefix,
                        "contrast": ("band [%.2f, %.2f]" % (args.lower, args.upper))
                                    if args.contrast_band else "hinge margin %.2f" % args.margin,
                        "gate": {"rank": last["rank_mean"], "sigma2_over_1": last["sigma2_over_1"],
                                 "S0_cos": last["S0_cos"], "S8_slot_cos": last["S8_slot_cos"],
                                 "S8_std": round(s8_std, 4), "S8_max_jump": round(s8_max_jump, 4),
                                 "alpha_r": last.get("alpha_r"), "readout_gate": last.get("gate"),
                                 "R_over_H_gated": last.get("R_over_H_gated"),
                                 "wq_over_wv": last.get("wq_over_wv")},
                        "gate_fix": gate_fix},
                       final_ckpt)
            ckpt_path = final_ckpt
            print("  [gate] saving -> %s" % final_ckpt, flush=True)

    # ---- P0.19：训练前后覆盖律参数变化 + a 分布 + 梯度范数轨迹 ----
    if args.param_delta_out and init_state:
        rec = {"steps": args.steps, "chunk_len": args.chunk_len,
               "state_mode": cfg.state_mode, "state_tol": cfg.state_tol,
               "max_state_iters": cfg.max_state_iters, "lr": args.lr, "seed": args.seed,
               "init_from": args.init, "state_probe_every": args.state_probe_every,
               "state_grad_rows": state_grad_rows, "params": {}, "a_distribution": {}}
        with torch.no_grad():
            for ci, c in enumerate(model.sea_cells):
                for nm, par in _aff_param_items(c):
                    key = "cell%d.%s" % (ci, nm)
                    if key not in init_state:
                        continue
                    cur, ini = par.detach(), init_state[key]
                    rec["params"][key] = {
                        "shape": list(cur.shape),
                        "init_norm": round(float(ini.norm()), 6),
                        "final_norm": round(float(cur.norm()), 6),
                        "abs_delta": round(float((cur - ini).norm()), 6),
                        "rel_delta": round(float((cur - ini).norm() / (ini.norm() + 1e-12)), 6),
                        "max_abs_delta": round(float((cur - ini).abs().max()), 6)}
                a = c.a_of().detach().cpu()
                rec["a_distribution"]["cell%d" % ci] = {
                    "values": [round(float(v), 6) for v in a],
                    "min": round(float(a.min()), 6), "max": round(float(a.max()), 6),
                    "mean": round(float(a.mean()), 6)}
        json.dump(rec, open(os.path.join(RUNS, args.param_delta_out), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print("  [p0.19] param delta -> %s" % args.param_delta_out, flush=True)

    out = {
        "stage": args.tag or ("s%d" % args.steps),
        "steps": args.steps, "vocab": len(toks),
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "params_write_M": round(sum(p.numel() for c in model.sea_cells
                                    for p in list(c.wq_t.parameters()) + list(c.wk_t.parameters())
                                    ) / 1e6, 4),
        "cfg": {"write_hidden": cfg.write_hidden, "d_state": cfg.d_state, "slots": cfg.slots,
                "K": cfg.K, "d_model": cfg.d_model, "n_layers": cfg.n_layers,
                "attn_temp": cfg.attn_temp, "grad_checkpoint": cfg.grad_checkpoint},
        "loss": {"w_l_write": 0.5, "w_ent": 0.1, "w_div": cfg.lambda_div,
                 "w_s0": args.l_s0, "w_s8_final": w_s8, "tau": args.tau, "margin": args.margin,
                 "queue": args.queue, "lr": args.lr, "seed": args.seed,
                 "contrast_mode": "band" if args.contrast_band else "hinge",
                 "band": [args.lower, args.upper] if args.contrast_band else None,
                 "lambda_state": args.lambda_state,
                 "lambda_readout": args.lambda_readout, "lambda_ar": args.lambda_ar},
        "init_from": args.init,
        "curve": curve, "final": last,
        "criteria_5": crit5,
        "train_side_pass": train_side_pass,
        "gate": {"rank_ge_2": bool((last.get("rank_mean") or 0) >= 2),
                 "sigma2_over_1_gt_0_3": bool((last.get("sigma2_over_1") or 0) > 0.3),
                 "S0_cos_lt_0_85": bool((last.get("S0_cos") or 0) < 0.85),
                 "S8_lt_0_70": bool((last.get("S8_slot_cos") or 0) < 0.70),
                 "osc_S8_std": round(s8_std, 4),
                 "osc_S8_max_jump": round(s8_max_jump, 4),
                 "osc_ok": osc_ok},
        "pass_500_criterion": pass500,
        "gate_fix": {"passed": gate_fix_pass, "criteria": gate_fix,
                     "thresholds": {"gate": args.gate_min, "R_over_H_gated": args.rh_min,
                                    "wq_over_wv": args.wq_wv_min, "wq_grad": args.wq_min},
                     "alpha_r_init": args.alpha_r_init, "lambda_state": args.lambda_state,
                     "aux_state_src": args.aux_state_src},
        "final_gate_all": final_ok,
        "grad_norm_step0": grad_probe,
        "contrast_grad_norms": ({"clip": args.contrast_grad_clip,
                                 "contrast": {"mean": round(float(np.mean(gn_c)), 4),
                                              "max": round(float(np.max(gn_c)), 4)},
                                 "main": {"mean": round(float(np.mean(gn_main)), 4),
                                          "max": round(float(np.max(gn_main)), 4)},
                                 "fraction_clipped": round(float(np.mean(
                                     [g > args.contrast_grad_clip for g in gn_c])), 4)}
                                if gn_c else None),
        "warnings": warnings,
        "ckpt": ckpt_path,
        "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "diagnosis": None,
    }
    json.dump(out, open(os.path.join(RUNS, "%s_report.json" % prefix), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump({"stage": out["stage"], "criterion": "per-sample S0 [slots,ds] SVD, rank=#{sv>1%%max}",
               "rows": spec_rows},
              open(os.path.join(RUNS, "%s_spectrum.json" % prefix), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump({"stage": out["stage"], "tau": args.tau, "margin": args.margin,
               "w_s0": args.l_s0, "w_s8": w_s8, "queue": args.queue, "rows": contrast_rows},
              open(os.path.join(RUNS, "%s_contrast.json" % prefix), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # L_contrast mean / variance (per step and per probe), optionally against another stage
    if args.variance_out:
        def vstats(xs):
            return {"n": len(xs), "mean": round(float(np.mean(xs)), 5),
                    "std": round(float(np.std(xs)), 5),
                    "var": round(float(np.var(xs)), 6),
                    "min": round(float(np.min(xs)), 5),
                    "max": round(float(np.max(xs)), 5)}
        per_probe0 = [r["L_contrast_S0"] for r in curve]
        per_probe8 = [r["L_contrast_S8"] for r in curve]
        vap = {"stage": out["stage"], "prefix": prefix,
               "contrast_mode": "band" if args.contrast_band else "hinge",
               "band": [args.lower, args.upper] if args.contrast_band else None,
               "margin": args.margin if not args.contrast_band else None,
               "per_step": {"L_S0": vstats(per_step_lc0), "L_S8": vstats(per_step_lc8)},
               "per_probe": {"L_S0": vstats(per_probe0), "L_S8": vstats(per_probe8)},
               "comparison": None}
        if args.compare_prefix:
            try:
                base = json.load(open(os.path.join(RUNS, "%s_contrast.json" % args.compare_prefix),
                                      encoding="utf-8"))
                b0 = [r["L_contrast_S0"] for r in base["rows"]]
                b8 = [r["L_contrast_S8"] for r in base["rows"]]
                v0, v8 = float(np.var(b0)), float(np.var(b8))
                c0, c8 = float(np.var(per_probe0)), float(np.var(per_probe8))
                vap["comparison"] = {
                    "baseline_prefix": args.compare_prefix,
                    "baseline_per_probe": {"L_S0": vstats(b0), "L_S8": vstats(b8)},
                    "var_ratio_S0": round(c0 / v0, 4) if v0 > 0 else None,
                    "var_ratio_S8": round(c8 / v8, 4) if v8 > 0 else None,
                    "var_reduced_gt_50pct_S0": bool(v0 > 0 and c0 / v0 < 0.5),
                    "var_reduced_gt_50pct_S8": bool(v8 > 0 and c8 / v8 < 0.5),
                }
            except FileNotFoundError:
                vap["comparison"] = {"error": "baseline not found"}
            json.dump(vap, open(args.variance_out, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=2)
            print(json.dumps(vap["comparison"], ensure_ascii=False), flush=True)

    L = ["# P5d3c10 · %s（%d 步）\n" % (out["stage"], args.steps),
         "方案：wq_t/wk_t = %d → %d → %d（GELU，无 LayerNorm），d_state=%d，"
         "token 注意力%s，更新端%s；"
         "L_contrast = %.2f·L_S0 + %.2f·L_S8（%s，queue=%d）\n"
         % (cfg.d_model, cfg.write_hidden, cfg.d_state, cfg.d_state,
            "cosine τ=%.2f" % cfg.attn_temp if cfg.attn_temp > 0 else "裸点积 1/√ds",
            "U 中心化%s" % ("+归一化" if cfg.u_center_norm else "") if cfg.u_center else "原样",
            args.l_s0, w_s8,
            ("软目标区间 [%.2f, %.2f]" % (args.lower, args.upper)) if args.contrast_band
            else ("hinge margin=%.2f, τ=%.2f" % (args.margin, args.tau)),
            args.queue),
         "| step | CE(probe) | S0 cos | rank | σ₂/σ₁ | σ₃/σ₁ | S8 槽间 | K rel | L_write | L_c_S0 | L_c_S8 | A熵/lnT |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in curve:
        def _f(v, fmt="%.4f", none="-"):
            return none if v is None else (fmt % v)
        L.append("| %d | %.3f | %s | %s | %s | %s | %s | %s | %.3f | %.3f | %.3f | %s |"
                 % (r["step"], r["ce_probe"],
                    _f(r.get("S0_cos")), _f(r.get("rank_mean"), "%.1f"),
                    _f(r.get("sigma2_over_1"), "%.3f"), _f(r.get("sigma3_over_1"), "%.3f"),
                    _f(r.get("S8_slot_cos"), "%.3f"), _f(r.get("K_rel"), "%.3f"),
                    r.get("l_write") or 0.0, r.get("L_contrast_S0") or 0.0,
                    r.get("L_contrast_S8") or 0.0,
                    _f(r.get("A_write_ent_norm"), "%.2f")))
    L += ["", "| 判据 | 阈值 | 实测 | 判定 |", "|---|---:|---:|:--|",
          "| rank(S0) | ≥2 | %s | %s |" % (
              "n/a" if last.get("rank_mean") is None else "%.1f" % last["rank_mean"],
              "n/a" if last.get("rank_mean") is None else ("过" if last["rank_mean"] >= 2 else "不过")),
          "| σ₂/σ₁ | >0.3 | %s | %s |" % (
              "n/a" if last.get("sigma2_over_1") is None else "%.3f" % last["sigma2_over_1"],
              "n/a" if last.get("sigma2_over_1") is None else ("过" if last["sigma2_over_1"] > 0.3 else "不过")),
          "| S0 cos（辅助/最终门） | <0.85 | %s | %s |" % (
              "n/a" if last.get("S0_cos") is None else "%.4f" % last["S0_cos"],
              "n/a" if last.get("S0_cos") is None else ("过" if last["S0_cos"] < 0.85 else "不过")),
          "| S8 槽间（辅助/最终门） | <0.70 | %s | %s |" % (
              "n/a" if last.get("S8_slot_cos") is None else "%.4f" % last["S8_slot_cos"],
              "n/a" if last.get("S8_slot_cos") is None else ("过" if last["S8_slot_cos"] < 0.70 else "不过")),
          "| **S8 振荡 std** | <%.2f | %.4f | %s |" % (args.osc_std, s8_std, "过" if s8_std < args.osc_std else "不过"),
          "| **S8 最大跳变** | <%.2f | %.4f | %s |" % (args.osc_jump, s8_max_jump, "过" if s8_max_jump < args.osc_jump else "不过"),
          "", "500 步判据（rank≥2 且 σ₂/σ₁>0.3）：**%s**；最终门全过：**%s**；峰值显存 %.2f GB"
          % ("过" if pass500 else "不过", "过" if final_ok else "不过", out["peak_mem_GB"]), ""]
    if warnings:
        L += ["## warnings", ""] + ["- " + w for w in warnings] + [""]
    L += ["## 写入路径梯度（step 1，证明 L_write/L_contrast 真到 wq_t/wk_t）", "",
          "```", json.dumps(grad_probe, ensure_ascii=False, indent=2), "```", ""]
    open(os.path.join(RUNS, "%s_report.md" % prefix), "w", encoding="utf-8").write("\n".join(L))

    print(json.dumps({"pass500": pass500, "final": final_ok, "gate": out["gate"],
                      "sigma2_over_1": last.get("sigma2_over_1"),
                      "rank": last.get("rank_mean"),
                      "S0_cos": last.get("S0_cos"), "S8": last.get("S8_slot_cos"),
                      "ce_probe": last.get("ce_probe"),
                      "peak_mem_GB": out["peak_mem_GB"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
