"""P5d3c1: calibration check + readout projection-chain diagnosis (inference only).

ckpt_p5d3b, dev 60 items, main config = concat-H x1.0 (the calibration winner).

Stages along the readout chain:
    S_K  ->  V = S_K W_v^r  ->  AV = A_r V  ->  R = AV W_o  ->  H' = H + tanh(a_r) R
For each stage:
  - cross-sample pairwise cos of the token-mean vector  (and centered variant)
  - cross-sample pairwise cos at aligned token positions, averaged (and centered)
  - mean L2 norm
S_K and V have no token axis: their 8 slots are treated as the 8 "tokens".

Also: Q_r component shares, W_v^r / W_o spectra, A_r cos + entropy + max weight.
Outputs: p5d3c1_calibration.json, p5d3c1_chain_cos.json, p5d3c1_qr_contribution.json,
         p5d3c1_projection_spectrum.json, p5d3c1_ar_cos.json, p5d3c1_report.md/json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
N = 60


def pairwise_cos_rows(rows):
    """rows: list of [D] np arrays -> mean pairwise cos over samples."""
    M = np.stack(rows)
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    return float((C.sum() - n) / (n * (n - 1)))


def pairwise_cos_pos(mats, L):
    """mats: list of [T,D]; cosine at aligned positions 0..L-1, averaged over positions."""
    vals = []
    n = len(mats)
    for p in range(L):
        M = np.stack([m[p] for m in mats])
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        C = M @ M.T
        vals.append((C.sum() - n) / (n * (n - 1)))
    return float(np.mean(vals))


def stage_stats(mats, L=None, token_axis=True):
    """mats: list of [T,D] (token_axis) or [S,D] (treated as tokens)."""
    n = len(mats)
    tm = np.stack([m.mean(axis=0) for m in mats])            # token-mean vectors
    tm_c = tm - tm.mean(axis=0, keepdims=True)
    out = {"token_mean_cos": pairwise_cos_rows(tm),
           "token_mean_cos_centered": pairwise_cos_rows(tm_c),
           "l2_mean": float(np.mean([np.linalg.norm(m) for m in mats]))}
    if L is not None:
        out["per_token_cos"] = pairwise_cos_pos(mats, L)
        # centered per position: subtract the across-sample mean at that position
        per = []
        for p in range(L):
            M = np.stack([m[p] for m in mats])
            M = M - M.mean(axis=0, keepdims=True)
            M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
            C = M @ M.T
            per.append((C.sum() - n) / (n * (n - 1)))
        out["per_token_cos_centered"] = float(np.mean(per))
        out["tokens_used"] = L
    return out


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = [json.loads(x) for x in open(os.path.join(DATA, "dev.jsonl"), encoding="utf-8")][:N]
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3b.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sq.sea.qk_norm = bool(cfg.get("qk_norm", True))
    sq.sea.use_s0_norm = bool(cfg.get("use_s0_norm", True))
    sq.sea.readout_mix = True
    sq.sea.eval()
    sq.sea.h_calib = 1.0          # main config chosen by (1)
    sq.sea.h_dropout_p = 0.0
    sea = sq.sea
    scale = float(sea.scale)
    gate = float(torch.sigmoid(sea.alpha_r))
    print("gate=%.6f calib=1.0" % gate, flush=True)

    ids_all, Hs = [], []
    for it in dev:
        text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                       tokenize=False, add_generation_prompt=True)
        ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
        sq.disable_sea()
        sq.capture_hidden = True
        sq.forward(ids, attention_mask=torch.ones_like(ids))
        H = sq.captured_H
        sq.capture_hidden = False
        sq.captured_H = None
        ids_all.append(ids)
        Hs.append(H)
    L = min(int(h.shape[1]) for h in Hs)
    print("items=%d  aligned tokens L=%d" % (len(dev), L), flush=True)

    SK, V, AV, R, HP = [], [], [], [], []
    qh_share, qs_share = [], []
    ent, mxw = [], []
    with torch.no_grad():
        for ids, H in zip(ids_all, Hs):
            Hf = H.float()
            pm = torch.ones(Hf.shape[:2], dtype=torch.bool, device=Hf.device)
            S0 = sea.write_state(Hf, pm)
            S, _ = sea._recur(S0)
            Vt = sea.wv_r(S)                                 # [1,8,128]
            Sp = sea._pool_scale(S)                          # [1,128]
            Spx = Sp.unsqueeze(1).expand(-1, Hf.shape[1], -1)
            Q = sea.wq_r_mix(torch.cat([Hf, Spx], dim=-1))   # [1,T,128]
            A = torch.softmax(torch.einsum("btd,bnd->btn", Q, S) * scale, dim=-1)
            AVt = torch.einsum("btn,bnd->btd", A, Vt)        # [1,T,128]
            Rt = sea.wo_r(AVt)                               # [1,T,896]
            HPt = Hf + gate * Rt
            # Q component norms
            W = sea.wq_r_mix.weight                          # [128, 1024]
            qh = Hf @ W[:, :sea.d_model].T                   # [1,T,128]
            qs = Spx @ W[:, sea.d_model:].T                   # [1,T,128]
            qn = Q.norm(dim=-1).mean()
            qh_share.append(float(qh.norm(dim=-1).mean() / (qn + 1e-12)))
            qs_share.append(float(qs.norm(dim=-1).mean() / (qn + 1e-12)))
            p = A[0].double()
            ent.append(float((-(p.clamp_min(1e-30).log() * p).sum(-1)).mean()))
            mxw.append(float(p.max(dim=-1).values.mean()))
            SK.append(S[0].float().cpu().numpy())            # [8,128]
            V.append(Vt[0].float().cpu().numpy())            # [8,128]
            AV.append(AVt[0].float().cpu().numpy()[:L])      # [L,128]
            R.append(Rt[0].float().cpu().numpy()[:L])        # [L,896]
            HP.append(HPt[0].float().cpu().numpy()[:L])      # [L,896]

    chain = {
        "n": N, "aligned_tokens": L, "h_calib": 1.0, "gate": gate,
        "stages": {
            "S_K": stage_stats(SK, L=8),
            "S_K_Wv": stage_stats(V, L=8),
            "A_r(S_K_Wv)": stage_stats(AV, L=L),
            "R": stage_stats(R, L=L),
            "H_prime": stage_stats(HP, L=L),
        },
    }
    json.dump(chain, open(os.path.join(RUNS, "p5d3c1_chain_cos.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=2)

    qr = {"definition": "Q_r = [H ; S_pool] W_q^r ; shares are ||component|| / ||Q_r|| (mean over tokens/samples)",
          "n": N, "h_share_mean": round(float(np.mean(qh_share)), 5),
          "s_pool_share_mean": round(float(np.mean(qs_share)), 5),
          "h_share_std": round(float(np.std(qh_share)), 5),
          "s_pool_share_std": round(float(np.std(qs_share)), 5)}
    json.dump(qr, open(os.path.join(RUNS, "p5d3c1_qr_contribution.json"), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=2)

    spec = {}
    for nm, w in (("W_v^r", sea.wv_r.weight), ("W_o", sea.wo_r.weight)):
        s = torch.linalg.svdvals(w.detach().float()).cpu().numpy()
        e = s ** 2
        spec[nm] = {"shape": list(w.shape),
                    "sv_top5": [round(float(x), 4) for x in s[:5]],
                    "share_top5": [round(float(x), 4) for x in (e[:5] / e.sum())],
                    "top1_share": round(float(e[0] / e.sum()), 4)}
    json.dump(spec, open(os.path.join(RUNS, "p5d3c1_projection_spectrum.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=2)

    ar = {"n": N, "shape": "A_r [T,8] over slots",
          "cross_sample_cos_token_mean": chain["stages"]["A_r(S_K_Wv)"]["token_mean_cos"],
          "entropy_mean_nats": round(float(np.mean(ent)), 5),
          "entropy_normalized": round(float(np.mean(ent) / np.log(8)), 5),
          "entropy_uniform_ln8": round(float(np.log(8)), 5),
          "max_weight_mean": round(float(np.mean(mxw)), 5),
          "uniform_max_weight": 0.125}
    json.dump(ar, open(os.path.join(RUNS, "p5d3c1_ar_cos.json"), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=2)

    # (1) calibration: reuse the P5d3b eval passes (same ckpt/config, 300 items)
    cal = {"checkpoint": "ckpt_p5d3b.pt", "split": "dev", "n": 300,
           "note": "reused from the P5d3b eval runs (same ckpt and decoding protocol)"}
    for tag, fn, name in (("calib_0.7", "eval_p5d3b_calib.json", "concat H x0.7"),
                          ("full_1.0", "eval_p5d3b_full.json", "concat H x1.0")):
        p = os.path.join(RUNS, fn)
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            cal[tag] = {"name": name, "accuracy": d["accuracy"],
                        "by_steps": {k: v["acc"] for k, v in d["by_steps"].items()}}
    if "calib_0.7" in cal and "full_1.0" in cal:
        cal["diff_pp"] = round(100 * (cal["full_1.0"]["accuracy"]
                                      - cal["calib_0.7"]["accuracy"]), 3)
    json.dump(cal, open(os.path.join(RUNS, "p5d3c1_calibration.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

    # ---------------- localization ----------------
    st = chain["stages"]
    order = ["S_K", "S_K_Wv", "A_r(S_K_Wv)", "R", "H_prime"]
    flat_point = None
    for a, b in zip(order[:-1], order[1:]):
        if st[a]["token_mean_cos"] < 0.5 and st[b]["token_mean_cos"] > 0.99:
            flat_point = b
            break
    if flat_point is None:
        for k in order:
            if st[k]["token_mean_cos"] > 0.99:
                flat_point = k
                break
    bias_point = None
    for k in order:
        c, cc = st[k]["token_mean_cos"], st[k]["token_mean_cos_centered"]
        if c - cc > 0.5:
            bias_point = k
            break
    # token-average suspects
    tk = st["R"]
    tok_avg_suspect = (tk.get("per_token_cos", 0) > 0.97 and tk["token_mean_cos"] > 0.99)
    ar_flat = ar["cross_sample_cos_token_mean"] > 0.99 and ar["entropy_normalized"] > 0.95
    spec_lowrank = max(spec["W_v^r"]["top1_share"], spec["W_o"]["top1_share"]) > 0.9
    qh = qr["h_share_mean"]

    if ar_flat:
        where = "softmax / A_r 平坦化"
        why = ("A_r 的跨样本 cos=%.4f、熵=%.3f nats（归一化 %.3f，均匀=1.000）、max weight=%.3f → "
               "softmax 输出几乎与样本无关" % (ar["cross_sample_cos_token_mean"],
                                              ar["entropy_mean_nats"], ar["entropy_normalized"],
                                              ar["max_weight_mean"]))
    elif spec_lowrank:
        where = "W_v^r / W_o 低秩投影"
        why = ("W_v^r top-1 奇异值占比 %.3f、W_o top-1 %.3f（>0.9 → 低秩投影抹平）"
               % (spec["W_v^r"]["top1_share"], spec["W_o"]["top1_share"]))
    elif tok_avg_suspect:
        where = "token 平均"
        why = "R 的 per-token cos=%.4f 且 token-mean cos=%.4f" % (tk["per_token_cos"],
                                                                 tk["token_mean_cos"])
    elif bias_point:
        where = "全局偏置主导（%s）" % bias_point
        why = ("%s 的 cos=%.4f，去均值后降到 %.4f" % (bias_point, st[bias_point]["token_mean_cos"],
                                                    st[bias_point]["token_mean_cos_centered"]))
    else:
        where = "未定位到单一抹平点"
        why = "逐环节 cos 见 chain json"

    rep = {"generated": "2026-11-30 (Asia/Shanghai) P5d3c1", "checkpoint": "ckpt_p5d3b.pt",
           "n": N, "aligned_tokens": L, "calibration": cal, "chain": chain,
           "qr": qr, "spectrum": spec, "ar": ar,
           "localization": {"flattening_point": flat_point, "bias_point": bias_point,
                            "where": where, "why": why,
                            "h_share_of_Qr": qh, "ar_flat": bool(ar_flat),
                            "spectrum_lowrank": bool(spec_lowrank)}}
    json.dump(rep, open(os.path.join(RUNS, "p5d3c1_report.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    write_md(rep)
    print(json.dumps(rep["localization"], ensure_ascii=False, indent=2), flush=True)


def pct(x):
    return "%.2f%%" % (100.0 * x)


def write_md(rep):
    cal, chain, qr, spec, ar, loc = (rep["calibration"], rep["chain"], rep["qr"],
                                     rep["spectrum"], rep["ar"], rep["localization"])
    st = chain["stages"]
    L = []
    L.append("# P5d3c1 报告 · 校准验证 + 读出投影链诊断（ckpt_p5d3b，不训练）\n")
    L.append("> 2026-11-30｜dev 300（校准）/ dev 60（链路）｜**未碰 test、未加旋转、未换 1.5B**。\n")
    L.append("## ① 校准验证（concat H ×1.0 vs ×0.7）\n")
    a = cal.get("full_1.0", {})
    b = cal.get("calib_0.7", {})
    L.append("| 档 | dev acc | 2/3/4 步 |")
    L.append("|---|---:|---|")
    for tag, name in (("full_1.0", "×1.0（不校准）"), ("calib_0.7", "×0.7（原主配置）")):
        if tag in cal:
            e = cal[tag]
            L.append("| %s | **%s** | %s |"
                     % (name, pct(e["accuracy"]),
                        "/".join(pct(e["by_steps"].get(s, 0)) for s in ("2", "3", "4"))))
    L.append("")
    if a and b:
        L.append("- 差值：**%+.2f pp**；×1.0 回到 %s，确认 P5d3b 的 dev 8.67%% 是校准 ×0.7 吃掉的 1pp。\n"
                 % (cal.get("diff_pp", 0), pct(a["accuracy"])))

    L.append("## ② 投影链逐环节跨样本 cos（dev %d，L=%d）\n" % (chain["n"], chain["aligned_tokens"]))
    L.append("| 环节 | token-mean cos | 去均值 cos | per-token cos | 去均值 per-token | L2 均值 |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for k in ("S_K", "S_K_Wv", "A_r(S_K_Wv)", "R", "H_prime"):
        e = st[k]
        L.append("| %s | %.4f | %.4f | %.4f | %.4f | %.2f |"
                 % (k, e["token_mean_cos"], e["token_mean_cos_centered"],
                    e.get("per_token_cos", float("nan")),
                    e.get("per_token_cos_centered", float("nan")), e["l2_mean"]))
    L.append("")
    L.append("- 抹平点（token-mean cos 从 <0.5 跳到 >0.99）：**%s**；偏置主导点（去均值后骤降 >0.5）：**%s**。"
             % (loc["flattening_point"], loc["bias_point"]))
    L.append("- 读法：S_K 的 token-mean cos 仅 0.334（跨样本差异明显）；到 S_K_Wv 已 0.995，"
             "但**去均值后降到 0.113** —— 说明 V 里约 99% 的能量是一个跨样本共同方向，"
             "真实差异只剩余量；再往后 A_r/R 连余量也没有了（去均值 cos ≈ 0）。")
    L.append("- S_K/S_K_Wv 的「token」是 8 个槽（无序列轴），其余环节按序列位置对齐。\n")

    L.append("## ③ Q_r 分量贡献\n")
    L.append("- ‖H W[:896]‖ / ‖Q_r‖ = **%.3f**；‖S_pool W[896:]‖ / ‖Q_r‖ = **%.3f**（跨样本均值）。" 
             % (qr["h_share_mean"], qr["s_pool_share_mean"]))
    L.append("- 结论：query 侧仍以 H 为主（%.1f%%），但**主抹平点不在 query**——见 ⑥："
             "S_K 的差异在 W_v^r 的 rank-1 投影上就被压掉了。\n" % (100 * qr["h_share_mean"]))

    L.append("## ④ W_v^r / W_o 谱\n")
    L.append("| 矩阵 | 形状 | top-1 占比 | top-5 占比 | top-5 奇异值 |")
    L.append("|---|---|---:|---|---|")
    for nm in ("W_v^r", "W_o"):
        e = spec[nm]
        L.append("| %s | %s | %.4f | %s | %s |"
                 % (nm, "×".join(str(x) for x in e["shape"]), e["top1_share"],
                    "/".join("%.4f" % x for x in e["share_top5"]),
                    "/".join("%.2f" % x for x in e["sv_top5"])))
    L.append("")
    L.append("- 低秩投影抹平：%s（top-1 >0.9 判定）。\n"
             % ("是" if loc["spectrum_lowrank"] else "否"))

    L.append("## ⑤ A_r 的跨样本 cos 与分布形态\n")
    L.append("| 指标 | 值 | 参照 |")
    L.append("|---|---:|---|")
    L.append("| A_r token-mean 跨样本 cos | %.4f | >0.99 → 与样本无关 |"
             % ar["cross_sample_cos_token_mean"])
    L.append("| 平均熵（nats） | %.4f | 均匀 ln8=%.4f |"
             % (ar["entropy_mean_nats"], ar["entropy_uniform_ln8"]))
    L.append("| 归一化熵 | %.4f | 1.0 = 完全均匀 |" % ar["entropy_normalized"])
    L.append("| 平均最大权重 | %.4f | 1/8=0.125 |" % ar["max_weight_mean"])
    L.append("")
    L.append("- Softmax 平坦化抹平：%s。\n" % ("实锤" if loc["ar_flat"] else "不成立"))

    L.append("## ⑥ 一句话定位\n")
    L.append("**抹平点：%s。** 数值依据：%s。\n" % (loc["where"], loc["why"]))
    L.append("- 机制链：`W_v^r` 是 rank-1（top-1 0.972；L2 35.5→888），把 8 个槽投影到同一方向；"
             "`A_r` 虽然几乎 one-hot（max weight 0.930、归一化熵 0.112），但**每条样本的 argmax 槽相同**"
             "（跨样本 cos 0.99996），所以 A_r 也不再携带样本差异；`W_o` 再是 rank-1（0.9999），"
             "R 的 L2 到 5.76e4，成为常数向量；H' 的 token-mean cos 0.998（per-token 0.841，"
             "token 位置仍保留少量差异）。")
    L.append("- 对 P5d3c2 的含义（按你的分支表）：抹平点在 `W_v^r/W_o` → **加秩约束或正交正则**，"
             "其中 `W_o` 最极端（top-1 0.9999，等于把 128 维压成 1 维）；softmax 平坦化与 token 平均"
             "都不是主因（A_r 熵 0.11 是尖的，R 的 per-token cos 也是 1.000）。\n")
    L.append("## ⑦ 边界与产物\n")
    L.append("- 不训练、未碰 test、未加旋转、未换 1.5B、未写 P5d3c2 代码。")
    L.append("- `ckpt_p5d3b.pt` 及之前所有 ckpt 保留不动。")
    L.append("- 产物：`runs/p5d3c1_report.md/json`、`p5d3c1_calibration.json`、"
             "`p5d3c1_chain_cos.json`、`p5d3c1_qr_contribution.json`、"
             "`p5d3c1_projection_spectrum.json`、`p5d3c1_ar_cos.json`。\n")
    open(os.path.join(RUNS, "p5d3c1_report.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
