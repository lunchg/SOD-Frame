"""P0.56 FFN 替换可行性：四条零训练探针（A 低秩曲线 / B 激活稀疏 / C 外置表替代率 / D 常数折叠）。

ckpt: v2_p0_15_insert_sup_last.pt（step 100000，ffn 为 fc1(1536x384)/fc2(384x1536)，**均无 bias**，GELU）
数据：v2_p0_23_train.jsonl 前 200 条（dev）

产物：
  runs/v2_p0_56_lowrank_curve.json
  runs/v2_p0_56_ffn_sparsity.json
  runs/v2_p0_56_table_substitute.json
  runs/v2_p0_56_constant_fold.json
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys

import torch
import torch.nn.functional as F

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402
import v2_p0_15_eval as E   # noqa: E402
import sod_layer as SL      # noqa: E402

CKPT = os.path.join(RUNS, "v2_p0_15_insert_sup_last.pt")
DATA = os.path.join(RUNS, "v2_p0_23_train.jsonl")
N_ROWS = 200
R_LIST = [24, 48, 96, 192, 288]
D = 384
KS = [1, 2, 4, 8]


def load_rows(n=N_ROWS):
    rows = []
    for line in open(DATA, encoding="utf-8"):
        rows.append(json.loads(line))
        if len(rows) >= n:
            break
    return rows


# ---------------------------------------------------------------- A
def probe_a(blob):
    sd = blob["model"]
    out = {"ckpt": os.path.basename(CKPT), "d": D, "r_list": R_LIST,
           "per_layer": {}, "summary": {}}
    agg = {r: {"energy": [], "relerr": []} for r in R_LIST}
    for k in sorted(sd):
        if ".ffn.fc" not in k or not k.endswith(".weight"):
            continue
        W = sd[k].float()
        sv = torch.linalg.svdvals(W)
        tot = float((sv ** 2).sum())
        rec = {}
        for r in R_LIST:
            e = float((sv[:r] ** 2).sum()) / max(tot, 1e-30)
            rec[str(r)] = {"energy": round(e, 4),
                           "relerr": round(math.sqrt(max(0.0, 1.0 - e)), 4)}
            agg[r]["energy"].append(e)
            agg[r]["relerr"].append(math.sqrt(max(0.0, 1.0 - e)))
        out["per_layer"][k] = {"sv_top6": [round(float(x), 3) for x in sv[:6]],
                               "rank_1e-3": int((sv / sv[0] > 1e-3).sum()),
                               "r": rec}
    for r in R_LIST:
        out["summary"][str(r)] = {
            "energy_mean": round(statistics.mean(agg[r]["energy"]), 4),
            "energy_min": round(min(agg[r]["energy"]), 4),
            "relerr_mean": round(statistics.mean(agg[r]["relerr"]), 4)}
    # 「能量保留 ≥90% 需要的最小 r」
    need = None
    for r in R_LIST:
        if out["summary"][str(r)]["energy_mean"] >= 0.90:
            need = r
            break
    out["min_r_for_90pct"] = need
    fc1 = [k for k in out["per_layer"] if "fc1" in k]
    fc2 = [k for k in out["per_layer"] if "fc2" in k]
    out["note"] = ("fc1 的秩上限 %d、fc2 的秩上限 %d，所以 r≥384/1536 才可能 100%%"
                   % (min(D, 1536), min(1536, D)))
    return out


# ---------------------------------------------------------------- B
def probe_b(model, ids_list):
    """每 token：fc1 激活里「对输出贡献 >1%」的单元数。贡献 = |a_i| * ‖fc2[:, i]‖。"""
    stats = {}
    handles = []
    for li, layer in enumerate(model.layers):
        if getattr(layer, "ffn", None) is None:
            continue
        col = layer.ffn.fc2.weight.detach().float().norm(dim=0)   # [1536]
        acc = {"counts": [], "n": 0}

        def make_hook(acc_, col_):
            def hook(mod, inp, out):
                a = F.gelu(out.detach().float())     # fc1 的输出 → 再过 GELU = 激活
                if a.dim() == 3:
                    a = a.reshape(-1, a.shape[-1])
                c = a.abs() * col_.unsqueeze(0)
                s = c / (c.sum(dim=-1, keepdim=True) + 1e-12)
                acc_["counts"].extend((s > 0.01).sum(dim=-1).tolist())
                # 达 90% 累计贡献需要多少个单元（真正判「条件 FFN 是否成立」的指标）
                ss, _ = torch.sort(s, dim=-1, descending=True)
                cum = torch.cumsum(ss, dim=-1)
                need90 = (cum < 0.90).sum(dim=-1) + 1
                acc_["need90"].extend(need90.tolist())
                acc_["top1"].extend(ss[:, 0].tolist())
                acc_["top10cum"].extend(cum[:, min(9, cum.shape[-1] - 1)].tolist())
            return hook

        acc["need90"] = []
        acc["top1"] = []
        acc["top10cum"] = []

        handles.append(layer.ffn.fc1.register_forward_hook(make_hook(acc, col)))
        stats["layers.%d" % li] = acc
    with torch.no_grad():
        for ids in ids_list:
            model(ids)
    for h in handles:
        h.remove()
    out = {"ckpt": os.path.basename(CKPT), "n_tokens": {}, "per_layer": {},
           "unit_count": 1536, "threshold_share": 0.01}
    for k, acc in stats.items():
        cs = acc["counts"]
        if not cs:
            continue
        out["per_layer"][k] = {
            "n_tokens": len(cs),
            "median_units": int(statistics.median(cs)),
            "median_frac": round(statistics.median(cs) / 1536.0, 4),
            "p90_units": int(sorted(cs)[int(0.9 * (len(cs) - 1))]),
            "max_units": int(max(cs)),
            "max_frac": round(max(cs) / 1536.0, 4),
            "need90_median": int(statistics.median(acc["need90"])),
            "need90_p90": int(sorted(acc["need90"])[int(0.9 * (len(acc["need90"]) - 1))]),
            "top1_share_median": round(statistics.median(acc["top1"]), 5),
            "top10_cum_median": round(statistics.median(acc["top10cum"]), 4)}
        out["n_tokens"][k] = len(cs)
    meds = [v["median_frac"] for v in out["per_layer"].values()]
    out["median_frac_overall"] = round(statistics.mean(meds), 4) if meds else None
    need90 = [v["need90_median"] for v in out["per_layer"].values()]
    top1 = [v["top1_share_median"] for v in out["per_layer"].values()]
    out["need90_median_overall"] = int(statistics.mean(need90)) if need90 else None
    out["top1_share_overall"] = round(statistics.mean(top1), 5) if top1 else None
    out["criterion"] = {
        "conditional_ffn_ok_if_median_frac_le": 0.10,
        "not_ok_if_median_frac_gt": 0.30,
        "note": ("median_frac = 「贡献 >1% 的单元数 / 1536」。注意 0 表示**没有单元 dominate**（激活很密），"
                 "不是稀疏；真正的判别指标是 need90（达 90% 累计贡献所需单元数）与 top1_share。"),
        "pass_as_strictly_specified": bool(out["median_frac_overall"] is not None
                                           and out["median_frac_overall"] <= 0.10),
        "conditional_ffn_really_holds": bool(out["need90_median_overall"] is not None
                                             and out["need90_median_overall"] <= 154)}
    out["caveat"] = "条件 FFN 只省 FLOPs、不省参数 → 即使成立也不能解决参数约束"
    return out


# ---------------------------------------------------------------- C
def probe_c(model, rows, ids_by_row, c_rows=24):
    """fc1 换成 top-k 行查表，再乘 fc2：报输出余弦与下游 exact。"""
    orig_forward = SL.FFN.forward
    ids_by_row = ids_by_row[:c_rows]
    res = {"ckpt": os.path.basename(CKPT), "ks": KS, "cosine": {}, "downstream": {},
           "n_rows_for_cosine": c_rows}

    # 参考输出：原 FFN 输出（逐层逐 token 收集范数与向量）
    def collect_outputs(k):
        outs = []

        def make_hook():
            def hook(mod, inp, out):
                outs.append(out.detach().float())
            return hook

        handles = [l.ffn.register_forward_hook(make_hook()) for l in model.layers
                   if getattr(l, "ffn", None) is not None]
        if k is not None:
            def patched(self, x):
                a = F.gelu(self.fc1(x))
                th = a.topk(min(k, a.shape[-1]), dim=-1).values[..., -1:]
                a = torch.where(a >= th, a, torch.zeros_like(a))
                return self.fc2(a)
            SL.FFN.forward = patched
        with torch.no_grad():
            for ids in ids_by_row:
                model(ids)
        for h in handles:
            h.remove()
        SL.FFN.forward = orig_forward
        return outs

    base = collect_outputs(None)
    for k in KS:
        approx = collect_outputs(k)
        cs = []
        for b, a in zip(base, approx):
            if b.shape != a.shape:
                continue
            bb = b.reshape(-1, b.shape[-1])
            aa = a.reshape(-1, a.shape[-1])
            denom = (bb.norm(dim=-1) * aa.norm(dim=-1)) + 1e-12
            c = (bb * aa).sum(-1) / denom
            cs.extend(c.tolist())
        res["cosine"]["k=%d" % k] = {"mean": round(statistics.mean(cs), 4),
                                     "p10": round(sorted(cs)[int(0.1 * (len(cs) - 1))], 4),
                                     "min": round(min(cs), 4), "n": len(cs)}
        print("  C k=%d cosine mean=%.4f" % (k, statistics.mean(cs)), flush=True)

    # 下游 exact：L1 加法 20 对（top-k 生效时）
    rng_pairs = [(a, b) for a in range(1, 51) for b in range(1, 51) if a > b][:20]
    for tag, k in (("orig", None), ("k=1", 1), ("k=2", 2), ("k=4", 4), ("k=8", 8)):
        if k is not None:
            def patched(self, x, _k=k):
                a = F.gelu(self.fc1(x))
                th = a.topk(min(_k, a.shape[-1]), dim=-1).values[..., -1:]
                a = torch.where(a >= th, a, torch.zeros_like(a))
                return self.fc2(a)
            SL.FFN.forward = patched
        eng = V.Eng(model)
        r = E.eval_arith(eng, rng_pairs, "add", "V0")
        res["downstream"][tag] = {"n": r["n"], "exact": r["rate"]}
        SL.FFN.forward = orig_forward
        print("  C downstream %-5s exact=%.3f" % (tag, r["rate"]), flush=True)

    k4 = res["cosine"]["k=4"]["mean"]
    k8 = res["cosine"]["k=8"]["mean"]
    if k4 >= 0.95:
        verdict = "TABLE_USABLE"
    elif k4 < 0.80:
        verdict = "TABLE_CANNOT_SUBSTITUTE" if k8 < 0.80 else "TABLE_MARGINAL"
    else:
        verdict = "TABLE_PARTIAL"
    res["verdict"] = verdict
    res["criterion"] = {"usable_if_k4_ge": 0.95, "dead_if_k4_lt": 0.80,
                        "k4_cosine": round(k4, 4), "k8_cosine": round(k8, 4)}
    return res


# ---------------------------------------------------------------- D
def probe_d(model, ids_by_row, d_rows=40):
    out = {"ckpt": os.path.basename(CKPT), "per_layer": {}, "n_rows": d_rows}
    ids_by_row = ids_by_row[:d_rows]
    for li, layer in enumerate(model.layers):
        if getattr(layer, "ffn", None) is None:
            continue
        ffn = layer.ffn
        b1 = getattr(ffn.fc1, "bias", None)
        has_bias = b1 is not None
        # 按原式：y0 = fc2(act(bias_fc1))；无 bias 时 act(0)=0 → y0=0
        with torch.no_grad():
            x0 = torch.zeros(1, 1, ffn.fc1.in_features, device=V.DEV)
            y0 = ffn(x0)[0, 0].float()
            n0 = float(y0.norm())
        outs = []

        def make_hook():
            def hook(mod, inp, outp):
                outs.append(outp.detach().float())
            return hook

        h = ffn.register_forward_hook(make_hook())
        with torch.no_grad():
            for ids in ids_by_row:
                model(ids)
        h.remove()
        norms, means = [], []
        for o in outs:
            oo = o.reshape(-1, o.shape[-1])
            norms.extend(oo.norm(dim=-1).tolist())
            means.append(oo.mean(dim=0))
        mean_norm = statistics.mean(norms) if norms else 0.0
        mean_vec = torch.stack(means).mean(dim=0) if means else torch.zeros(1)
        out["per_layer"]["layers.%d" % li] = {
            "has_bias": has_bias,
            "y0_norm": round(n0, 6),
            "mean_y_norm": round(mean_norm, 4),
            "ratio_spec": round(n0 / max(mean_norm, 1e-12), 6),
            "ratio_empirical_const": round(float(mean_vec.norm()) / max(mean_norm, 1e-12), 4)}
    ratios = [v["ratio_spec"] for v in out["per_layer"].values()]
    emps = [v["ratio_empirical_const"] for v in out["per_layer"].values()]
    out["ratio_spec_mean"] = round(statistics.mean(ratios), 6) if ratios else None
    out["ratio_empirical_mean"] = round(statistics.mean(emps), 4) if emps else None
    out["note"] = ("本仓库 FFN 无 bias（nn.Linear(bias=False)）→ y0 = fc2(gelu(0)) = 0，"
                   "按原式比例恒为 0：没有可折叠的常数参数。"
                   "empirical_const 是「输出均值占平均输出的比例」，代表实践中可省的部分（无需参数）")
    out["criterion"] = {"fold_if_gt": 0.20,
                        "pass_by_spec": bool((out["ratio_spec_mean"] or 0) > 0.20),
                        "pass_by_empirical": bool((out["ratio_empirical_mean"] or 0) > 0.20)}
    return out


def main():
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    a = probe_a(blob)
    json.dump(a, open(os.path.join(RUNS, "v2_p0_56_lowrank_curve.json"), "w",
                      encoding="utf-8"), ensure_ascii=False, indent=2)
    print("A: min_r_for_90pct =", a["min_r_for_90pct"],
          "| energy@r288 =", a["summary"]["288"]["energy_mean"])

    model, cfg, step, miss, unexp = V.build(CKPT)
    rows = load_rows()
    ids_by_row = [torch.tensor([V.encode(r["prompt"], V.STOI) + [2]], device=V.DEV)
                  for r in rows]

    b = probe_b(model, ids_by_row)
    json.dump(b, open(os.path.join(RUNS, "v2_p0_56_ffn_sparsity.json"), "w",
                      encoding="utf-8"), ensure_ascii=False, indent=2)
    print("B: median_frac =", b["median_frac_overall"], "pass =", b["criterion"]["pass"])

    c = probe_c(model, rows, ids_by_row)
    json.dump(c, open(os.path.join(RUNS, "v2_p0_56_table_substitute.json"), "w",
                      encoding="utf-8"), ensure_ascii=False, indent=2)
    print("C:", c["verdict"], c["criterion"])

    d = probe_d(model, ids_by_row)
    json.dump(d, open(os.path.join(RUNS, "v2_p0_56_constant_fold.json"), "w",
                      encoding="utf-8"), ensure_ascii=False, indent=2)
    print("D: ratio_spec =", d["ratio_spec_mean"], "| empirical =", d["ratio_empirical_mean"])


if __name__ == "__main__":
    main()
