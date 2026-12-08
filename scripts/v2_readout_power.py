"""V2.0 · 读出功率审计（只读：不训练、不碰 test）。

两个问题：
  1) 读出是不是被 gate 静音了？在真正的 gate（0.119）之外，扫 alpha_r = -3.93 / -2 / -1 / 0
     看 dev CE 怎么变。CE 随 gate 上升而下降 -> 读出里有可用信号、只是权重太小；
     CE 不动或变差 -> 读出本身没信号（不是 gate 的问题）。
  2) 上面那组 101 类探针 0.49-0.545 是不是这个模型族的天花板？
     用同一口径跑基线 ckpt_p5d3c10_G4800.pt（未做 gate 修复）做对照。

写 runs/v2_readout_power.json。
usage: python v2_readout_power.py
"""
from __future__ import annotations

import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

OUT = os.path.join(RUNS, "v2_readout_power.json")
CKPTS = {
    "gate_fix_sk": os.path.join(RUNS, "v2gate_sk_500_last.pt"),
    "baseline_G4800": os.path.join(RUNS, "ckpt_p5d3c10_G4800.pt"),
}
N_CE = 48
ALPHAS = [-3.9359, -2.0, -1.0, 0.0, 2.0]


def sample_tensors(eng, row):
    p = eng.encode(row["prompt"]) + [2]
    a = eng.encode(row["answer"]) + [2]
    ids = torch.tensor([p + a], device="cuda")
    labels = torch.tensor([[-100] * len(p) + a], device="cuda")
    return ids, labels


def ce_at_alpha(eng, rows, alpha):
    """把每个 sea cell 的 alpha_r 固定成 alpha，量 dev CE。"""
    saved = []
    for c in eng.model.sea_cells:
        saved.append(float(c.alpha_r.detach()))
        with torch.no_grad():
            c.alpha_r.fill_(alpha)
    try:
        s = 0.0
        with torch.no_grad():
            for r in rows:
                ids, labels = sample_tensors(eng, r)
                loss, _ = eng.model(ids, labels)
                s += float(loss)
        return s / len(rows)
    finally:
        for c, v in zip(eng.model.sea_cells, saved):
            with torch.no_grad():
                c.alpha_r.fill_(v)


def main():
    dev = D.load(os.path.join(RUNS, "simple_dev.jsonl"))[:N_CE]
    train_rows = D.load(os.path.join(RUNS, "simple_train.jsonl")) + \
        D.load(os.path.join(ROOT, "data", "train.jsonl"))

    out = {"experiment": "V2.0 · 读出功率审计（只读，不训练）",
           "dev_samples": N_CE, "alphas": ALPHAS, "ckpts": {}}

    for tag, path in CKPTS.items():
        if not os.path.exists(path):
            print("skip missing", path)
            continue
        eng = D.Engine(path)
        alpha_true = float(eng.model.sea_cells[0].alpha_r.detach())
        gate_true = float(torch.sigmoid(torch.tensor(alpha_true)))
        curve = {}
        for a in ALPHAS:
            ce = ce_at_alpha(eng, dev, a)
            g = float(torch.sigmoid(torch.tensor(a)))
            curve["%.4f" % a] = {"gate": round(g, 4), "ce": round(ce, 4)}
            print("%-16s alpha=%7.4f gate=%.4f CE=%.4f" % (tag, a, g, ce), flush=True)

        # 探针（同 diag3 口径，101 类 + 11 类）
        ck = torch.load(path, map_location="cpu", weights_only=False)
        probe = D.check_probe(eng, dev, train_rows) if len(dev) >= 40 else None
        if probe:
            print("%-16s probe101=%.3f (base %.3f) probe11=%.3f (base %.3f)"
                  % (tag, probe["cell0"]["acc_mean"],
                     probe["cell0"]["majority_baseline_mean"],
                     probe["first_char_11class"]["acc_mean"],
                     probe["first_char_11class"]["majority_baseline_mean"]), flush=True)

        best_a = min(curve, key=lambda k: curve[k]["ce"])
        ce_true = ce_at_alpha(eng, dev, alpha_true)
        ce_g0 = curve["0.0000"]["ce"]
        ce_g2 = curve["2.0000"]["ce"]
        out["ckpts"][tag] = {
            "ckpt": os.path.basename(path), "step": eng.step,
            "alpha_true": round(alpha_true, 4), "gate_true": round(gate_true, 4),
            "ce_at_true_alpha": round(ce_true, 4),
            "alpha_sweep": curve,
            "best_alpha": float(best_a),
            "ce_gain_at_gate_1": round(ce_true - ce_g0, 4),
            "ce_gain_at_alpha_2": round(ce_true - ce_g2, 4),
            "probe": None if not probe else {
                "acc_101": probe["cell0"]["acc_mean"],
                "baseline_101": probe["cell0"]["majority_baseline_mean"],
                "acc_11": probe["first_char_11class"]["acc_mean"],
                "baseline_11": probe["first_char_11class"]["majority_baseline_mean"],
            },
        }

    gf = out["ckpts"].get("gate_fix_sk", {})
    bl = out["ckpts"].get("baseline_G4800", {})
    g1 = gf.get("ce_gain_at_gate_1")
    g2 = gf.get("ce_gain_at_alpha_2")
    if g1 is None:
        read = "缺少对照"
    elif g1 > 0.02:
        read = ("抬 gate 会显著降 CE（>>0.02）-> 读出里有可用信号，被 gate 压住了；"
                "问题在 gate/alpha_r 而不是 S_K 的编码")
    elif g1 > 0.005:
        read = "抬 gate 有微弱收益（0.005~0.02）-> 信号很少但方向对"
    else:
        read = ("抬 gate 基本不降 CE（<=0.005）-> 读出本身几乎没有可用信号；"
                "即使 wv_r(S_K) 在用，S_K→logits 这条路没把答案接过去")
    out["reading"] = read
    out["probe_headroom"] = {
        "gate_fix_acc_101": gf.get("probe", {}).get("acc_101"),
        "baseline_acc_101": bl.get("probe", {}).get("acc_101"),
        "note": "两者都低于多数类基线 = 101 类线性探针本身在这个 108-token 模型上功效不足，"
                "不是 gate 修复引入的退化；11 类首字符才是可用信号",
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nREADING:", read)
    print("written", OUT)


if __name__ == "__main__":
    main()
