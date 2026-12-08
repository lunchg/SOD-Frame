"""V2.0 · 表示可解码性审计（只读：不训练、不碰 test、不改数据）。

问题：读出的 V 已经从 S_K 来、wv_r(S_K) 也在用，但 S_K 置零后 CE 只涨 0.03。
那答案信息到底在哪个表示里？用与 diag3 完全相同的 101 类 / 11 类线性探针去测同一批
200 条 dev 的四种表示：

    S0      write 输出（4 slots x ds，展平）
    S_K     recur 末状态（当前读出的唯一来源）
    R_mid   readout 的中信号（mean_t，P5d3c5 辅助头用的就是它）
    H_in    该 sea 层的输入残差流（mean_t，d_model 维）

若只有 H 可解码而 S0/S_K 不可解码 -> 状态下游就没拿到答案（上游问题）；
若 S0 可解码而 S_K 不可解码 -> K 步 recurrence 把信息搅掉了（update 问题）；
若 S_K 可解码但 CE 不依赖它 -> 读出/gate 没把可解码信号接进输出（readout 问题）。

写 runs/v2_representation_probe.json。
usage: python v2_representation_probe.py [ckpt]
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

import numpy as np
import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RUNS, "v2gate_sk_500_last.pt")
OUT = os.path.join(RUNS, "v2_representation_probe.json")

N_CLASSES = D.N_CLASSES          # 100 -> +other = 101
N_PROBE = D.N_PROBE              # 200
FOLDS = D.FOLDS                  # 5


def collect(eng, dev):
    """一次前向收集四种表示 + 真实标签所用的 CE。"""
    feats = {"S0": [], "S_K": [], "R_mid": [], "H_in": []}
    sks_by_cell = []
    with torch.no_grad():
        for r in dev:
            p = eng.encode(r["prompt"]) + [2]
            ids = torch.tensor([p], device="cuda")
            eng.model(ids)
            c = eng.model.sea_cells[0]
            st = c._saved["states"]
            feats["S0"].append(st[0][0].float().cpu().numpy().ravel())
            feats["S_K"].append(st[-1][0].float().cpu().numpy().ravel())
            feats["R_mid"].append(c._saved["R_mid"][0].mean(0).float().cpu().numpy())
            feats["H_in"].append(c._saved["H_in"][0].mean(0).float().cpu().numpy())
            sks_by_cell.append([cc._saved["states"][-1].detach().clone()
                                for cc in eng.model.sea_cells])
    return {k: np.stack(v) for k, v in feats.items()}, sks_by_cell


def labels_for(dev, train_rows):
    cnt = Counter(r["answer"] for r in train_rows)
    classes = [a for a, _ in cnt.most_common(N_CLASSES)]
    cls_idx = {a: i for i, a in enumerate(classes)}
    y = np.array([cls_idx.get(r["answer"], N_CLASSES) for r in dev])
    y2 = np.array([int(r["answer"][0]) if r["answer"] and r["answer"][0].isdigit() else 10
                   for r in dev])
    return y, y2


def main():
    if not os.path.exists(CKPT):
        raise SystemExit("missing checkpoint: %s" % CKPT)
    eng = D.Engine(CKPT)
    dev = D.load(os.path.join(RUNS, "simple_dev.jsonl"))[:N_PROBE]
    train_rows = D.load(os.path.join(RUNS, "simple_train.jsonl")) + \
        D.load(os.path.join(DATA, "train.jsonl"))

    # H_in 不是原代码保存的，临时包一层
    from sod_layer import SeaCell
    orig_forward = SeaCell.forward

    def forward_keep_h(self, H):
        self._saved["H_in"] = H.detach()
        return orig_forward(self, H)

    SeaCell.forward = forward_keep_h
    try:
        feats, _ = collect(eng, dev)
    finally:
        SeaCell.forward = orig_forward

    y, y2 = labels_for(dev, train_rows)
    folds = D._stratified_folds(y, FOLDS)
    folds2 = D._stratified_folds(y2, FOLDS)

    res = {}
    for name, X in feats.items():
        if name == "H_in":
            X = X[:, :X.shape[1]]           # [N, d_model]
        c101 = D._cv(X, y, N_CLASSES + 1, folds)
        c11 = D._cv(X, y2, 11, folds2)
        res[name] = {
            "dim": int(X.shape[1]),
            "n_samples": int(X.shape[0]),
            "acc_101": c101["acc_mean"],
            "acc_101_std": c101["acc_std"],
            "balanced_101": c101["balanced_acc_mean"],
            "baseline_101": c101["majority_baseline_mean"],
            "acc_11_firstchar": c11["acc_mean"],
            "baseline_11": c11["majority_baseline_mean"],
            "fold_acc_101": c101["fold_acc"],
        }
        print("%-6s dim=%-4d acc101=%.3f±%.3f (base %.3f) | acc11=%.3f (base %.3f)"
              % (name, X.shape[1], c101["acc_mean"], c101["acc_std"],
                 c101["majority_baseline_mean"], c11["acc_mean"],
                 c11["majority_baseline_mean"]), flush=True)

    base101 = res["S_K"]["baseline_101"]
    base11 = res["S_K"]["baseline_11"]

    def verdict(name):
        a = res[name]["acc_101"]
        a11 = res[name]["acc_11_firstchar"]
        d = a - base101
        return {"delta_101_vs_baseline": round(d, 4),
                "above_baseline": bool(d > 0),
                "above_baseline_11": bool(a11 - base11 > 0),
                "decodeable": bool(d > 0.03 or a11 - base11 > 0.03)}

    verdicts = {k: verdict(k) for k in res}
    order = sorted(res, key=lambda k: -res[k]["acc_101"])

    if verdicts["S0"]["decodeable"] and not verdicts["S_K"]["decodeable"]:
        loc = "S0 可解码、S_K 不可解码 -> recurrence(K 步 update) 把答案信息搅掉了"
        next_step = "改 update 的路由/带宽，或把读出 V 改挂 S0(短路径)，B 的变体"
    elif verdicts["S_K"]["decodeable"] and not verdicts["H_in"]["decodeable"]:
        loc = "S_K 可解码但输出不依赖它 -> 读出/gate 未把可解码信号接进 logits（readout 问题）"
        next_step = "上 C：监督 A_r 选槽 + 抬 gate，让读出真的进 logits"
    elif not verdicts["S_K"]["decodeable"] and verdicts["H_in"]["decodeable"]:
        loc = "只有 H 可解码、S0/S_K 都不可解码 -> write 端就没把答案写进状态（write 问题）"
        next_step = "B：把 write 的值通路从 H 直投改成受 S 约束，或直接 C 监督 A_r"
    elif verdicts["S_K"]["decodeable"] and verdicts["H_in"]["decodeable"]:
        loc = "S_K 与 H 都可解码但 CE 不依赖 S_K -> 读出权重太弱（readout/gate 问题）"
        next_step = "上 C：监督 A_r"
    else:
        loc = "四种表示都不可线性解码 -> 答案信息不在这些表示里（可能散在多层/逐 token）"
        next_step = "改测逐 token 末位 H 或跨层拼接后再判"

    out = {
        "experiment": "V2.0 · 表示可解码性审计（只读，不训练）",
        "ckpt": os.path.basename(CKPT), "step": eng.step,
        "protocol": {"dev_samples": len(dev), "classes_101": N_CLASSES + 1,
                     "folds": FOLDS,
                     "feature_cells": "sea cell 0（与 diag3 的 cell0 一致）",
                     "note": "与 diag3 相同的 label/类别/折划分，可直接与 0.52/0.595 对比"},
        "representations": res,
        "verdicts": verdicts,
        "ranking_by_acc101": order,
        "localisation": loc,
        "recommended_next": next_step,
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nLOCALISATION:", loc)
    print("NEXT:", next_step)
    print("written", OUT)


if __name__ == "__main__":
    main()
