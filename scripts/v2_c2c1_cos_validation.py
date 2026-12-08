"""V2.0 · C2 的 cos 是真信号还是假信号？（只读：不训练、不改结构、不碰 test）

背景：ckpt_c2c1_500.pt 上 cos(R_pooled, E[answer]) = 0.924，但 101 类 probe 从 0.540 掉到 0.490、
swap 5/10 全「变了但错」。两者矛盾，需要判定 cos 是否是假信号。

三项测量（200 条 dev，与 diag3 同口径）：
  1) R_pooled 的答案分类：R 在答案位置的池化向量（d_model）训线性分类器预测 101 类，5 折 CV
  2) S_K 的 probe（同口径），确认 C2 后 S_K 是否退化
  3) cos 的分样本分布：cos(R_pooled_i, E[answer_i]) 的 mean/std/min/max，
     并对照「R_pooled 与全局平均答案方向」的 cos（若后者远高于前者 -> 所有样本指向同一方向）

写 runs/v2_c2c1_cos_validation.json。
usage: python v2_c2c1_cos_validation.py [ckpt]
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
from sod_layer import SeaCell           # noqa: E402

CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RUNS, "ckpt_c2c1_500.pt")
OUT = os.path.join(RUNS, "v2_c2c1_cos_validation.json")

N_CLASSES = D.N_CLASSES          # 100 -> +other = 101
N_PROBE = D.N_PROBE              # 200
FOLDS = D.FOLDS                  # 5


def collect(eng, dev):
    """One forward pass per sample: R_pooled (d_model) + S_K flattened (slots*ds)."""
    r_pool, s_k = [], []
    cos_own, cos_mean_dir = [], []
    with torch.no_grad():
        for r in dev:
            a = eng.encode(r["answer"]) + [2]
            p = eng.encode(r["prompt"]) + [2]
            ids = torch.tensor([p + a], device="cuda")
            eng.model(ids)
            c = eng.model.sea_cells[0]
            Rk = c._saved["R"]                       # [1, T, d_model]
            n_ans = len(a)
            pos = torch.arange(Rk.shape[1] - n_ans, Rk.shape[1], device=Rk.device)
            Rp = Rk[0, pos].float().mean(0)          # [d_model]
            r_pool.append(Rp.cpu().numpy())
            s_k.append(c._saved["states"][-1][0].float().cpu().numpy().ravel())
            # own answer embedding
            ans_ids = torch.tensor(a[:-1], device="cuda")   # drop EOS
            emb = eng.model.lm_head.weight[ans_ids].detach().float().mean(0)
            cos_own.append(float(torch.nn.functional.cosine_similarity(
                Rp.unsqueeze(0), emb.unsqueeze(0)).item()))
    return (np.stack(r_pool), np.stack(s_k), np.array(cos_own))


def labels_for(dev, train_rows):
    cnt = Counter(r["answer"] for r in train_rows)
    classes = [a for a, _ in cnt.most_common(N_CLASSES)]
    cls_idx = {a: i for i, a in enumerate(classes)}
    y = np.array([cls_idx.get(r["answer"], N_CLASSES) for r in dev])
    y2 = np.array([int(r["answer"][0]) if r["answer"] and r["answer"][0].isdigit() else 10
                   for r in dev])
    return y, y2, classes


def main():
    if not os.path.exists(CKPT):
        raise SystemExit("missing checkpoint: %s" % CKPT)
    eng = D.Engine(CKPT)
    dev = D.load(os.path.join(RUNS, "simple_dev.jsonl"))[:N_PROBE]
    train_rows = D.load(os.path.join(RUNS, "simple_train.jsonl")) + \
        D.load(os.path.join(DATA, "train.jsonl"))

    R_pool, S_K, cos_own = collect(eng, dev)
    y, y2, classes = labels_for(dev, train_rows)
    folds = D._stratified_folds(y, FOLDS)
    folds2 = D._stratified_folds(y2, FOLDS)

    print("== 1) R_pooled 101-class probe")
    r101 = D._cv(R_pool, y, N_CLASSES + 1, folds)
    r11 = D._cv(R_pool, y2, 11, folds2)
    print("   acc %.4f±%.4f | balanced %.4f | baseline %.4f | 11-class %.4f (base %.4f)"
          % (r101["acc_mean"], r101["acc_std"], r101["balanced_acc_mean"],
             r101["majority_baseline_mean"], r11["acc_mean"],
             r11["majority_baseline_mean"]), flush=True)

    print("== 2) S_K 101-class probe")
    s101 = D._cv(S_K, y, N_CLASSES + 1, folds)
    s11 = D._cv(S_K, y2, 11, folds2)
    print("   acc %.4f±%.4f | balanced %.4f | baseline %.4f | 11-class %.4f (base %.4f)"
          % (s101["acc_mean"], s101["acc_std"], s101["balanced_acc_mean"],
             s101["majority_baseline_mean"], s11["acc_mean"],
             s11["majority_baseline_mean"]), flush=True)

    print("== 3) cos distribution")
    # 全局平均答案方向：所有 dev 样本答案 embedding 的均值方向
    with torch.no_grad():
        embs = []
        for r in dev:
            a = eng.encode(r["answer"])[:-1] or [eng.eos]
            ids = torch.tensor(a, device="cuda")
            embs.append(eng.model.lm_head.weight[ids].detach().float().mean(0))
        mean_dir = torch.stack(embs).mean(0)
        mean_dir = mean_dir / (mean_dir.norm() + 1e-12)
        R_t = torch.tensor(R_pool, device="cuda")
        cos_global = torch.nn.functional.cosine_similarity(
            R_t, mean_dir.unsqueeze(0).expand_as(R_t), dim=-1).cpu().numpy()
    dist = {
        "own_answer": {"mean": round(float(cos_own.mean()), 4),
                       "std": round(float(cos_own.std()), 4),
                       "min": round(float(cos_own.min()), 4),
                       "max": round(float(cos_own.max()), 4)},
        "global_mean_direction": {"mean": round(float(cos_global.mean()), 4),
                                  "std": round(float(cos_global.std()), 4),
                                  "min": round(float(cos_global.min()), 4),
                                  "max": round(float(cos_global.max()), 4)},
    }
    print("   cos to OWN answer  : mean %.4f std %.4f [%.4f, %.4f]"
          % (dist["own_answer"]["mean"], dist["own_answer"]["std"],
             dist["own_answer"]["min"], dist["own_answer"]["max"]))
    print("   cos to GLOBAL mean : mean %.4f std %.4f [%.4f, %.4f]"
          % (dist["global_mean_direction"]["mean"], dist["global_mean_direction"]["std"],
             dist["global_mean_direction"]["min"], dist["global_mean_direction"]["max"]),
          flush=True)

    # ---- 判定 ----
    acc = r101["acc_mean"]
    chance = 1.0 / (N_CLASSES + 1)
    if acc < 0.05:
        verdict = "confirm_fake_signal"
        one_line = ("cos 是假信号：R_pooled 101 类分类 %.3f（随机 %.4f）≈ 随机，"
                    "且 S_K probe %.3f ≤ 0.49 -> 0.25OC 容量不足以编码 101 类答案，"
                    "应推进 0.5OC，第一判据 S_K probe > 0.6"
                    % (acc, chance, s101["acc_mean"]))
        next_step = "推进 0.5OC（第一判据 S_K probe > 0.6），不在 0.25OC 上继续打补丁"
    elif acc > 0.10:
        verdict = "real_signal"
        one_line = ("cos 不是假信号：R_pooled 101 类分类 %.3f > 10%%，R 里有信息，"
                    "swap 解码不对 -> 问题在解码路径" % acc)
        next_step = "再讨论 C3 或换解码头"
    else:
        verdict = "grey_zone"
        one_line = ("灰区：R_pooled 101 类分类 %.3f 落在 5%%~10%% 之间，只报数据不结论"
                    % acc)
        next_step = "等用户看完数据再定"

    # cos 假信号的辅助判据：全局平均方向的 cos 高于自身答案方向 -> 指向同一平均方向
    fake_by_cos = bool(dist["global_mean_direction"]["mean"]
                       > dist["own_answer"]["mean"] + 0.05)

    out = {
        "experiment": "V2.0 · C2 的 cos 真假判定（只读，不训练）",
        "ckpt": os.path.basename(CKPT), "step": eng.step, "dev_samples": N_PROBE,
        "check1_R_pooled_101class": {
            "acc_mean": r101["acc_mean"], "acc_std": r101["acc_std"],
            "fold_acc": r101["fold_acc"],
            "balanced_acc_mean": r101["balanced_acc_mean"],
            "majority_baseline_mean": r101["majority_baseline_mean"],
            "first_char_11class": r11["acc_mean"],
            "first_char_baseline": r11["majority_baseline_mean"],
            "random_chance": round(chance, 4),
        },
        "check2_S_K_101class": {
            "acc_mean": s101["acc_mean"], "acc_std": s101["acc_std"],
            "fold_acc": s101["fold_acc"],
            "balanced_acc_mean": s101["balanced_acc_mean"],
            "majority_baseline_mean": s101["majority_baseline_mean"],
            "first_char_11class": s11["acc_mean"],
            "first_char_baseline": s11["majority_baseline_mean"],
            "note": "C2 前同口径为 0.520（v2gate_sk_500_last.pt）",
        },
        "check3_cos_distribution": dist,
        "cos_points_same_direction": fake_by_cos,
        "verdict": verdict,
        "one_line": one_line,
        "recommended_next": next_step,
        "thresholds": {"fake_below": 0.05, "real_above": 0.10},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nVERDICT:", verdict)
    print("ONE_LINE:", one_line)
    print("written", OUT)


if __name__ == "__main__":
    main()
