"""V2.0 · 补充：R_pooled / S_K 的 101 类 probe 是不是被类别不平衡抬高的？（只读）

起因：v2_c2c1_cos_validation 里 R_pooled acc 0.450「>10% 判 real」，但 balanced acc 只有 0.044
（101 类随机 ≈ 0.0099），且 majority baseline 是 0.595 —— acc 比多数类还低。
这说明「0.45」很可能只是猜大类，不是真的有信息。

三个对照，同 200 dev、同 5 折：
  a) 多数类预测器：永远猜训练折里最大的类，看 acc / balanced
  b) 标签置换：把 y 打乱后重跑同一 CV（信息被销毁），acc 应当掉到多数类水平
  c) 逐类 recall：真的会预测到的类有几个

写进 runs/v2_c2c1_cos_validation.json 的 permutation_check 段。
usage: python v2_c2c1_permutation_check.py
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter

import numpy as np
import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

CKPT = os.path.join(RUNS, "ckpt_c2c1_500.pt")
JSON = os.path.join(RUNS, "v2_c2c1_cos_validation.json")

N_CLASSES = D.N_CLASSES
N_PROBE = D.N_PROBE
FOLDS = D.FOLDS


def collect(eng, dev):
    r_pool, s_k = [], []
    with torch.no_grad():
        for r in dev:
            a = eng.encode(r["answer"]) + [2]
            p = eng.encode(r["prompt"]) + [2]
            ids = torch.tensor([p + a], device="cuda")
            eng.model(ids)
            c = eng.model.sea_cells[0]
            Rk = c._saved["R"]
            n_ans = len(a)
            pos = torch.arange(Rk.shape[1] - n_ans, Rk.shape[1], device=Rk.device)
            r_pool.append(Rk[0, pos].float().mean(0).cpu().numpy())
            s_k.append(c._saved["states"][-1][0].float().cpu().numpy().ravel())
    return np.stack(r_pool), np.stack(s_k)


def majority_cv(y, folds):
    """Always predict the majority class of the training folds."""
    accs, bals = [], []
    for fi in range(len(folds)):
        te = np.array(folds[fi])
        tr = np.array([i for j, f in enumerate(folds) if j != fi for i in f])
        maj = Counter(y[tr].tolist()).most_common(1)[0][0]
        pred = np.full(len(te), maj)
        accs.append(float((pred == y[te]).mean()))
        recalls = [float((pred[y[te] == c] == c).mean()) for c in sorted(set(y[te].tolist()))]
        bals.append(float(np.mean(recalls)) if recalls else 0.0)
    return accs, bals


def main():
    eng = D.Engine(CKPT)
    dev = D.load(os.path.join(RUNS, "simple_dev.jsonl"))[:N_PROBE]
    train_rows = D.load(os.path.join(RUNS, "simple_train.jsonl")) + \
        D.load(os.path.join(DATA, "train.jsonl"))

    R_pool, S_K = collect(eng, dev)

    cnt = Counter(r["answer"] for r in train_rows)
    classes = [a for a, _ in cnt.most_common(N_CLASSES)]
    cls_idx = {a: i for i, a in enumerate(classes)}
    y = np.array([cls_idx.get(r["answer"], N_CLASSES) for r in dev])
    folds = D._stratified_folds(y, FOLDS)

    m_acc, m_bal = majority_cv(y, folds)
    print("majority-only predictor: acc %.4f balanced %.4f"
          % (np.mean(m_acc), np.mean(m_bal)))

    # 标签置换：销毁信息
    rng = random.Random(1234)
    perm_accs = []
    for rep in range(3):
        y_perm = y.copy()
        rng.shuffle(y_perm)
        pf = D._stratified_folds(y_perm, FOLDS)
        res = D._cv(R_pool, y_perm, N_CLASSES + 1, pf)
        perm_accs.append(res["acc_mean"])
    print("R_pooled with SHUFFLED labels: acc %.4f ± %.4f"
          % (np.mean(perm_accs), np.std(perm_accs)))

    perm_s = []
    for rep in range(3):
        y_perm = y.copy()
        rng.shuffle(y_perm)
        pf = D._stratified_folds(y_perm, FOLDS)
        res = D._cv(S_K, y_perm, N_CLASSES + 1, pf)
        perm_s.append(res["acc_mean"])
    print("S_K with SHUFFLED labels:     acc %.4f ± %.4f"
          % (np.mean(perm_s), np.std(perm_s)))

    # 真实标签下的 balanced + 预测到的类数
    r_real = D._cv(R_pool, y, N_CLASSES + 1, folds)
    s_real = D._cv(S_K, y, N_CLASSES + 1, folds)
    print("R_pooled real labels: acc %.4f balanced %.4f"
          % (r_real["acc_mean"], r_real["balanced_acc_mean"]))
    print("S_K      real labels: acc %.4f balanced %.4f"
          % (s_real["acc_mean"], s_real["balanced_acc_mean"]))

    gap_r = r_real["acc_mean"] - float(np.mean(perm_accs))
    gap_s = s_real["acc_mean"] - float(np.mean(perm_s))

    # 判定：真实标签是否显著优于置换（>=2 个标准差且 >0.05 绝对差）
    def sig(real, perms):
        return bool(real - float(np.mean(perms)) > max(0.05, 2 * float(np.std(perms))))

    out = json.load(open(JSON, encoding="utf-8"))
    out["permutation_check"] = {
        "why": "101 类 acc 会被类别不平衡抬高；用多数类预测器与标签置换作对照",
        "majority_only": {"acc": round(float(np.mean(m_acc)), 4),
                          "balanced": round(float(np.mean(m_bal)), 4)},
        "R_pooled": {
            "real_acc": r_real["acc_mean"], "real_balanced": r_real["balanced_acc_mean"],
            "shuffled_acc_mean": round(float(np.mean(perm_accs)), 4),
            "shuffled_acc_std": round(float(np.std(perm_accs)), 4),
            "gap": round(gap_r, 4), "significant": sig(r_real["acc_mean"], perm_accs),
        },
        "S_K": {
            "real_acc": s_real["acc_mean"], "real_balanced": s_real["balanced_acc_mean"],
            "shuffled_acc_mean": round(float(np.mean(perm_s)), 4),
            "shuffled_acc_std": round(float(np.std(perm_s)), 4),
            "gap": round(gap_s, 4), "significant": sig(s_real["acc_mean"], perm_s),
        },
        "reading": (
            "若 real 与 shuffled 差不多、且都接近 majority_only -> 101 类 acc 只是猜大类，"
            "不是编码了具体答案；此时不能据 acc>10%% 判 real"),
    }

    # 用置换结果修正总判定
    if not out["permutation_check"]["R_pooled"]["significant"]:
        out["verdict"] = "cos_signal_not_decodable"
        out["one_line"] = (
            "R_pooled 的 101 类 acc %.3f 与标签置换（%.3f）无显著差异、且低于多数类预测器 %.3f，"
            "balanced acc 仅 %.3f（随机 0.010）-> R 里没有可解码的具体答案；"
            "cos 高是因为 R 被推向『平均答案方向』（cos 全局均值方向 %.3f > 自身答案 %.3f）"
            % (r_real["acc_mean"], np.mean(perm_accs), np.mean(m_acc),
               r_real["balanced_acc_mean"],
               out["check3_cos_distribution"]["global_mean_direction"]["mean"],
               out["check3_cos_distribution"]["own_answer"]["mean"]))
        out["recommended_next"] = (
            "按 0.25OC 容量不足处理：推进 0.5OC，第一判据 S_K probe > 0.6；"
            "不在 0.25OC 上继续打补丁")

    json.dump(out, open(JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nVERDICT:", out["verdict"])
    print("ONE_LINE:", out["one_line"])
    print("written", JSON)


if __name__ == "__main__":
    main()
