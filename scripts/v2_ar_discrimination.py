"""V2.0 · A_r 判别力诊断（纯推理，不训练）：A_r 是否真的选中了「携带答案的槽」。

【何时跑】9600 步结果出来后：
    swap >= 7/10 -> 不跑（可能已解决，不浪费算力）
    swap 仍 6/10 -> 立刻跑

【为什么需要这个诊断】
之前的「槽浪费」诊断有三条归因缺陷（已确认）：初始化不是问题、wv_slot 梯度 -> A_r 选槽
的归因链条不成立、槽浪费与 swap 不相关。所以不能用槽使用率推断读出结构好坏。
本诊断直接测「A_r 选中的槽」与「答案信息最强的槽」是否重合 —— 这是读出结构的直接测量。

【三部分】
  ① 定义「携带答案的槽」：
     对每个样本取 S_K 的 [slots, d_state]；用线性探针（101 类、5 折）测每个槽对答案的
     可解码性，报每个槽的 decode accuracy；答案信息最强的槽 = argmax over slots。
     注意：探针是「全体样本共用一条分类器」，每个槽单独训一条，
     所以这是「该槽的 d_state 维表示能否线性解码答案类」。
  ② 定义「A_r 指向的槽」：A_r 在答案位置的 argmax 槽 id（逐样本）。
  ③ 判据：
     重合率 = P(A_r argmax == 答案最强槽)
     随机基线 = 1/slots（8 槽 = 12.5%）
     分任务：单实体（add/sub/state 单数字）vs 双实体（state/list 多数字）分开报

  若重合率 < 30%，进一步测：
     - A_r argmax 是否在所有样本上固定 -> 退化成常数
     - A_r 熵 vs 重合率的关系：
         熵低 + 重合率低 -> 选错了但很确定
         熵高 + 重合率低 -> 选不准

写 runs/v2_ar_discrimination.json。

usage:
    python v2_ar_discrimination.py                      # 默认用 9600 步 ckpt
    python v2_ar_discrimination.py <ckpt_name>          # 指定 ckpt（runs/ 下）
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

DEFAULT_CKPT = "v2_10oc_d9600_last.pt"
OUT = os.path.join(RUNS, "v2_ar_discrimination.json")

N_CLASSES = D.N_CLASSES                 # 100 -> +other = 101
N_DEV = 200
FOLDS = D.FOLDS

# 单实体 vs 双实体分组
SINGLE = {"add", "sub"}
MULTI = {"state", "list"}

FAST_PATH_SWAP = 7                      # swap >= 7 -> 不跑
LOW_OVERLAP = 0.30                      # 重合率低于此值 -> 做退化判读


# ---------------------------------------------------------------- 采集
def collect(eng, dev):
    """逐样本：S_K 的每个槽向量 [slots, ds] + A_r 在答案位置的 argmax 与熵。"""
    per_slot = []       # list of [slots, ds]
    ar_pick = []        # list of int
    ar_ent = []         # list of float (答案位置平均熵)
    ar_logits_mean = []  # 不用
    with torch.no_grad():
        for r in dev:
            a_ids = eng.encode(r["answer"]) + [2]
            p_ids = eng.encode(r["prompt"]) + [2]
            ids = torch.tensor([p_ids + a_ids], device="cuda")
            eng.model(ids)
            c = eng.model.sea_cells[0]
            S = c._saved["states"][-1][0].float().cpu().numpy()      # [slots, ds]
            per_slot.append(S)
            A = c._saved["A_r"][0]                                    # [T, slots]
            n_ans = len(a_ids)
            A_ans = A[-n_ans:, :]                                     # 答案位置
            ar_pick.append(int(A_ans.mean(0).argmax()))
            pp = A_ans.clamp_min(1e-30)
            ar_ent.append(float((-(pp * pp.log()).sum(-1)).mean()))
    return np.stack(per_slot), np.array(ar_pick), np.array(ar_ent)


def labels_for(dev, train_rows):
    cnt = Counter(r["answer"] for r in train_rows)
    classes = [a for a, _ in cnt.most_common(N_CLASSES)]
    cls_idx = {a: i for i, a in enumerate(classes)}
    y = np.array([cls_idx.get(r["answer"], N_CLASSES) for r in dev])
    return y


# ---------------------------------------------------------------- ① 每槽可解码性
def per_slot_decode(S, y, n_slots):
    """对每个槽单独训 101 类线性探针，返回每槽的 CV acc + 逐样本预测正确性。

    返回:
      accs      : 每槽 CV acc（全体样本共用一条分类器 -> 全局口径）
      per_sample: [N, slots] bool，该样本在该槽上是否被正确分类（逐样本口径）
    """
    folds = D._stratified_folds(y, FOLDS)
    accs, per_sample = [], np.zeros((len(y), n_slots), dtype=bool)
    for s in range(n_slots):
        X = S[:, s, :]
        res = D._cv(X, y, N_CLASSES + 1, folds)
        accs.append(round(float(res["acc_mean"]), 4))
        per_sample[:, s] = _per_sample_correct(X, y, folds)
    return accs, per_sample


def _per_sample_correct(X, y, folds):
    """同 _cv 的折划分，但返回逐样本预测是否正确。"""
    n_class = int(y.max()) + 1
    correct = np.zeros(len(y), dtype=bool)
    for fi in range(len(folds)):
        te = np.array(folds[fi])
        tr = np.array([i for j, f in enumerate(folds) if j != fi for i in f])
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        m = D._fit_probe(Xtr, y[tr], n_class)
        with torch.no_grad():
            pred = m(torch.tensor(Xte, dtype=torch.float32,
                                  device="cuda")).argmax(-1).cpu().numpy()
        correct[te] = (pred == y[te])
    return correct


# ---------------------------------------------------------------- 判定
def analyse(pick, ent, best_slot, y, templates, n_slots):
    """重合率 + 分任务 + 退化判读。"""
    main = {
        "n_samples": int(len(pick)),
        "overlap_rate": round(float((pick == best_slot).mean()), 4),
        "random_baseline": round(1.0 / n_slots, 4),
    }

    def sub_overlap(mask):
        if mask.sum() == 0:
            return None
        return {
            "n": int(mask.sum()),
            "overlap_rate": round(float((pick[mask] == best_slot[mask]).mean()), 4),
        }

    tmpl = np.array(templates)
    main["by_task"] = {
        "single_entity(add/sub)": sub_overlap(np.isin(tmpl, list(SINGLE))),
        "multi_entity(state/list)": sub_overlap(np.isin(tmpl, list(MULTI))),
    }

    # 退化判读
    degeneracy = {
        "ar_argmax_distribution": {str(k): int(v)
                                   for k, v in sorted(Counter(pick.tolist()).items())},
        "most_common_slot": int(Counter(pick.tolist()).most_common(1)[0][0]),
        "most_common_share": round(
            Counter(pick.tolist()).most_common(1)[0][1] / len(pick), 4),
        "is_constant": bool(Counter(pick.tolist()).most_common(1)[0][1] / len(pick) > 0.90),
        "ar_entropy_mean": round(float(ent.mean()), 4),
        "ar_entropy_uniform": round(float(np.log(n_slots)), 4),
        "entropy_norm": round(float(ent.mean()) / float(np.log(n_slots)), 4),
    }

    rate = main["overlap_rate"]
    degenerate = degeneracy["is_constant"]
    ent_norm = degeneracy["entropy_norm"]

    if rate >= LOW_OVERLAP:
        verdict = "GOOD"
        one = ("重合率 %.3f >= %.2f（随机基线 %.3f）-> A_r 确实指向携带答案的槽"
               % (rate, LOW_OVERLAP, main["random_baseline"]))
    elif degenerate:
        verdict = "DEGENERATE_CONSTANT"
        one = ("重合率 %.3f 低，且 A_r argmax 固定在 slot%d（占比 %.1f%%）-> "
               "选槽退化成常数，不是选不准而是根本没在选"
               % (rate, degeneracy["most_common_slot"],
                  100 * degeneracy["most_common_share"]))
    elif ent_norm < 0.85:
        verdict = "WRONG_BUT_CONFIDENT"
        one = ("重合率 %.3f 低，但 A_r 归一化熵 %.3f（低，接近确定）-> "
               "选错了但选得很确定：打分函数的方向本身错了" % (rate, ent_norm))
    else:
        verdict = "UNSURE"
        one = ("重合率 %.3f 低，A_r 归一化熵 %.3f（接近均匀）-> 选不准："
               "打分的判别力不足，不是确定性错位" % (rate, ent_norm))

    return {"overlap": main, "degeneracy": degeneracy,
            "verdict": verdict, "one_line": one}


def main():
    ckpt_name = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CKPT
    path = ckpt_name if os.path.isabs(ckpt_name) else os.path.join(RUNS, ckpt_name)
    if not os.path.exists(path):
        raise SystemExit("missing checkpoint: %s" % path)

    # 跑前自检：如果 9600 步的 swap 已达 7/10，按约定不跑
    d9600 = os.path.join(RUNS, "v2_10oc_d9600.json")
    if os.path.exists(d9600):
        prev = json.load(open(d9600, encoding="utf-8"))
        sw = (prev.get("criteria", {}).get("swap_ge_7of10", {}) or {}).get("value") \
            or prev.get("swap", {}).get("changed")
        if isinstance(sw, str):
            try:
                sw = int(sw.split("/")[0])
            except Exception:
                sw = None
        if isinstance(sw, int) and sw >= FAST_PATH_SWAP:
            print("[skip] 9600 步 swap = %d/10 >= %d -> 按约定不跑本诊断"
                  % (sw, FAST_PATH_SWAP))
            json.dump({"skipped": True, "reason": "swap >= %d" % FAST_PATH_SWAP,
                       "swap": sw}, open(OUT, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=2)
            return

    eng = D.Engine(path)
    dev = D.load(os.path.join(RUNS, "simple_dev.jsonl"))[:N_DEV]
    train_rows = D.load(os.path.join(RUNS, "simple_train.jsonl")) + \
        D.load(os.path.join(DATA, "train.jsonl"))

    y = labels_for(dev, train_rows)
    templates = [r.get("template", "?") for r in dev]

    print("== ① 每槽可解码性（101 类，5 折）", flush=True)
    S, pick, ent = collect(eng, dev)
    n_slots = S.shape[1]
    slot_acc, per_sample_ok = per_slot_decode(S, y, n_slots)

    # 全局口径：全体共用「最强槽」= 每槽 CV acc 的 argmax
    global_best = int(np.argmax(slot_acc))
    best_slot_global = np.full(len(dev), global_best, dtype=int)

    # 逐样本口径：该样本在哪个槽上被正确分类；多个槽都对时取 acc 更高的那个
    # （若都不对，退化为全局最强槽）
    acc_arr = np.array(slot_acc)
    best_slot_per = np.empty(len(dev), dtype=int)
    for i in range(len(dev)):
        ok = per_sample_ok[i]
        if ok.any():
            cand = np.where(ok)[0]
            best_slot_per[i] = int(cand[np.argmax(acc_arr[cand])])
        else:
            best_slot_per[i] = global_best
    print("   slot acc:", slot_acc, "| global best =", global_best, flush=True)

    print("== ③ 重合率判定", flush=True)
    res_global = analyse(pick, ent, best_slot_global, y, templates, n_slots)
    res_per = analyse(pick, ent, best_slot_per, y, templates, n_slots)

    out = {
        "experiment": "V2.0 · A_r 判别力诊断（A_r 选中的槽 是否 = 答案信息最强的槽）",
        "ckpt": os.path.basename(path), "step": eng.step,
        "protocol": {
            "dev_samples": len(dev), "classes": N_CLASSES + 1, "folds": FOLDS,
            "seed_cell": "sea cell 0",
            "two_definitions": {
                "global": "全体样本共用一条「最强槽」= 每槽 CV acc 的 argmax（口径更严）",
                "per_sample": ("逐样本取「该样本被正确分类的槽」中 acc 最高者；"
                               "都不对时退化为全局最强槽（口径更宽，更贴近"
                               "『这个样本的答案信息在哪个槽』）"),
                "note": "两种口径都报，避免单一定义造成的误判",
            },
            "answer_position": "最后 len(answer)+1 个 token（与训练 label 对齐）",
            "note": ("本诊断直接测读出结构，不用槽使用率推断——"
                     "槽浪费诊断的三条归因缺陷已确认"),
        },
        "1_slot_decodability": {
            "per_slot_acc": slot_acc,
            "global_best_slot": global_best,
            "global_best_acc": float(max(slot_acc)),
            "uniform_baseline": round(1.0 / (N_CLASSES + 1), 4),
            "majority_baseline_note": "多数类基线见 v2_capability_diag3 口径（0.595）",
            "per_sample_best_slot_distribution": {
                str(k): int(v) for k, v in
                sorted(Counter(best_slot_per.tolist()).items())},
        },
        "2_ar_pick": {
            "method": "A_r 在答案位置的平均权重 argmax",
            "distribution": res_global["degeneracy"]["ar_argmax_distribution"],
        },
        "3_overlap_global_def": res_global["overlap"],
        "3_overlap_per_sample_def": res_per["overlap"],
        "4_degeneracy": res_global["degeneracy"],
        "verdict": res_global["verdict"],
        "verdict_per_sample_def": res_per["verdict"],
        "one_line": res_global["one_line"],
        "one_line_per_sample_def": res_per["one_line"],
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    print("【全局口径】重合率 %.4f (基线 %.4f)"
          % (res_global["overlap"]["overlap_rate"],
             res_global["overlap"]["random_baseline"]))
    print("   single:", res_global["overlap"]["by_task"]["single_entity(add/sub)"])
    print("   multi :", res_global["overlap"]["by_task"]["multi_entity(state/list)"])
    print("【逐样本口径】重合率 %.4f"
          % res_per["overlap"]["overlap_rate"])
    print("   single:", res_per["overlap"]["by_task"]["single_entity(add/sub)"])
    print("   multi :", res_per["overlap"]["by_task"]["multi_entity(state/list)"])
    print()
    print("VERDICT(global):", res_global["verdict"], "|", res_global["one_line"])
    print("VERDICT(per-sample):", res_per["verdict"], "|", res_per["one_line"])
    print("written", OUT)


if __name__ == "__main__":
    main()
