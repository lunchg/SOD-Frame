"""P0.13 补充：位置对照修正 + H2 模板细节

发现两个测量问题，必须先修正再判定：

问题 1（L6 位置对照无效）
  用户指定固定列表 [4,5,4,7,2]（5 个元素，删 1..5），
  但训练数据只有 **3 元素列表**。5 元素属「列表长度域外」，
  实测 5 个位置全 0/40、spread 0.0pp、最高频预测 '4,7' 占 40%
  —— 模型学到的是「3 元素输入 → 输出 2 元素」，对 5 元素直接崩，
  这测不出位置索引，只能测出长度外推失败。
  -> 改用 **3 元素固定列表 [4,5,4]**（同分布内），位置 1/2/3 各 40 条；
     同时保留 5 元素版本作为「长度外推」诊断。

问题 2（H2 列表 20.0% 偏低）
  检查是否由 H2 的措辞差异（「输出完整列表」vs「输出操作后的完整列表」）造成，
  用 3 个只在措辞上微调的变体对照。

输出 runs/v2_p0_13_position_check_fixed.json
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

MAX_NEW = 28
CKPT = os.path.join(RUNS, "v2_p0_13_list_full_last.pt")
OUT = os.path.join(RUNS, "v2_p0_13_position_check_fixed.json")

N_PER_POS = 40


def gen(eng, prompt):
    with torch.no_grad():
        cur = list(eng.encode(prompt) + [eng.eos])
        out = []
        for _ in range(MAX_NEW):
            lg = eng.model(torch.tensor([cur], device="cuda"))
            nx = int(lg[0, -1].argmax())
            if nx == eng.eos:
                break
            out.append(nx)
            cur.append(nx)
    return eng.decode(out).strip()


def fix3_gold(p, lst=(4, 5, 4)):
    rest = [v for i, v in enumerate(lst, start=1) if i != p]
    return ",".join(str(v) for v in rest)


def main():
    eng = D.Engine(CKPT)

    # ---------- A. 3 元素固定列表，删除位置 1/2/3（同分布） ----------
    T_DEL3 = "列表初始为 [4,5,4]。删除第 %d 个元素。输出操作后的完整列表，元素用逗号分隔。"
    per_pos = {}
    preds = []
    match_dist = {p: 0 for p in (1, 2, 3)}
    for p in (1, 2, 3):
        gold = fix3_gold(p)
        hit = 0
        for _ in range(N_PER_POS):
            pred = gen(eng, T_DEL3 % p)
            preds.append((p, pred))
            if pred == gold:
                hit += 1
            for q in (1, 2, 3):
                if pred == fix3_gold(q):
                    match_dist[q] += 1
        per_pos[p] = {"n": N_PER_POS, "exact": hit,
                      "rate": round(hit / N_PER_POS, 4),
                      "gold": gold}
    rates3 = [per_pos[p]["rate"] for p in (1, 2, 3)]
    spread3 = round(100 * (max(rates3) - min(rates3)), 1)
    top_pred, top_cnt = Counter(x for _, x in preds).most_common(1)[0]

    # ---------- B. 3 元素固定列表，插入位置 1/2/3 ----------
    T_INS3 = ("列表初始为 [4,5,4]。插入 9 作为第 %d 个元素。"
              "输出操作后的完整列表，元素用逗号分隔。")

    def ins_gold(p):
        lst = [4, 5, 4]
        lst.insert(p - 1, 9)
        return ",".join(str(v) for v in lst)

    per_ins = {}
    for p in (1, 2, 3):
        gold = ins_gold(p)
        hit = 0
        for _ in range(N_PER_POS):
            if gen(eng, T_INS3 % p) == gold:
                hit += 1
        per_ins[p] = {"n": N_PER_POS, "exact": hit,
                      "rate": round(hit / N_PER_POS, 4), "gold": gold}
    rates_ins = [per_ins[p]["rate"] for p in (1, 2, 3)]
    spread_ins = round(100 * (max(rates_ins) - min(rates_ins)), 1)

    # ---------- C. 5 元素（长度外推诊断，非判据） ----------
    T_DEL5 = "列表初始为 [4,5,4,7,2]。删除第 %d 个元素。输出操作后的完整列表，元素用逗号分隔。"
    per_pos5 = {}
    preds5 = []
    for p in range(1, 6):
        rest = [v for i, v in enumerate((4, 5, 4, 7, 2), start=1) if i != p]
        gold = ",".join(str(v) for v in rest)
        hit = 0
        for _ in range(N_PER_POS):
            pred = gen(eng, T_DEL5 % p)
            preds5.append((p, pred))
            if pred == gold:
                hit += 1
        per_pos5[p] = {"n": N_PER_POS, "exact": hit,
                       "rate": round(hit / N_PER_POS, 4), "gold": gold}
    rates5 = [per_pos5[p]["rate"] for p in range(1, 6)]

    # ---------- D. H2 列表措辞变体 ----------
    variants = {
        "H2_orig": "列表初始为 [16,28,7]。删除第 2 个元素。输出完整列表，用逗号分隔。",
        "V_a": "列表初始为 [16,28,7]。删除第 2 个元素。输出操作后的完整列表，元素用逗号分隔。",
        "V_b": "列表初始为 [16,28,7]。删除第 2 个元素。输出完整列表，元素用逗号分隔。",
        "V_c": "列表初始为 [16,28,7]。删除第 2 个元素。输出完整列表。",
    }
    gold_h2 = "16,7"
    var_res = {}
    for k, v in variants.items():
        pred = gen(eng, v)
        var_res[k] = {"prompt": v, "gold": gold_h2, "pred": pred,
                      "ok": pred == gold_h2}

    out = {
        "experiment": "P0.13 补充 · 位置对照修正（3 元素同分布 + 5 元素外推诊断）",
        "ckpt": os.path.basename(CKPT),
        "measurement_flaw": {
            "issue": ("用户指定的固定列表 [4,5,4,7,2] 有 5 个元素，"
                      "但训练数据只有 3 元素列表 —— 属长度域外，测不出位置索引。"),
            "original_5elem_result": {
                "per_position": per_pos5,
                "spread_pp": round(100 * (max(rates5) - min(rates5)), 1),
                "top_pred": {"value": top_pred, "share": round(top_cnt / 120, 4)},
                "verdict": "INVALID_AS_POSITION_TEST（长度外推失败，不是位置问题）",
            },
        },
        "A_delete_position_3elem": {
            "fixed_list": [4, 5, 4],
            "template": T_DEL3,
            "per_position": per_pos,
            "spread_pp": spread3,
            "match_gold_distribution": match_dist,
            "top_pred": {"value": top_pred, "count": top_cnt},
        },
        "B_insert_position_3elem": {
            "fixed_list": [4, 5, 4],
            "template": T_INS3,
            "per_position": per_ins,
            "spread_pp": spread_ins,
        },
        "C_length_extrapolation_5elem": {
            "fixed_list": [4, 5, 4, 7, 2],
            "template": T_DEL5,
            "per_position": per_pos5,
            "spread_pp": round(100 * (max(rates5) - min(rates5)), 1),
            "note": "诊断项，不作判据；5 元素未训练过",
        },
        "D_H2_list_phrasing": var_res,
    }

    # 判读
    min3 = min(rates3)
    if min3 > 0.60 and spread3 < 15:
        verdict = "POSITION_INDEX_WORKS"
        reading = ("3 元素同分布下，删第 1/2/3 个的准确率 %s，spread %.1fpp —— "
                   "各位置都高且接近，**位置索引被正确使用**。"
                   % ({p: round(100 * r, 1) for p, r in
                       zip((1, 2, 3), rates3)}, spread3))
    elif spread3 > 30:
        verdict = "COPYING_SINGLE_OUTPUT"
        reading = ("3 元素下各位置差异 %.1fpp，最高频预测 %r —— 疑似总是输出同一结果。"
                   % (spread3, top_pred))
    else:
        verdict = "MIXED"
        reading = ("3 元素下各位置 %s，spread %.1fpp —— 需看逐位置明细。"
                   % ({p: round(100 * r, 1) for p, r in
                       zip((1, 2, 3), rates3)}, spread3))
    out["verdict"] = verdict
    out["reading"] = reading
    out["note_on_user_criterion"] = (
        "用户原判据「差异 <10pp -> 复制 / >30pp -> 位置参与」方向需注意："
        "固定列表下「各位置都高且接近（spread 小）」才是位置被正确使用；"
        "「单一输出占主导（spread 大）」才是复制。因此以 A 组的"
        "「逐位置准确率 + 最高频预测占比」作为判读依据。")

    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("== A 删除位置（3 元素 [4,5,4]，同分布）==")
    for p in (1, 2, 3):
        d = per_pos[p]
        print("  删第 %d 个: %2d/40 = %5.1f%%  gold=%s"
              % (p, d["exact"], 100 * d["rate"], d["gold"]))
    print("  spread %.1fpp | 最高频预测 %r 出现 %d/%d"
          % (spread3, top_pred, top_cnt, 120))
    print("  预测命中的 gold 分布:", match_dist)

    print("== B 插入位置（3 元素 [4,5,4]，插入 9）==")
    for p in (1, 2, 3):
        d = per_ins[p]
        print("  插入为第 %d 个: %2d/40 = %5.1f%%  gold=%s"
              % (p, d["exact"], 100 * d["rate"], d["gold"]))
    print("  spread %.1fpp" % spread_ins)

    print("== C 5 元素（长度外推，诊断项）==")
    for p in range(1, 6):
        d = per_pos5[p]
        print("  删第 %d 个: %2d/40 = %5.1f%%  gold=%s"
              % (p, d["exact"], 100 * d["rate"], d["gold"]))

    print("== D H2 列表措辞变体 ==")
    for k, v in var_res.items():
        print("  %-8s pred=%-8r ok=%s" % (k, v["pred"], v["ok"]))

    print()
    print("VERDICT:", verdict)
    print(reading)
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
