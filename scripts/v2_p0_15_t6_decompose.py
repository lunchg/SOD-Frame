"""P0.15 · T6 问句式插入失败拆层诊断（不训练，只读前向）

背景：P0.15 完整评估里
  L6 插入（训练措辞 T2）1/2/3 = 100/100/100
  L7 插入 T5 = 77.5%，T6 = 30.0%（list_only 37.5%）
T6 = 「操作后的列表是什么？用逗号分隔。」（问句式，训练中从未出现）。

四个问题：
  Q1 T6 下插入 1/2/3 的列表长度分布：少一个元素(3) / 生成了但错(4 但元素错) / 格式错
  Q2 EOS 落在第几个 token（与 T5 同型措辞对比，是否提前）
  Q3 逐 token 首个错误位置：第一个元素就错，还是最后一个元素错
  Q4 list_only 37.5% 的归因：操作识别错（把插入当删除）还是列表计算错

判据（用户 2026-12-03 定）：
  少生成一个元素 -> 靶子是输出长度/EOS，修长度监督
  生成了但元素错 -> 靶子是操作识别，修措辞->操作映射
  格式错         -> 靶子是前缀格式（但 list_only 37.5% 已排除纯前缀格式）

输出 runs/v2_p0_15_t6_decompose.json
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

# 复用 P0.15 评估的 prompt/gold 定义，保证测点一致
_spec = importlib.util.spec_from_file_location(
    "E15", os.path.join(ROOT, "scripts", "v2_p0_15_eval.py"))
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

CKPT = os.path.join(RUNS, "v2_p0_15_insert_sup_last.pt")
OUT = os.path.join(RUNS, "v2_p0_15_t6_decompose.json")
MAX_NEW = 32
N = 100
SEED = 20261206

LIST_RE = re.compile(r"^\d+(,\d+)*$")


def gen_ids(eng, prompt, max_new=MAX_NEW):
    """返回 (text, n_tokens, hit_max)。n_tokens = EOS 前的生成 token 数。"""
    with torch.no_grad():
        cur = list(eng.encode(prompt) + [eng.eos])
        out = []
        for _ in range(max_new):
            lg = eng.model(torch.tensor([cur], device="cuda"))
            nx = int(lg[0, -1].argmax())
            if nx == eng.eos:
                return eng.decode(out).strip(), len(out), False
            out.append(nx)
            cur.append(nx)
    return eng.decode(out).strip(), len(out), True


def split_list(t, op):
    t = t.strip()
    if op == "ins" and "，" in t:
        t = t.split("，", 1)[1]
    return t.strip()


def classify(op, pos, x, y, z, w, pred):
    """把一个预测归类；返回 dict（含长度、是否删除混淆、首个错误位置）。"""
    gold_full, gold_list = E.list_answer(op, pos, x, y, z, w)
    prefix = E.INS_PREFIX % pos
    pred_list = split_list(pred, op)
    nums = None
    if LIST_RE.match(pred_list):
        nums = [int(v) for v in pred_list.split(",")]
    want = [int(v) for v in gold_list.split(",")]
    # 各种混淆目标
    del_list = [v for i, v in enumerate([x, y, z], start=1) if i != pos]
    no_insert = [x, y, z]
    # 首个错误位置（字符级；gold 为参照）
    first = None
    if pred == gold_full:
        first = "none"
    else:
        n = min(len(pred), len(gold_full))
        i = 0
        while i < n and pred[i] == gold_full[i]:
            i += 1
        if i < len(prefix):
            first = "prefix"
        elif i == len(gold_full) and len(pred) > len(gold_full):
            first = "extra_after_end"
        else:
            rel = i - len(prefix)
            # 第几个元素（1 基）
            elem = gold_list[:rel].count(",") + 1 if rel < len(gold_list) else 4
            first = "elem%d" % min(elem, 4)
    cls = "other"
    if pred == gold_full:
        cls = "exact"
    elif nums is not None:
        if nums == want:
            cls = "list_only_prefix_broken"
        elif len(nums) == 3 and nums == no_insert:
            cls = "len3_no_insert"          # 插入被忽略，输出原三元素
        elif len(nums) == 3:
            cls = "len3_other"              # 少一个元素，但也不是原列表
        elif len(nums) == 2 and nums == del_list:
            cls = "len2_deletion"           # 把插入当成删除
        elif len(nums) == 4:
            cls = "len4_wrong"              # 长度对、元素错
        else:
            cls = "len%d_other" % len(nums)
    else:
        cls = "format"                      # 非列表格式
    # ---- 细分：插入值 w 的位置/存在性（只对可解析列表）----
    sub = None
    if nums is not None:
        w_ok_pos = len(nums) == 4 and nums[pos - 1] == w
        w_any = w in nums
        ms_ok = sorted(nums) == sorted(want)
        if ms_ok:
            sub = "multiset_ok_order_wrong"
        elif w_ok_pos:
            sub = "w_at_right_pos_other_elem_wrong"
        elif w_any:
            sub = "w_present_wrong_pos"
        else:
            sub = "w_missing"
    # ---- 前缀错误类型 ----
    pref_err = None
    if not pred.startswith(prefix):
        head = pred[:14]
        if "插入第" in head:
            m = re.search(r"插入第\s*([0-9]+)\s*个", head)
            pref_err = ("wrong_n: %s -> %s" % (pos, m.group(1))) if m else "prefix_text_other"
        elif "插入" in head:
            pref_err = "partial_insert"
        else:
            pref_err = "missing_prefix"
    return {"gold": gold_full, "pred": pred, "cls": cls, "n": (len(nums) if nums is not None else None),
            "nums": nums, "want": want, "first": first, "prefix_ok": pred.startswith(prefix),
            "sub": sub, "prefix_err": pref_err}


def summarize(rows):
    n = len(rows)
    exact = sum(r["cls"] == "exact" for r in rows)
    list_only = sum(r["cls"] in ("exact", "list_only_prefix_broken") for r in rows)
    prefix_ok = sum(r["prefix_ok"] for r in rows)
    lens = {}
    for r in rows:
        k = str(r["n"]) if r["n"] is not None else "format"
        lens[k] = lens.get(k, 0) + 1
    cls = {}
    for r in rows:
        cls[r["cls"]] = cls.get(r["cls"], 0) + 1
    first = {}
    for r in rows:
        first[r["first"]] = first.get(r["first"], 0) + 1
    sub = {}
    for r in rows:
        if r.get("sub") and r["cls"] == "len4_wrong":
            sub[r["sub"]] = sub.get(r["sub"], 0) + 1
    perr = {}
    for r in rows:
        if r.get("prefix_err"):
            perr[r["prefix_err"]] = perr.get(r["prefix_err"], 0) + 1
    return {
        "n": n,
        "exact": exact, "exact_rate": round(exact / n, 4),
        "list_only": list_only, "list_only_rate": round(list_only / n, 4),
        "prefix_ok": prefix_ok, "prefix_ok_rate": round(prefix_ok / n, 4),
        "list_len_dist": dict(sorted(lens.items())),
        "class_dist": dict(sorted(cls.items(), key=lambda kv: -kv[1])),
        "first_error_dist": dict(sorted(first.items(), key=lambda kv: -kv[1])),
        "len4_sub_dist": dict(sorted(sub.items(), key=lambda kv: -kv[1])),
        "prefix_error_dist": dict(sorted(perr.items(), key=lambda kv: -kv[1])),
    }


def main():
    torch.manual_seed(SEED)
    eng = D.Engine(CKPT)
    eng.model.eval()
    rng = __import__("random").Random(SEED)
    pairs = rng.sample([(a, b) for a in range(1, 51) for b in range(1, 51)], N)

    conds = {}
    raw = {}
    for tk, tail in (("T5", E.HELDOUT_TAILS["T5"]), ("T6", E.HELDOUT_TAILS["T6"])):
        for pos in (1, 2, 3):
            key = "%s_ins_p%d" % (tk, pos)
            rows = []
            for (a, b) in pairs:
                x, y, z, w = E.legal(a, b)
                prompt = E.list_prompt("ins", pos, tail, x, y, z, w)
                pred, ntok, hit_max = gen_ids(eng, prompt)
                r = classify("ins", pos, x, y, z, w, pred)
                r["ntok"] = ntok
                r["hit_max"] = hit_max
                r["prompt"] = prompt
                rows.append(r)
            conds[key] = summarize(rows)
            conds[key]["eos_len"] = {
                "mean": round(sum(r["ntok"] for r in rows) / len(rows), 2),
                "min": min(r["ntok"] for r in rows),
                "max": max(r["ntok"] for r in rows),
                "hit_max_new": sum(r["hit_max"] for r in rows),
                "dist": _hist([r["ntok"] for r in rows]),
            }
            raw[key] = rows
            print("  %-10s exact %.0f%% list_only %.0f%% prefix %.0f%% | len %s | EOS %.1f"
                  % (key, 100 * conds[key]["exact_rate"],
                     100 * conds[key]["list_only_rate"],
                     100 * conds[key]["prefix_ok_rate"],
                     conds[key]["list_len_dist"], conds[key]["eos_len"]["mean"]),
                  flush=True)

    # ---- 按措辞合并（3 个位置 × 100 = 300）----
    by_phrasing = {}
    for tk in ("T5", "T6"):
        merged = []
        for pos in (1, 2, 3):
            merged.extend(raw["%s_ins_p%d" % (tk, pos)])
        by_phrasing[tk] = summarize(merged)
        by_phrasing[tk]["eos_len"] = {
            "mean": round(sum(r["ntok"] for r in merged) / len(merged), 2),
            "min": min(r["ntok"] for r in merged),
            "max": max(r["ntok"] for r in merged),
            "hit_max_new": sum(r["hit_max"] for r in merged),
            "dist": _hist([r["ntok"] for r in merged]),
        }

    t6 = by_phrasing["T6"]
    cls = t6["class_dist"]
    t6n = sum(cls.values())
    def frac(k):
        return round(cls.get(k, 0) / t6n, 4)
    len_issue = frac("len3_no_insert") + frac("len3_other")
    elem_issue = frac("len4_wrong") + frac("len2_deletion")
    fmt_issue = frac("format")
    del_conf = frac("len2_deletion")
    sub = t6["len4_sub_dist"]
    subn = max(1, sum(sub.values()))
    w_bad = round((sub.get("w_missing", 0) + sub.get("w_present_wrong_pos", 0)
                   + sub.get("w_at_right_pos_other_elem_wrong", 0)) / subn, 4)
    if elem_issue >= max(len_issue, fmt_issue) and del_conf < 0.05:
        target = "list_value_computation"
        short = (cls.get("len2_other", 0) + cls.get("len2_deletion", 0)
                 + cls.get("len3_other", 0) + cls.get("len3_no_insert", 0)) / t6n
        pct = lambda k: round(100 * sub.get(k, 0) / max(1, sum(sub.values())), 0)
        len4_total = (cls.get("len4_wrong", 0) + cls.get("exact", 0)
                      + cls.get("list_only_prefix_broken", 0)) / t6n
        one = ("T6 下长度 4 的输出占 %.0f%%（len2/3 仅 %.1f%%），其中 %d/%d 整串对；"
               "删除混淆 %d/%d、原样输出原列表 %d/%d → **操作识别没坏**；"
               "剩下的 len4 错例里「w 在正确位置但其他元素错」%.0f%%、「w 缺失」%.0f%%、"
               "「纯顺序错」%.0f%%、「w 错位」%.0f%% → 靶子是**列表元素取值/复制的稳定性**"
               "（邻近值/截断），次级模式是 %.1f%% 完全省略前缀；"
               "不是『少生成一个元素』，也不是『把插入当删除』。"
               % (100 * len4_total, 100 * short, cls.get("exact", 0), t6n,
                  cls.get("len2_deletion", 0), t6n,
                  cls.get("len3_no_insert", 0), t6n,
                  pct("w_at_right_pos_other_elem_wrong"), pct("w_missing"),
                  pct("multiset_ok_order_wrong"), pct("w_present_wrong_pos"),
                  100 * (t6.get("prefix_error_dist", {}).get("missing_prefix", 0) / t6n)))
    elif len_issue >= max(elem_issue, fmt_issue):
        target = "output_length_eos"
        one = "少生成一个元素为主 → 靶子是输出长度/EOS，修长度监督"
    elif elem_issue >= max(len_issue, fmt_issue):
        target = "operation_recognition"
        one = "生成了但元素错为主 → 靶子是操作识别，修措辞→操作映射"
    else:
        target = "prefix_format"
        one = "格式错为主 → 靶子是前缀格式（list_only 已排除纯前缀问题）"

    out = {
        "experiment": "P0.15 T6 问句式插入失败拆层诊断（只读）",
        "ckpt": os.path.basename(CKPT), "n_per_condition": N,
        "conditions": conds,
        "by_phrasing": by_phrasing,
        "Q1_list_length_dist_T6": {k: conds["T6_ins_p%d" % k]["list_len_dist"] for k in (1, 2, 3)},
        "Q2_eos_position": {"T5": by_phrasing["T5"]["eos_len"],
                            "T6": by_phrasing["T6"]["eos_len"]},
        "Q3_first_error": {"T5": by_phrasing["T5"]["first_error_dist"],
                           "T6": by_phrasing["T6"]["first_error_dist"]},
        "Q4_attribution": {
            "T6_class_dist": cls,
            "len3_frac": len_issue, "element_wrong_frac": elem_issue,
            "format_frac": fmt_issue,
            "operation_confusion_deletion_frac": frac("len2_deletion"),
            "no_insert_frac": frac("len3_no_insert"),
            "len4_sub_dist_T6": sub,
            "prefix_error_dist_T6": t6["prefix_error_dist"],
            "target": target,
        },
        "attribution_one_line": one,
        "examples": {k: raw[k][:5] for k in raw},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    print("T5 合并: exact %.1f%% list_only %.1f%% | T6 合并: exact %.1f%% list_only %.1f%%"
          % (100 * by_phrasing["T5"]["exact_rate"], 100 * by_phrasing["T5"]["list_only_rate"],
             100 * by_phrasing["T6"]["exact_rate"], 100 * by_phrasing["T6"]["list_only_rate"]))
    print("T6 长度分布:", by_phrasing["T6"]["list_len_dist"])
    print("T6 类别:", t6)
    print("归因:", target, "|", one)
    print("->", os.path.basename(OUT))


def _hist(vals):
    """短长度直方图：0-5 单列，6-10 合并，11+ 合并。"""
    d = {}
    for v in vals:
        k = str(v) if v <= 5 else ("6-10" if v <= 10 else "11+")
        d[k] = d.get(k, 0) + 1
    return dict(sorted(d.items(), key=lambda kv: (len(kv[0]), kv[0])))


if __name__ == "__main__":
    main()
