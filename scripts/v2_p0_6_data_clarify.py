"""检查 2：数据量澄清 + ckpt 来源确认（不训练）

回答两件事：
  A. 当前加法数据的真实规模：条数、唯一组合、操作数范围、答案覆盖、
     分布均匀性、对 2500 空间的覆盖率
  B. 12000 步 ckpt 是「过冲前（6800）」还是「回稳后（12000）」，
     以及对应的严格留出准确率

输出 runs/v2_p0_6_data_clarify.json
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from collections import Counter

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

TRAIN = os.path.join(RUNS, "simple_train_add.jsonl")
DEV = os.path.join(RUNS, "simple_dev_add.jsonl")


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def pair_of(row):
    body = row["prompt"].split("计算")[1].split("。")[0]
    a, b = [int(x.strip()) for x in body.split("+")]
    return a, b


def describe(rows, name, lo, hi):
    pairs = [pair_of(r) for r in rows]
    A = [a for a, _ in pairs]
    B = [b for _, b in pairs]
    sums = Counter(int(r["answer"]) for r in rows)
    upairs = set(pairs)
    space = (hi - lo + 1) ** 2
    span = hi - lo + 1

    # 操作数覆盖：每个操作数出现次数
    ca = Counter(A)
    cb = Counter(B)
    missing_a = [v for v in range(lo, hi + 1) if v not in ca]
    missing_b = [v for v in range(lo, hi + 1) if v not in cb]

    per_cell = Counter(pairs)
    dup = sum(c - 1 for c in per_cell.values() if c > 1)

    # 分布均匀性：答案出现次数的 CV（越小越均匀）
    vals = list(sums.values())
    top_share = round(max(vals) / len(rows), 4)

    return {
        "name": name,
        "rows": len(rows),
        "unique_pairs": len(upairs),
        "duplicate_rows": dup,
        "operand_a": {"min": min(A), "max": max(A), "distinct": len(set(A)),
                      "missing_values": missing_a},
        "operand_b": {"min": min(B), "max": max(B), "distinct": len(set(B)),
                      "missing_values": missing_b},
        "operand_domain": "%d-%d x %d-%d" % (min(A), max(A), min(B), max(B)),
        "sum_space": {
            "distinct_sums": len(sums),
            "min_sum": min(int(r["answer"]) for r in rows),
            "max_sum": max(int(r["answer"]) for r in rows),
            "top1_sum": sums.most_common(1)[0],
            "top1_share": top_share,
            "mean_count_per_sum": round(statistics.mean(vals), 2),
            "stdev_count_per_sum": round(statistics.pstdev(vals), 2),
        },
        "coverage": {
            "space_size": space,
            "covered": len(upairs),
            "coverage_pct": round(100 * len(upairs) / space, 1),
            "span_assumed": "%d..%d" % (lo, hi),
        },
    }


def ce_timeline():
    """从两个 report 拼出完整的 CE 时间线（4800 段 + 续训段）。"""
    pts = []
    p1 = os.path.join(RUNS, "v2_p0_6_add_only_report.json")
    if os.path.exists(p1):
        rep = json.load(open(p1, encoding="utf-8"))
        for c in rep["curve"]:
            pts.append({"total_step": c["step"], "ce": round(c["ce_probe"], 4),
                        "run": "p0_6 (0->4800)"})
    p2 = os.path.join(RUNS, "v2_p0_6_add_long_report.json")
    if os.path.exists(p2):
        rep = json.load(open(p2, encoding="utf-8"))
        for c in rep["curve"]:
            pts.append({"total_step": 4800 + c["step"],
                        "ce": round(c["ce_probe"], 4),
                        "run": "p0_6c (+7200 continuation)"})
    return pts


def main():
    tr = load(TRAIN)
    dv = load(DEV)

    # 数据实际域：从数据推出，不预设
    allp = [pair_of(r) for r in tr] + [pair_of(r) for r in dv]
    lo = min(min(a, b) for a, b in allp)
    hi = max(max(a, b) for a, b in allp)

    train_d = describe(tr, "simple_train_add.jsonl", lo, hi)
    dev_d = describe(dv, "simple_dev_add.jsonl", lo, hi)

    # dev 与 train 的重叠
    tset = set(pair_of(r) for r in tr)
    dov = [p for p in (pair_of(r) for r in dv) if p in tset]

    pts = ce_timeline()
    min_pt = min(pts, key=lambda x: x["ce"]) if pts else None
    last_pt = pts[-1] if pts else None

    # 6800 步那个最低点（续训相对步 2000 -> 总计 6800? 按实际数据算）
    # 实际：续训曲线里 ce 最低点 + 4800
    overshoot_pt = None
    for p in pts:
        if p["run"].startswith("p0_6c") and p["ce"] < 0.05:
            overshoot_pt = p

    # 严格留出收确率（已由 v2_p0_6c_heldout.json 算出）
    ho_p = os.path.join(RUNS, "v2_p0_6c_heldout.json")
    ho = json.load(open(ho_p, encoding="utf-8")) if os.path.exists(ho_p) else None
    ht_p = os.path.join(RUNS, "v2_p0_6_heldout_test.json")
    ht = json.load(open(ht_p, encoding="utf-8")) if os.path.exists(ht_p) else None

    ckpt_info = {
        "ckpt_file": "v2_p0_6_add_long_last.pt",
        "saved_total_step": 12000,
        "saved_ce_probe": last_pt["ce"] if last_pt else None,
        "min_ce_during_run": min_pt["ce"] if min_pt else None,
        "min_ce_at_step": min_pt["total_step"] if min_pt else None,
        "ce_rise_after_min": (round(last_pt["ce"] - min_pt["ce"], 4)
                              if last_pt and min_pt else None),
        "answer": "回稳后（12000 步，CE %.4f），不是过冲前的那个点" % last_pt["ce"]
                  if last_pt else "n/a",
        "overshoot_point_saved": False,
        "why_not_saved": ("--save-every 未开启，只有末步写入 _last.pt；"
                          "CE 最低点（约 %d 步 / CE %.4f）没有落盘"
                          % (overshoot_pt["total_step"], overshoot_pt["ce"])
                          if overshoot_pt else
                          "--save-every 未开启，中间点无 ckpt"),
        "strict_heldout_rate": ho["B_dev_heldout"]["rate"] if ho else None,
        "strict_heldout_frac": ("%d/%d" % (ho["B_dev_heldout"]["exact"],
                                           ho["B_dev_heldout"]["n"])) if ho else None,
        "ood_test_rate": ht["G1_in_range_unseen"]["rate"] if ht else None,
        "ood_test_frac": ("%d/%d" % (ht["G1_in_range_unseen"]["exact"],
                                     ht["G1_in_range_unseen"]["n"])) if ht else None,
    }

    # 判据：<600 条 或 只覆盖 1-30
    leans = []
    if train_d["rows"] < 600:
        leans.append("条数 %d < 600" % train_d["rows"])
    if hi <= 30:
        leans.append("操作数只覆盖 1-%d（<30 上限）" % hi)
    need_expand_by_check2 = bool(leans)

    # 启动条件里的第二个门槛
    need_expand_by_start_cond = train_d["rows"] < 1500

    out = {
        "experiment": "P0.6 检查 2 · 数据量澄清 + ckpt 来源确认（不训练）",
        "A_data_scale": {
            "train": train_d,
            "dev": dev_d,
            "dev_overlap_with_train": {
                "dev_rows": len(dv),
                "overlapping": len(dov),
                "heldout": len(dv) - len(dov),
            },
        },
        "B_ckpt_provenance": ckpt_info,
        "ce_timeline": pts,
        "verdicts": {
            "check2_expand_rule": ("需扩数据" if need_expand_by_check2 else "按检查2字面判据不需扩"),
            "check2_reasons": leans or [
                "条数 %d 不 <600" % train_d["rows"],
                "操作数覆盖 1-%d，不只有 1-30" % hi],
            "start_condition_data_gate": ("不满足：%d 条 < 1500 条门槛"
                                          % train_d["rows"] if need_expand_by_start_cond
                                          else "满足：%d 条 >= 1500" % train_d["rows"]),
            "conflict_note": (
                "检查 2 的字面判据（<600 条或只覆盖 1-30）在当前数据上【不触发】扩数据；"
                "但加减法启动条件写的是「数据量 >=1500 条」，600 条不满足。"
                "两条规则在此互相冲突，按保守解读（启动条件）判为需扩数据。"),
        },
        "next_action": ("扩加法到 >=1500 条（覆盖 1-50，最好是完整 2500 组合或其大比例子集），"
                        "重训 12000 步，再测训练集外；过 40% 后启动加减法。"),
    }

    json.dump(out, open(os.path.join(RUNS, "v2_p0_6_data_clarify.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

    print("== A 数据规模 ==")
    for d in (train_d, dev_d):
        print("%-26s rows %-4d uniq %-4d dup %-3d | 操作数 %s | 覆盖 %d/%d = %.1f%%"
              % (d["name"], d["rows"], d["unique_pairs"], d["duplicate_rows"],
                 d["operand_domain"], d["coverage"]["covered"],
                 d["coverage"]["space_size"], d["coverage"]["coverage_pct"]))
        s = d["sum_space"]
        print("   sums %d 种 [%d..%d] top1 %s 占 %.1f%% | 均值 %.2f 标准差 %.2f"
              % (s["distinct_sums"], s["min_sum"], s["max_sum"], s["top1_sum"],
                 100 * s["top1_share"], s["mean_count_per_sum"],
                 s["stdev_count_per_sum"]))
        print("   a 缺值 %s | b 缺值 %s"
              % (d["operand_a"]["missing_values"] or "无",
                 d["operand_b"]["missing_values"] or "无"))
    print("dev 与 train 重叠 %d/%d，严格留出 %d"
          % (len(dov), len(dv), len(dv) - len(dov)))

    print("\n== B ckpt 来源 ==")
    print("ckpt 保存于 12000 步，CE %.4f" % ckpt_info["saved_ce_probe"])
    print("本次训练最低 CE %.4f 出现在 %d 步，之后回升 %.4f"
          % (ckpt_info["min_ce_during_run"], ckpt_info["min_ce_at_step"],
             ckpt_info["ce_rise_after_min"]))
    print("结论:", ckpt_info["answer"])
    print("最低点是否落盘:", "否 —— " + ckpt_info["why_not_saved"])
    print("该 ckpt 严格留出 %s = %.1f%% | 训练集外 %s = %.1f%%"
          % (ckpt_info["strict_heldout_frac"],
             100 * (ckpt_info["strict_heldout_rate"] or 0),
             ckpt_info["ood_test_frac"],
             100 * (ckpt_info["ood_test_rate"] or 0)))

    print("\n== 判定 ==")
    v = out["verdicts"]
    print("检查2字面判据:", v["check2_expand_rule"], v["check2_reasons"])
    print("启动条件数据门槛:", v["start_condition_data_gate"])
    print("冲突说明:", v["conflict_note"])
    print("下一步:", out["next_action"])
    print("-> v2_p0_6_data_clarify.json")


if __name__ == "__main__":
    main()
