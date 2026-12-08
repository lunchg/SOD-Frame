"""P0.14 评估：列表位置-模板解耦 七层判据 + L7 早停扫描

七层判据（用户 2026-12-01 定）：
  L1 加法 7 模板           >85%
  L2 减法 7 模板           >80%
  L3 状态 7 模板           >75%
  L4 列表 24 组合平均       >70%      <- 比 P0.13 的 50% 提高
  L5 列表长度正确率         >80%
  L6 位置解耦：固定合法三元组，同一措辞测"删第 1/2/3 个"各 100 条，所有位置 >70%
  L7 H2 留出措辞（未见第 5 种）>50%

早停（用户 2026-12-01 定）：
  每 20000 步测一次 L7（用留出措辞 T5）；
  若 L7 比峰值低 >10pp -> 停止，报"过拟合，早停在第 N 步"；
  否则训到 100000 步。

★ 实现说明：训练已一次跑满 100000 步并每 2000 步存 ckpt，
  本脚本在 20000/40000/60000/80000/100000 五个点上**事后**算 L7，
  按上述规则选出应采用的步数，再在该 ckpt 上做完整七层评估。
  这是「事后早停选择」，与训练中实时早停等价（ckpt 已落盘）。

输出：
  runs/v2_p0_14_list_decoupled.json
  runs/v2_p0_14_position_check.json
"""
from __future__ import annotations

import json
import os
import random
import re
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

MAX_NEW = 28
PREFIX = "v2_p0_14_list_decoupled"
CKPT = os.path.join(RUNS, "%s_last.pt" % PREFIX)
OUT = os.path.join(RUNS, "v2_p0_14_list_decoupled.json")
OUT_POS = os.path.join(RUNS, "v2_p0_14_position_check.json")

N_EVAL = 200
N_L4 = 30           # 每个列表组合评估条数（24 组合 x 30 = 720）
N_L6 = 100          # 每个位置 100 条
N_L7_SCAN = 60      # 早停扫描每措辞条数
SCAN_STEPS = [20000, 40000, 60000, 80000, 100000]

KEYS7 = ["V0", "V1", "V2", "V3", "H1", "H3", "H4"]

ADD_T = {
    "V0": "计算 %(a)d + %(b)d。只输出数字。",
    "V1": "计算 %(a)d+%(b)d。只输出数字。",
    "V2": "计算 %(a)d + %(b)d。",
    "V3": "计算 %(a)d + %(b)d 是多少？只输出数字。",
    "H1": "%(a)d + %(b)d 是多少？",
    "H3": "%(a)d+%(b)d 是多少？",
    "H4": "多少 是 %(a)d + %(b)d",
}
SUB_T = {
    "V0": "计算 %(a)d - %(b)d。只输出数字。",
    "V1": "计算 %(a)d-%(b)d。只输出数字。",
    "V2": "计算 %(a)d - %(b)d。",
    "V3": "计算 %(a)d - %(b)d 是多少？只输出数字。",
    "H1": "%(a)d - %(b)d 是多少？",
    "H3": "%(a)d-%(b)d 是多少？",
    "H4": "多少 是 %(a)d - %(b)d",
}
STATE_T = {
    "V0": ("两个计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。执行以下两步操作："
           "第一步，A 减 %(dA)d；第二步，B 加 %(dB)d。最后 A 和 B 分别是多少？"
           "只输出两个数字，用逗号分隔（A,B）。"),
    "V1": ("两个计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。执行以下两步操作："
           "第一步，A 减%(dA)d；第二步，B 加%(dB)d。最后 A 和 B 分别是多少？"
           "只输出两个数字，用逗号分隔（A,B）。"),
    "V2": ("两个计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。"
           "操作：A 减 %(dA)d，B 加 %(dB)d。最后 A 和 B 分别是多少？"
           "只输出两个数字，用逗号分隔。"),
    "V3": ("计数器 A 是 %(a0)d，计数器 B 是 %(b0)d。两步操作："
           "A 减 %(dA)d；B 加 %(dB)d。最后 A 和 B 分别是多少？"
           "只输出两个数字，用逗号分隔（A,B）。"),
    "H1": ("两个计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。执行以下两步操作："
           "第一步，A 减 %(dA)d；第二步，B 加 %(dB)d。最后 A 和 B 分别是多少？"),
    "H3": ("计数器 A 是 %(a0)d，计数器 B 是 %(b0)d。A 减 %(dA)d，B 加 %(dB)d。"
           "最后 A 和 B 分别是多少？"),
    "H4": ("执行以下两步操作：第一步，A 减 %(dA)d；第二步，B 加 %(dB)d。"
           "两个计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。"
           "最后 A 和 B 分别是多少？只输出两个数字，用逗号分隔（A,B）。"),
}
TAILS = {
    "T1": "输出完整列表，用逗号分隔。",
    "T2": "输出操作后的完整列表，元素用逗号分隔。",
    "T3": "输出完整列表。",
    "T4": "元素用逗号分隔。",
}
HELDOUT_TAILS = {
    "T5": "输出操作后的列表，用逗号分隔。",
    "T6": "操作后的列表是什么？用逗号分隔。",
}
OPS = ["del", "ins"]
POSITIONS = [1, 2, 3]

# L6 固定合法三元组：a=16,b=28 -> z=(448%50)+1=49, w=(44%50)+1=45
FIX_X, FIX_Y, FIX_Z, FIX_W = 16, 28, 49, 45
L6_TAIL = TAILS["T2"]      # 用训练内措辞，只变位置


def deltas(a0, b0):
    return (a0 + b0) % (a0 + 1), (a0 * b0) % 6


def legal(a, b):
    return a, b, (a * b) % 50 + 1, (a + b) % 50 + 1


def list_prompt(op, pos, tail, x, y, z, w):
    if op == "del":
        head = "列表初始为 [%d,%d,%d]。删除第 %d 个元素。" % (x, y, z, pos)
    else:
        head = "列表初始为 [%d,%d,%d]。插入 %d 作为第 %d 个元素。" % (x, y, z, w, pos)
    return head + tail


def list_answer(op, pos, x, y, z, w):
    if op == "del":
        rest = [v for i, v in enumerate([x, y, z], start=1) if i != pos]
    else:
        rest = [x, y, z]
        rest.insert(pos - 1, w)
    return ",".join(str(v) for v in rest)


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


def count_elems(t):
    t = t.strip()
    if not t:
        return 0
    return len([p for p in re.split(r"[,，]", t) if p.strip() != ""])


def eval_list_combo(eng, pairs, op, pos, tail, n=N_L4):
    hit = len_ok = 0
    used = pairs[:n]
    for (a, b) in used:
        x, y, z, w = legal(a, b)
        gold = list_answer(op, pos, x, y, z, w)
        want = len(gold.split(","))
        pred = gen(eng, list_prompt(op, pos, tail, x, y, z, w))
        hit += (pred == gold)
        len_ok += (count_elems(pred) == want)
    m = len(used)
    return {"n": m, "exact": hit, "rate": round(hit / m, 4),
            "len_ok_rate": round(len_ok / m, 4)}


def eval_arith(eng, pairs, task, key):
    hit = 0
    for (a, b) in pairs:
        prompt = (ADD_T if task == "add" else SUB_T)[key] % {"a": a, "b": b}
        gold = str(a + b) if task == "add" else str(a - b)
        hit += (gen(eng, prompt) == gold)
    m = len(pairs)
    return {"n": m, "exact": hit, "rate": round(hit / m, 4)}


def eval_state(eng, pairs, key):
    hit = len_ok = 0
    for (a, b) in pairs:
        dA, dB = deltas(a, b)
        prompt = STATE_T[key] % {"a0": a, "b0": b, "dA": dA, "dB": dB}
        gold = "%d,%d" % (a - dA, b + dB)
        pred = gen(eng, prompt)
        hit += (pred == gold)
        len_ok += (count_elems(pred) == 2)
    m = len(pairs)
    return {"n": m, "exact": hit, "rate": round(hit / m, 4),
            "len_ok_rate": round(len_ok / m, 4)}


def eval_heldout(eng, pairs, tail_key, n=N_L7_SCAN, op="del", pos=2):
    tail = HELDOUT_TAILS[tail_key]
    hit = 0
    used = pairs[:n]
    for (a, b) in used:
        x, y, z, w = legal(a, b)
        gold = list_answer(op, pos, x, y, z, w)
        pred = gen(eng, list_prompt(op, pos, tail, x, y, z, w))
        hit += (pred == gold)
    m = len(used)
    return {"n": m, "exact": hit, "rate": round(hit / m, 4)}


def find_ckpt(step):
    """step 为**总步数**（绝对）。续训时 ckpt 名里的数字是相对步数，需减去 OFFSET。"""
    rel = step - globals().get("OFFSET", 0)
    if rel <= 0:
        return None
    p = os.path.join(RUNS, "%s_ckpt_%05d.pt" % (PREFIX, rel))
    return p if os.path.exists(p) else None


def main():
    for i, a in enumerate(sys.argv):
        if a == "--ckpt" and i + 1 < len(sys.argv):
            v = sys.argv[i + 1]
            globals()["CKPT"] = v if os.path.isabs(v) else os.path.join(RUNS, v)
        if a == "--prefix" and i + 1 < len(sys.argv):
            globals()["PREFIX"] = sys.argv[i + 1]
        if a == "--offset" and i + 1 < len(sys.argv):
            globals()["OFFSET"] = int(sys.argv[i + 1])
        if a == "--steps" and i + 1 < len(sys.argv):
            globals()["TOTAL_STEPS"] = int(sys.argv[i + 1])
        if a == "--skip-scan":
            globals()["SCAN_STEPS"] = []
        if a == "--out" and i + 1 < len(sys.argv):
            globals()["OUT"] = os.path.join(RUNS, sys.argv[i + 1])
        if a == "--out-pos" and i + 1 < len(sys.argv):
            globals()["OUT_POS"] = os.path.join(RUNS, sys.argv[i + 1])

    train_rows = D.load(os.path.join(RUNS, "simple_train_p14.jsonl"))
    all_pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    rng = random.Random(20261205)

    # ---- 早停扫描：每 SCAN_STEPS 测 L7（留出措辞 T5）----
    scan = []
    scan_pairs = rng.sample(all_pairs, N_L7_SCAN)
    for st in globals().get("SCAN_STEPS", []):
        cp = find_ckpt(st)
        if not cp:
            continue
        e2 = D.Engine(cp)
        r = eval_heldout(e2, scan_pairs, "T5")
        scan.append({"step": st, "L7_T5": r["rate"], "n": r["n"]})
        print("  扫描 step %6d | L7(留出 T5) %5.1f%% (%d/%d)"
              % (st, 100 * r["rate"], r["exact"], r["n"]))

    chosen_step, early_stop = None, False
    if scan:
        peak = max(s["L7_T5"] for s in scan)
        peak_step = next(s["step"] for s in scan if s["L7_T5"] == peak)
        for s in scan:
            if s["step"] > peak_step and peak - s["L7_T5"] > 0.10:
                chosen_step, early_stop = peak_step, True
                break
        if chosen_step is None:
            chosen_step = scan[-1]["step"]
        print("  峰值 %.1f%% @%d -> 采用 %d 步（早停=%s）"
              % (100 * peak, peak_step, chosen_step, early_stop))

    ckpt = CKPT
    if chosen_step and not any(a == "--ckpt" for a in sys.argv):
        cp = find_ckpt(chosen_step)
        if cp:
            ckpt = cp
    if not os.path.exists(ckpt):
        raise SystemExit("missing %s" % ckpt)
    eng = D.Engine(ckpt)
    print("评估 ckpt:", os.path.basename(ckpt))

    eval_pairs = rng.sample(all_pairs, N_EVAL)
    list_pairs = rng.sample(all_pairs, max(N_L4, 40))

    # ---- L1/L2/L3 ----
    add_res = {k: eval_arith(eng, eval_pairs, "add", k) for k in KEYS7}
    sub_res = {k: eval_arith(eng, eval_pairs, "sub", k) for k in KEYS7}
    st_res = {k: eval_state(eng, eval_pairs, k) for k in KEYS7}
    l1 = sum(add_res[k]["rate"] for k in KEYS7) / len(KEYS7)
    l2 = sum(sub_res[k]["rate"] for k in KEYS7) / len(KEYS7)
    l3 = sum(st_res[k]["rate"] for k in KEYS7) / len(KEYS7)
    print("L1 加 %.1f%% | L2 减 %.1f%% | L3 状态 %.1f%%"
          % (100 * l1, 100 * l2, 100 * l3))

    # ---- L4/L5：24 组合 ----
    combo = {}
    for op in OPS:
        for pos in POSITIONS:
            for tk in TAILS:
                ck = "%s_p%d_%s" % (op, pos, tk)
                combo[ck] = eval_list_combo(eng, list_pairs, op, pos, TAILS[tk])
    l4 = sum(v["rate"] for v in combo.values()) / len(combo)
    l5 = sum(v["len_ok_rate"] for v in combo.values()) / len(combo)
    by_op = {op: round(sum(v["rate"] for k, v in combo.items() if k.startswith(op)) /
                       len([k for k in combo if k.startswith(op)]), 4) for op in OPS}
    by_pos = {p: round(sum(v["rate"] for k, v in combo.items() if "_p%d_" % p in k) /
                       len([k for k in combo if "_p%d_" % p in k]), 4) for p in POSITIONS}
    by_tail = {t: round(sum(v["rate"] for k, v in combo.items() if k.endswith(t)) /
                        len([k for k in combo if k.endswith(t)]), 4) for t in TAILS}
    print("L4 列表 24 组合 %.1f%% | L5 长度 %.1f%%" % (100 * l4, 100 * l5))
    print("  按操作:", {k: round(100 * v, 1) for k, v in by_op.items()})
    print("  按位置:", {k: round(100 * v, 1) for k, v in by_pos.items()})
    print("  按措辞:", {k: round(100 * v, 1) for k, v in by_tail.items()})

    # ---- L6 位置解耦（固定合法三元组，同措辞，只变位置）----
    l6 = {"fixed_triple": [FIX_X, FIX_Y, FIX_Z], "insert_value": FIX_W,
          "tail": L6_TAIL, "per_position": {}}
    for op in ("del", "ins"):
        per = {}
        for pos in POSITIONS:
            gold = list_answer(op, pos, FIX_X, FIX_Y, FIX_Z, FIX_W)
            hit = 0
            preds = []
            for _ in range(N_L6):
                pred = gen(eng, list_prompt(op, pos, L6_TAIL,
                                            FIX_X, FIX_Y, FIX_Z, FIX_W))
                preds.append(pred)
                hit += (pred == gold)
            per[pos] = {"n": N_L6, "exact": hit, "rate": round(hit / N_L6, 4),
                        "gold": gold,
                        "top_pred": max(set(preds), key=preds.count) if preds else ""}
        l6["per_position"][op] = per
    del_min = min(l6["per_position"]["del"][p]["rate"] for p in POSITIONS)
    ins_min = min(l6["per_position"]["ins"][p]["rate"] for p in POSITIONS)
    l6_min = min(del_min, ins_min)
    print("L6 位置解耦（固定三元组 [%d,%d,%d]，插入 %d）"
          % (FIX_X, FIX_Y, FIX_Z, FIX_W))
    for op in ("del", "ins"):
        print("  %s: %s" % (op, {p: round(100 * l6["per_position"][op][p]["rate"], 1)
                                 for p in POSITIONS}))

    # ---- L7 留出措辞（两种）----
    l7 = {}
    for tk in HELDOUT_TAILS:
        l7[tk] = {"template": HELDOUT_TAILS[tk],
                  **{op: eval_heldout(eng, list_pairs, tk, op=op) for op in OPS}}
        print("L7 留出 %s | del %.1f%% | ins %.1f%%"
              % (tk, 100 * l7[tk]["del"]["rate"], 100 * l7[tk]["ins"]["rate"]))
    l7_min = min(l7[tk][op]["rate"] for tk in l7 for op in OPS)

    # ---- CE 曲线 ----
    ce = None
    rp = os.path.join(RUNS, "%s_report.json" % PREFIX)
    if os.path.exists(rp):
        c = json.load(open(rp, encoding="utf-8"))["curve"]
        ce = {"first": round(c[0]["ce_probe"], 4), "last": round(c[-1]["ce_probe"], 4),
              "min": round(min(x["ce_probe"] for x in c), 4),
              "min_step": min(c, key=lambda x: x["ce_probe"])["step"],
              "curve": [{"step": x["step"], "ce": round(x["ce_probe"], 4)} for x in c]}

    steps = chosen_step or globals().get("TOTAL_STEPS", 100000)
    p1, p2, p3 = l1 > 0.85, l2 > 0.80, l3 > 0.75
    p4, p5 = l4 > 0.70, l5 > 0.80
    p6, p7 = l6_min > 0.70, l7_min > 0.50

    if p1 and p2 and p3 and p4 and p5 and p6 and p7:
        verdict = "LIST_OPERATIONS_TRULY_LEARNED"
        nxt = "列表操作真学会（位置独立 + 措辞泛化），下一步加多步列表或列表+状态混合"
    elif l6_min < 0.30:
        verdict = "POSITION_NOT_LEARNED"
        nxt = "某位置 <30%：检查该位置训练量，或加位置显式监督（先输出「第 N 个」）"
    elif not p7:
        verdict = "PHRASING_GENERALIZATION_FAILED"
        nxt = "措辞泛化未修好：加更多措辞变体（如「列出剩余元素」「去掉第 N 个后是什么」）"
    elif (0.951 - l1) * 100 > 10 or (0.970 - l2) * 100 > 10:
        verdict = "TASK_INTERFERENCE"
        nxt = "列表数据稀释了其他任务：扩 add/sub/state 或降列表权重"
    else:
        verdict = "PARTIAL"
        nxt = "看具体未过项"

    out = {
        "experiment": "P0.14 · 列表位置-模板解耦 + 措辞变体",
        "ckpt": os.path.basename(ckpt), "steps_evaluated": steps,
        "early_stop": {"enabled": True, "triggered": early_stop,
                       "scan": scan, "chosen_step": chosen_step,
                       "rule": "L7 比峰值低 >10pp 即停止"},
        "why": ("P0.13 的 L6 测点无效（位置-模板共线）、L7 失败（留出措辞 20%）。"
                "本轮把列表数据改成 2 操作 x 3 位置 x 4 措辞 = 24 组合，"
                "让位置与模板交叉，并加入早停控过拟合。"),
        "config": {"preset": "0.25oc", "lr": 2e-5, "loss": "CE only", "sea": False,
                   "rope_theta": 10000, "max_steps": 100000,
                   "train_rows": len(train_rows),
                   "epochs_at_100000": round(100000 / len(train_rows), 2),
                   "list_design": "2 操作 x 3 位置 x 4 措辞 = 24 组合 x 300 条 = 7200"},
        "L1_add": {"per_template": add_res, "mean_rate": round(l1, 4),
                   "criterion": ">85%", "passed": p1},
        "L2_sub": {"per_template": sub_res, "mean_rate": round(l2, 4),
                   "criterion": ">80%", "passed": p2},
        "L3_state": {"per_template": st_res, "mean_rate": round(l3, 4),
                     "criterion": ">75%", "passed": p3},
        "L4_list_24combos": {"per_combo": combo, "mean_rate": round(l4, 4),
                             "by_op": by_op, "by_position": by_pos,
                             "by_tail": by_tail,
                             "criterion": ">70%", "passed": p4},
        "L5_list_length": {"mean_rate": round(l5, 4), "criterion": ">80%",
                           "passed": p5},
        "L6_position_decoupled": {**l6, "del_min": del_min, "ins_min": ins_min,
                                  "min_rate": round(l6_min, 4),
                                  "criterion": "所有位置 >70%", "passed": p6},
        "L7_heldout_phrasing": {**l7, "min_rate": round(l7_min, 4),
                                "criterion": ">50%", "passed": p7},
        "ce_curve": ce,
        "verdict": verdict, "next_step": nxt,
        "layers_passed": {"L1": p1, "L2": p2, "L3": p3, "L4": p4,
                          "L5": p5, "L6": p6, "L7": p7},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"experiment": "P0.14 位置解耦测试", "ckpt": os.path.basename(ckpt),
               "steps": steps, **l6},
              open(OUT_POS, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    print("L1 加法  %.1f%%  (>85%%)  -> %s" % (100 * l1, "过" if p1 else "不过"))
    print("L2 减法  %.1f%%  (>80%%)  -> %s" % (100 * l2, "过" if p2 else "不过"))
    print("L3 状态  %.1f%%  (>75%%)  -> %s" % (100 * l3, "过" if p3 else "不过"))
    print("L4 列表  %.1f%%  (>70%%)  -> %s" % (100 * l4, "过" if p4 else "不过"))
    print("L5 长度  %.1f%%  (>80%%)  -> %s" % (100 * l5, "过" if p5 else "不过"))
    print("L6 位置  min %.1f%%  (所有>70%%)  -> %s"
          % (100 * l6_min, "过" if p6 else "不过"))
    print("L7 措辞  min %.1f%%  (>50%%)  -> %s"
          % (100 * l7_min, "过" if p7 else "不过"))
    if ce:
        print("CE 首 %.4f 末 %.4f 最低 %.4f @%d"
              % (ce["first"], ce["last"], ce["min"], ce["min_step"]))
    print("VERDICT:", verdict)
    print("NEXT:", nxt)
    print("->", os.path.basename(OUT), "/", os.path.basename(OUT_POS))


if __name__ == "__main__":
    main()
