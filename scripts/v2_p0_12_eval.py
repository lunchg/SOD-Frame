"""P0.12 评估：加法+减法+状态+列表（最小版）六层判据

六层判据（用户 2026-12-01 定）：
  L1 加法保持    7 模板加法平均   >80%
  L2 减法保持    7 模板减法平均   >75%
  L3 状态保持    7 模板 state 平均 >60%
  L4 列表学会    3 模板列表平均   >50%
  L5 列表长度正确率 输出长度==期望长度比例 >80%
  L6 H2 泛化     四任务各 200 条  >50%（取最小）

分支：
  六层全过 -> 扩列表模板到 7 种（加插入、删中间），4x7x2500≈70000 条，140000 步
  列表 <30%        -> 单独训列表 100000 步验证「列表本身可学」
  长度正确率 <50%  -> 降级到「长度 2 的列表，删除第 2 个」
  加法/减法/状态掉 >10pp -> 四任务干扰，改课程学习

★ 遵守 §0.0 两条硬规则：同时报 CE 与 exact-match 曲线。

输出 runs/v2_p0_12_list_minimal.json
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

MAX_NEW = 24
PREFIX = "v2_p0_12_list_minimal"
CKPT = os.path.join(RUNS, "%s_last.pt" % PREFIX)
OUT = os.path.join(RUNS, "v2_p0_12_list_minimal.json")
CKPT_TAG = "100000 steps"

N_EVAL = 200
N_CURVE = 80
KEYS7 = ["V0", "V1", "V2", "V3", "H1", "H3", "H4"]
KEYS_LIST = ["L0", "L1", "L2"]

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
LIST_T = {
    "L0": ("列表初始为 [%(x)d,%(y)d,%(z)d]。删除第 3 个元素。"
           "输出操作后的完整列表，元素用逗号分隔，例如 3,7,1 或 3,7,1,5。"),
    "L1": ("列表初始为[%(x)d,%(y)d,%(z)d]。删除第3个元素。"
           "输出操作后的完整列表，元素用逗号分隔。"),
    "L2": ("删除第 3 个元素。列表初始为 [%(x)d,%(y)d,%(z)d]。"
           "输出操作后的完整列表，元素用逗号分隔。"),
}
H2 = {
    "add": ("计算 %(a)d + %(b)d 是多少", "arith"),
    "sub": ("计算 %(a)d - %(b)d 是多少", "arith"),
    "state": ("计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。"
              "第一步 A 减 %(dA)d，第二步 B 加 %(dB)d。最后 A 和 B 分别是多少", "state"),
    "list": ("列表初始为 [%(x)d,%(y)d,%(z)d]。删除第 3 个元素。"
             "输出完整列表，元素用逗号分隔。", "list"),
}


def deltas(a0, b0):
    return (a0 + b0) % (a0 + 1), (a0 * b0) % 6


def list_triple(a, b):
    return a, b, (a * b) % 50 + 1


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


def count_elems(text):
    """按逗号切分，统计非空元素个数。"""
    t = text.strip()
    if not t:
        return 0
    parts = [p for p in re.split(r"[,，]", t) if p.strip() != ""]
    return len(parts)


def run(eng, pairs, task, tmpl_key=None, tmpl=None):
    hit = empty = 0
    len_ok = 0
    recs = []
    for a, b in pairs:
        if tmpl is not None:
            kind = H2[task][1]
            if kind == "arith":
                prompt = tmpl % {"a": a, "b": b}
                gold = str(a + b) if task == "add" else str(a - b)
                want = 1
            elif kind == "state":
                dA, dB = deltas(a, b)
                prompt = tmpl % {"a0": a, "b0": b, "dA": dA, "dB": dB}
                gold = "%d,%d" % (a - dA, b + dB)
                want = 2
            else:
                x, y, z = list_triple(a, b)
                prompt = tmpl % {"x": x, "y": y, "z": z}
                gold = "%d,%d" % (x, y)
                want = 2
        else:
            if task in ("add", "sub"):
                prompt = (ADD_T if task == "add" else SUB_T)[tmpl_key] % {"a": a, "b": b}
                gold = str(a + b) if task == "add" else str(a - b)
                want = 1
            elif task == "state":
                dA, dB = deltas(a, b)
                prompt = STATE_T[tmpl_key] % {"a0": a, "b0": b, "dA": dA, "dB": dB}
                gold = "%d,%d" % (a - dA, b + dB)
                want = 2
            else:
                x, y, z = list_triple(a, b)
                prompt = LIST_T[tmpl_key] % {"x": x, "y": y, "z": z}
                gold = "%d,%d" % (x, y)
                want = 2
        pred = gen(eng, prompt)
        ok = pred == gold
        hit += ok
        empty += (pred == "")
        if count_elems(pred) == want:
            len_ok += 1
        if len(recs) < 10:
            recs.append({"prompt": prompt[:76], "gold": gold, "pred": pred,
                         "ok": ok, "elems": count_elems(pred), "want": want})
        # 记录长度正确性用于列表层（单独在下面复用）
    n = len(pairs)
    return {"n": n, "exact": hit, "rate": round(hit / n, 4),
            "empty": empty, "empty_rate": round(empty / n, 4),
            "len_ok": len_ok, "len_ok_rate": round(len_ok / n, 4),
            "samples": recs}


def main():
    for i, a in enumerate(sys.argv):
        if a == "--ckpt" and i + 1 < len(sys.argv):
            v = sys.argv[i + 1]
            globals()["CKPT"] = v if os.path.isabs(v) else os.path.join(RUNS, v)
        if a == "--prefix" and i + 1 < len(sys.argv):
            globals()["PREFIX"] = sys.argv[i + 1]
        if a == "--tag" and i + 1 < len(sys.argv):
            globals()["CKPT_TAG"] = sys.argv[i + 1]
        if a == "--out" and i + 1 < len(sys.argv):
            globals()["OUT"] = os.path.join(RUNS, sys.argv[i + 1])
        if a == "--no-curve":
            globals()["N_CURVE"] = 0

    if not os.path.exists(CKPT):
        raise SystemExit("missing %s" % CKPT)
    eng = D.Engine(CKPT)

    train_rows = D.load(os.path.join(RUNS, "simple_train_asls.jsonl"))
    seen = set()
    for r in train_rows:
        seen |= set(r["prompt"])
    non_digit = sorted(c for c in seen if not c.isdigit())

    all_pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    rng = random.Random(20261205)
    eval_pairs = rng.sample(all_pairs, N_EVAL)

    per = {"add": {}, "sub": {}, "state": {}, "list": {}}
    for task, keys in (("add", KEYS7), ("sub", KEYS7), ("state", KEYS7),
                       ("list", KEYS_LIST)):
        print("== %s ==" % task)
        for k in keys:
            r = run(eng, eval_pairs, task, tmpl_key=k)
            per[task][k] = {kk: vv for kk, vv in r.items() if kk != "samples"}
            print("  %-3s %3d/%-3d = %5.1f%% | 长度正确 %5.1f%% | 空 %4.1f%%"
                  % (k, r["exact"], r["n"], 100 * r["rate"],
                     100 * r["len_ok_rate"], 100 * r["empty_rate"]))
    l1 = sum(per["add"][k]["rate"] for k in KEYS7) / len(KEYS7)
    l2 = sum(per["sub"][k]["rate"] for k in KEYS7) / len(KEYS7)
    l3 = sum(per["state"][k]["rate"] for k in KEYS7) / len(KEYS7)
    l4 = sum(per["list"][k]["rate"] for k in KEYS_LIST) / len(KEYS_LIST)
    l5 = sum(per["list"][k]["len_ok_rate"] for k in KEYS_LIST) / len(KEYS_LIST)

    h2 = {}
    for task in ("add", "sub", "state", "list"):
        tmpl = H2[task][0]
        r = run(eng, eval_pairs, task, tmpl=tmpl)
        h2[task] = {kk: vv for kk, vv in r.items() if kk != "samples"}
        print("H2 %-5s %3d/%-3d = %5.1f%%" % (task, r["exact"], r["n"],
                                              100 * r["rate"]))
    l6 = min(h2[t]["rate"] for t in h2)

    # ---- exact-match 曲线 ----
    em_curve = []
    if globals().get("N_CURVE"):
        files = sorted(f for f in os.listdir(RUNS)
                       if f.startswith(PREFIX + "_ckpt_") and f.endswith(".pt"))
        pts = []
        for f in files:
            try:
                pts.append((int(f.rsplit("_", 1)[1].split(".")[0]), f))
            except (IndexError, ValueError):
                continue
        pts.sort()
        if pts:
            stride = max(1, len(pts) // 9)
            picked = pts[::stride]
            if pts[-1] not in picked:
                picked.append(pts[-1])
            cp = rng.sample(all_pairs, N_CURVE)
            print("== exact-match 曲线（%d/%d ckpt）==" % (len(picked), len(pts)))
            for step, f in picked:
                e2 = D.Engine(os.path.join(RUNS, f))
                ra = run(e2, cp, "add", tmpl_key="V0")["rate"]
                rs = run(e2, cp, "sub", tmpl_key="V0")["rate"]
                rst = run(e2, cp, "state", tmpl_key="V0")["rate"]
                rl = run(e2, cp, "list", tmpl_key="L0")["rate"]
                em_curve.append({"step": step, "add_V0": ra, "sub_V0": rs,
                                 "state_V0": rst, "list_L0": rl,
                                 "mean": round((ra + rs + rst + rl) / 4, 4)})
                print("  %6d | 加 %5.1f%% | 减 %5.1f%% | 状态 %5.1f%% | 列表 %5.1f%%"
                      % (step, 100 * ra, 100 * rs, 100 * rst, 100 * rl))

    ce = None
    rp = os.path.join(RUNS, "%s_report.json" % PREFIX)
    if os.path.exists(rp):
        c = json.load(open(rp, encoding="utf-8"))["curve"]
        ce = {"first": round(c[0]["ce_probe"], 4), "last": round(c[-1]["ce_probe"], 4),
              "min": round(min(x["ce_probe"] for x in c), 4),
              "min_step": min(c, key=lambda x: x["ce_probe"])["step"],
              "prev_point": round(c[-2]["ce_probe"], 4) if len(c) >= 2 else None,
              "still_decreasing": (c[-1]["ce_probe"] < c[-5]["ce_probe"]) if len(c) >= 5 else None,
              "curve": [{"step": x["step"], "ce": round(x["ce_probe"], 4)} for x in c]}

    steps = int(CKPT_TAG.split()[0])
    p1, p2, p3 = l1 > 0.80, l2 > 0.75, l3 > 0.60
    p4, p5, p6 = l4 > 0.50, l5 > 0.80, l6 > 0.50

    drop = {"add_pp": round(100 * (0.890 - l1), 1),
            "sub_pp": round(100 * (0.791 - l2), 1),
            "state_pp": round(100 * (0.680 - l3), 1)}

    if p1 and p2 and p3 and p4 and p5 and p6:
        verdict = "ADD_SUB_STATE_LIST_LEARNED"
        nxt = "扩列表模板到 7 种（加插入、删中间）；4x7x2500≈70000 条，140000 步"
    elif l4 < 0.30:
        verdict = "LIST_TOO_HARD"
        nxt = "单独训列表 100000 步（3 模板 x 2500 列表）验证列表本身可学"
    elif l5 < 0.50:
        verdict = "LIST_LENGTH_NOT_LEARNED"
        nxt = "降级到「长度 2 的列表，删除第 2 个」"
    elif max(drop.values()) > 10.0:
        verdict = "FOUR_TASK_INTERFERENCE"
        nxt = "四任务干扰太强：改课程学习（前 50000 步三任务，后 50000 步加列表）"
    else:
        verdict = "PARTIAL"
        nxt = "看具体未过项"

    out = {
        "experiment": "P0.12 · 加/减/状态/列表（最小版）四任务",
        "ckpt": os.path.basename(CKPT), "ckpt_tag": CKPT_TAG,
        "why": ("P0.11 三任务五层全过；本轮加入列表最小版（长度 3 删最后），"
                "检验四任务共存，并新增「列表长度正确率」判据。"),
        "config": {"preset": "0.25oc", "lr": 2e-5, "loss": "CE only", "sea": False,
                   "rope_theta": 10000, "steps": steps,
                   "train_rows": len(train_rows),
                   "epochs": round(steps / len(train_rows), 2),
                   "rule_A_2epoch_steps": 2 * len(train_rows),
                   "train_file": "simple_train_asls.jsonl"},
        "list_task": {
            "form": "长度 3，删除第 3 个（只删最后）",
            "templates": LIST_T, "template_count": len(KEYS_LIST),
            "combos": 2500,
            "answer_form": "前两元素，逗号分隔（无括号）",
        },
        "L1_add": {"per_template": per["add"], "mean_rate": round(l1, 4),
                   "criterion": ">80%", "passed": p1, "baseline_P0_11": 0.890,
                   "drop_pp": drop["add_pp"]},
        "L2_sub": {"per_template": per["sub"], "mean_rate": round(l2, 4),
                   "criterion": ">75%", "passed": p2, "baseline_P0_11": 0.791,
                   "drop_pp": drop["sub_pp"]},
        "L3_state": {"per_template": per["state"], "mean_rate": round(l3, 4),
                     "criterion": ">60%", "passed": p3, "baseline_P0_11": 0.680,
                     "drop_pp": drop["state_pp"]},
        "L4_list": {"per_template": per["list"], "mean_rate": round(l4, 4),
                    "criterion": ">50%", "passed": p4},
        "L5_list_length": {
            "per_template": {k: per["list"][k]["len_ok_rate"] for k in KEYS_LIST},
            "mean_rate": round(l5, 4), "criterion": ">80%", "passed": p5,
            "note": "期望长度=2（删后剩两元素）；按逗号切分统计非空元素数"},
        "L6_heldout_H2": h2, "L6_min_rate": round(l6, 4), "L6_passed": p6,
        "ce_curve": ce, "exact_match_curve": em_curve,
        "rule_B_compliance": "CE 与 exact-match 曲线并列；收敛判断用 exact_match_curve 上升段。",
        "verdict": verdict, "next_step": nxt,
        "layers_passed": {"L1": p1, "L2": p2, "L3": p3, "L4": p4, "L5": p5, "L6": p6},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    print("L1 加法保持 %.1f%%  (>80%%)  -> %s  (降 %.1fpp)"
          % (100 * l1, "过" if p1 else "不过", drop["add_pp"]))
    print("L2 减法保持 %.1f%%  (>75%%)  -> %s  (降 %.1fpp)"
          % (100 * l2, "过" if p2 else "不过", drop["sub_pp"]))
    print("L3 状态保持 %.1f%%  (>60%%)  -> %s  (降 %.1fpp)"
          % (100 * l3, "过" if p3 else "不过", drop["state_pp"]))
    print("L4 列表学会 %.1f%%  (>50%%)  -> %s" % (100 * l4, "过" if p4 else "不过"))
    print("L5 列表长度 %.1f%%  (>80%%)  -> %s" % (100 * l5, "过" if p5 else "不过"))
    print("L6 H2 留出  min %.1f%%  (>50%%)  -> %s" % (100 * l6, "过" if p6 else "不过"))
    if ce:
        print("CE 首 %.4f 末 %.4f (前点 %s) 最低 %.4f @%d"
              % (ce["first"], ce["last"], ce["prev_point"], ce["min"], ce["min_step"]))
    print("VERDICT:", verdict)
    print("NEXT:", nxt)
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
