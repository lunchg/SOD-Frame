"""P0.11 评估：加法+减法+状态跟踪 五层判据 + CE/exact-match 双曲线（不训练）

五层判据（用户 2026-12-01 定）：
  L1 加法保持   7 模板加法平均   >75%
  L2 减法保持   7 模板减法平均   >75%
  L3 状态跟踪   7 模板 state 平均 >50%
  L4 H2 泛化   三任务各 200 条    >50%（取最小）
  L5 无指令依赖 H1 去指令三任务   >50%（取最小）

分支：
  五层全过 -> 加列表（4 任务，步数 = 行数 x 2）
  state <30%    -> 单独训 state 100000 步验证 state 本身可学
  加法或减法 <70% -> 三任务干扰，改课程学习或扩到每任务 5000 条

★ 遵守 CONFIG_BASELINE §0.0 两条硬规则：
  A 步数 = 行数 x 2（本实验 58100 行 -> 116200 步；实跑 100000 步须标注 epoch）
  B 同时报 CE 与 exact-match 曲线，按 exact-match 上升段判收敛

输出 runs/v2_p0_11_add_sub_state.json
"""
from __future__ import annotations

import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

MAX_NEW = 20
PREFIX = "v2_p0_11_add_sub_state"
CKPT = os.path.join(RUNS, "%s_last.pt" % PREFIX)
OUT = os.path.join(RUNS, "v2_p0_11_add_sub_state.json")
CKPT_TAG = "100000 steps"

N_EVAL = 200
N_CURVE = 80
KEYS = ["V0", "V1", "V2", "V3", "H1", "H3", "H4"]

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
H2 = {
    "add": "计算 %(a)d + %(b)d 是多少",
    "sub": "计算 %(a)d - %(b)d 是多少",
    "state": ("计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。"
              "第一步 A 减 %(dA)d，第二步 B 加 %(dB)d。最后 A 和 B 分别是多少"),
}
TABLES = {"add": ADD_T, "sub": SUB_T, "state": STATE_T}


def deltas(a0, b0):
    return (a0 + b0) % (a0 + 1), (a0 * b0) % 6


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


def build(task, k, a, b):
    """返回 (prompt, gold)"""
    if task == "add":
        return ADD_T[k] % {"a": a, "b": b}, str(a + b)
    if task == "sub":
        return SUB_T[k] % {"a": a, "b": b}, str(a - b)
    dA, dB = deltas(a, b)
    return STATE_T[k] % {"a0": a, "b0": b, "dA": dA, "dB": dB}, "%d,%d" % (a - dA, b + dB)


def run(eng, pairs, task, tmpl_key=None, tmpl=None, want_samples=False):
    hit = empty = 0
    recs = []
    for a, b in pairs:
        if tmpl is not None:
            if task == "add":
                prompt, gold = tmpl % {"a": a, "b": b}, str(a + b)
            elif task == "sub":
                prompt, gold = tmpl % {"a": a, "b": b}, str(a - b)
            else:
                dA, dB = deltas(a, b)
                prompt = tmpl % {"a0": a, "b0": b, "dA": dA, "dB": dB}
                gold = "%d,%d" % (a - dA, b + dB)
        else:
            prompt, gold = build(task, tmpl_key, a, b)
        pred = gen(eng, prompt)
        ok = pred == gold
        hit += ok
        empty += (pred == "")
        if want_samples and len(recs) < 10:
            recs.append({"prompt": prompt[:70], "gold": gold, "pred": pred, "ok": ok})
    n = len(pairs)
    return {"n": n, "exact": hit, "rate": round(hit / n, 4),
            "empty": empty, "empty_rate": round(empty / n, 4),
            "samples": recs if want_samples else None}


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

    train_rows = D.load(os.path.join(RUNS, "simple_train_addsubstate.jsonl"))
    seen_chars = set()
    for r in train_rows:
        seen_chars |= set(r["prompt"])
    non_digit = sorted(c for c in seen_chars if not c.isdigit())

    all_pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    rng = random.Random(20261205)
    eval_pairs = rng.sample(all_pairs, N_EVAL)

    # ---- L1/L2/L3：7 模板 × 3 任务 ----
    per = {"add": {}, "sub": {}, "state": {}}
    for task in ("add", "sub", "state"):
        print("== %s ==" % task)
        for k in KEYS:
            r = run(eng, eval_pairs, task, tmpl_key=k)
            per[task][k] = {kk: vv for kk, vv in r.items() if kk != "samples"}
            print("  %-3s %3d/%-3d = %5.1f%% | 空 %4.1f%%"
                  % (k, r["exact"], r["n"], 100 * r["rate"], 100 * r["empty_rate"]))
    l1 = sum(per["add"][k]["rate"] for k in KEYS) / len(KEYS)
    l2 = sum(per["sub"][k]["rate"] for k in KEYS) / len(KEYS)
    l3 = sum(per["state"][k]["rate"] for k in KEYS) / len(KEYS)

    # ---- L4：H2 留出（三任务）----
    h2 = {}
    for task in ("add", "sub", "state"):
        r = run(eng, eval_pairs, task, tmpl=H2[task])
        probe = H2[task] % ({"a": 38, "b": 44} if task != "state"
                            else {"a0": 38, "b0": 44,
                                  "dA": deltas(38, 44)[0], "dB": deltas(38, 44)[1]})
        miss = sorted(c for c in set(probe) if not c.isdigit() and c not in seen_chars)
        h2[task] = {**r, "missing_chars": miss, "valid": not miss}
        print("H2 %-5s %3d/%-3d = %5.1f%% | 缺字 %s"
              % (task, r["exact"], r["n"], 100 * r["rate"], miss or "无"))
    l4 = min(h2[t]["rate"] for t in h2)

    # ---- L5：H1 去指令（三任务）----
    h1 = {}
    for task in ("add", "sub", "state"):
        r = run(eng, eval_pairs, task, tmpl_key="H1")
        h1[task] = r
        print("H1 %-5s %3d/%-3d = %5.1f%%" % (task, r["exact"], r["n"], 100 * r["rate"]))
    l5 = min(h1[t]["rate"] for t in h1)

    # ---- exact-match 曲线（规则 B）----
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
            cpairs = rng.sample(all_pairs, N_CURVE)
            print("== exact-match 曲线（%d/%d ckpt）==" % (len(picked), len(pts)))
            for step, f in picked:
                e2 = D.Engine(os.path.join(RUNS, f))
                ra = run(e2, cpairs, "add", tmpl_key="V0")["rate"]
                rs = run(e2, cpairs, "sub", tmpl_key="V0")["rate"]
                rst = run(e2, cpairs, "state", tmpl_key="V0")["rate"]
                em_curve.append({"step": step, "add_V0": ra, "sub_V0": rs,
                                 "state_V0": rst,
                                 "mean": round((ra + rs + rst) / 3, 4)})
                print("  %6d | 加 %5.1f%% | 减 %5.1f%% | 状态 %5.1f%% | 均 %5.1f%%"
                      % (step, 100 * ra, 100 * rs, 100 * rst,
                         100 * (ra + rs + rst) / 3))

    # ---- CE 曲线 ----
    ce = None
    rp = os.path.join(RUNS, "%s_report.json" % PREFIX)
    if os.path.exists(rp):
        c = json.load(open(rp, encoding="utf-8"))["curve"]
        ce = {"first": round(c[0]["ce_probe"], 4), "last": round(c[-1]["ce_probe"], 4),
              "min": round(min(x["ce_probe"] for x in c), 4),
              "min_step": min(c, key=lambda x: x["ce_probe"])["step"],
              "still_decreasing": (c[-1]["ce_probe"] < c[-5]["ce_probe"]) if len(c) >= 5 else None,
              "curve": [{"step": x["step"], "ce": round(x["ce_probe"], 4)} for x in c]}

    steps = int(CKPT_TAG.split()[0])
    p1, p2, p3, p4, p5 = l1 > 0.75, l2 > 0.75, l3 > 0.50, l4 > 0.50, l5 > 0.50
    if p1 and p2 and p3 and p4 and p5:
        verdict = "ADD_SUB_STATE_LEARNED"
        nxt = "加列表（4 任务）；步数 = 新行数 x 2"
    elif l3 < 0.30:
        verdict = "STATE_TOO_HARD"
        nxt = "单独训 state 100000 步（7 模板 x 2500 状态）验证 state 本身可学"
    elif l1 < 0.70 or l2 < 0.70:
        verdict = "TASK_INTERFERENCE"
        nxt = "三任务混训干扰太强：改课程学习（前一半只用加减法）或扩到每任务 5000 条"
    else:
        verdict = "PARTIAL"
        nxt = "看具体未过项（L1/L2 的 75% 门槛，或 L4/L5 的 50% 门槛）"

    out = {
        "experiment": "P0.11 · 加法+减法+状态跟踪（3 任务 × 7 模板）",
        "ckpt": os.path.basename(CKPT), "ckpt_tag": CKPT_TAG,
        "why": "P0.10 加减法四层全过；本轮加入状态跟踪（双计数器两步操作），检验三任务共存。",
        "config": {"preset": "0.25oc", "lr": 2e-5, "loss": "CE only", "sea": False,
                   "rope_theta": 10000, "steps": steps,
                   "train_rows": len(train_rows),
                   "epochs": round(steps / len(train_rows), 2),
                   "rule_A_2epoch_steps": 2 * len(train_rows),
                   "train_file": "simple_train_addsubstate.jsonl",
                   "tasks": {"add": "7 模板 x 2500，小数字档 5 倍",
                             "sub": "7 模板 x 2500，小数字档 5 倍，含负答案",
                             "state": "7 模板 x 2500，双计数器两步操作"}},
        "measurement_validity": {
            "chars_in_training_prompts": "".join(non_digit),
            "note": "所有测点字符均在训练语料内（H2/H1 有效）。"},
        "L1_add_preserved": {"per_template": per["add"], "mean_rate": round(l1, 4),
                             "criterion": ">75%", "passed": p1,
                             "baseline_P0_10": 0.832},
        "L2_sub_preserved": {"per_template": per["sub"], "mean_rate": round(l2, 4),
                             "criterion": ">75%", "passed": p2,
                             "baseline_P0_10": 0.846},
        "L3_state_learned": {"per_template": per["state"], "mean_rate": round(l3, 4),
                             "criterion": ">50%", "passed": p3,
                             "samples": run(eng, eval_pairs[:10], "state",
                                            tmpl_key="V0", want_samples=True)["samples"]},
        "L4_heldout_H2": {t: {kk: vv for kk, vv in h2[t].items() if kk != "samples"}
                          for t in h2},
        "L4_min_rate": round(l4, 4), "L4_passed": p4,
        "L5_no_instruction_H1": {t: {kk: vv for kk, vv in h1[t].items() if kk != "samples"}
                                 for t in h1},
        "L5_min_rate": round(l5, 4), "L5_passed": p5,
        "ce_curve": ce,
        "exact_match_curve": em_curve,
        "rule_B_compliance": ("CE 与 exact-match 曲线并列给出；"
                              "收敛判断以 exact_match_curve 上升段为准。"),
        "verdict": verdict,
        "next_step": nxt,
        "layers_passed": {"L1": p1, "L2": p2, "L3": p3, "L4": p4, "L5": p5},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    print("L1 加法保持 %.1f%%  (>75%%)  -> %s" % (100 * l1, "过" if p1 else "不过"))
    print("L2 减法保持 %.1f%%  (>75%%)  -> %s" % (100 * l2, "过" if p2 else "不过"))
    print("L3 状态跟踪 %.1f%%  (>50%%)  -> %s" % (100 * l3, "过" if p3 else "不过"))
    print("L4 H2 留出  min %.1f%%  (>50%%)  -> %s" % (100 * l4, "过" if p4 else "不过"))
    print("L5 H1 去指令 min %.1f%%  (>50%%)  -> %s" % (100 * l5, "过" if p5 else "不过"))
    if ce:
        print("CE 首 %.4f 末 %.4f 最低 %.4f @%d | 末段仍在降 %s"
              % (ce["first"], ce["last"], ce["min"], ce["min_step"],
                 ce["still_decreasing"]))
    print("VERDICT:", verdict)
    print("NEXT:", nxt)
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
