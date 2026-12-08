"""P0.13 评估：四任务 + 7 种列表模板 七层判据 + 固定列表位置对照

七层判据（用户 2026-12-01 定）：
  L1 加法保持  7 模板加法      >85%
  L2 减法保持  7 模板减法      >80%
  L3 状态保持  7 模板状态      >75%
  L4 列表学会  7 模板列表平均  >50%    <- 关键：含 L3/L4 删中间删首、L5/L6 插入
  L5 列表长度正确率             >80%
  L6 位置索引参与 固定列表、只变目标位置的差异 >30pp
  L7 H2 泛化   四任务各 200 条  >50%

★ L6 的判读陷阱（本脚本会同时给出两种读数）★
  用户定义：差异 <10pp -> 复制固定模式；差异 >30pp -> 位置索引参与。
  但按机器学习的常识，**固定列表下「各位置准确率都高且接近」才说明位置被正确使用**；
  「某位置高、其余接近 0」才是「总是输出同一个固定结果」的复制症状
  —— 此时差异同样会 >30pp。两者方向相反。
  因此本脚本同时输出：
    (a) spread_pp（用户要的数值）
    (b) 是否「总是输出同一个结果」的直接证据（pred 与各位置 gold 的命中分布）
  并以 (b) 作为最终判读依据。

输出：
  runs/v2_p0_13_list_full.json
  runs/v2_p0_13_position_check.json
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import Counter

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

MAX_NEW = 28
PREFIX = "v2_p0_13_list_full"
CKPT = os.path.join(RUNS, "%s_last.pt" % PREFIX)
OUT = os.path.join(RUNS, "v2_p0_13_list_full.json")
OUT_POS = os.path.join(RUNS, "v2_p0_13_position_check.json")
CKPT_TAG = "140000 steps"

N_EVAL = 200
N_CURVE = 70
KEYS7 = ["V0", "V1", "V2", "V3", "H1", "H3", "H4"]
KEYS_LIST = ["L0", "L1", "L2", "L3", "L4", "L5", "L6"]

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
    "L3": ("列表初始为 [%(x)d,%(y)d,%(z)d]。删除第 2 个元素。"
           "输出操作后的完整列表，元素用逗号分隔。"),
    "L4": ("列表初始为 [%(x)d,%(y)d,%(z)d]。删除第 1 个元素。"
           "输出操作后的完整列表，元素用逗号分隔。"),
    "L5": ("列表初始为 [%(x)d,%(y)d,%(z)d]。插入 %(w)d 作为第 2 个元素。"
           "输出操作后的完整列表，元素用逗号分隔。"),
    "L6": ("列表初始为 [%(x)d,%(y)d,%(z)d]。插入 %(w)d 作为第 1 个元素。"
           "输出操作后的完整列表，元素用逗号分隔。"),
}
LIST_WANT = {"L0": 2, "L1": 2, "L2": 2, "L3": 2, "L4": 2, "L5": 4, "L6": 4}
H2 = {
    "add": ("计算 %(a)d + %(b)d 是多少", "arith"),
    "sub": ("计算 %(a)d - %(b)d 是多少", "arith"),
    "state": ("计数器 A 和 B 的初始值分别是 %(a0)d 和 %(b0)d。"
              "第一步 A 减 %(dA)d，第二步 B 加 %(dB)d。最后 A 和 B 分别是多少", "state"),
    "list": ("列表初始为 [%(x)d,%(y)d,%(z)d]。删除第 %(pos)d 个元素。"
             "输出完整列表，用逗号分隔。", "list"),
}

FIXED_LIST = [4, 5, 4, 7, 2]
POS_TMPL = ("列表初始为 [4,5,4,7,2]。删除第 %d 个元素。"
            "输出操作后的完整列表，元素用逗号分隔。")


def deltas(a0, b0):
    return (a0 + b0) % (a0 + 1), (a0 * b0) % 6


def elems(a, b):
    return a, b, (a * b) % 50 + 1, (a + b) % 50 + 1


def list_answer(k, x, y, z, w):
    seq = [x, y, z]
    if k in ("L0", "L1", "L2"):
        out = seq[:2]
    elif k == "L3":
        out = [seq[0], seq[2]]
    elif k == "L4":
        out = [seq[1], seq[2]]
    elif k == "L5":
        out = [seq[0], w, seq[1], seq[2]]
    elif k == "L6":
        out = [w, seq[0], seq[1], seq[2]]
    else:
        raise ValueError(k)
    return ",".join(str(v) for v in out), len(out)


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


def run(eng, pairs, task, tmpl_key=None, tmpl=None):
    hit = empty = len_ok = 0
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
                x, y, z, _ = elems(a, b)
                prompt = tmpl % {"x": x, "y": y, "z": z, "pos": 2}
                gold = "%d,%d" % (x, z)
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
                x, y, z, w = elems(a, b)
                prompt = LIST_T[tmpl_key] % {"x": x, "y": y, "z": z, "w": w}
                gold, want = list_answer(tmpl_key, x, y, z, w)
        pred = gen(eng, prompt)
        ok = pred == gold
        hit += ok
        empty += (pred == "")
        if count_elems(pred) == want:
            len_ok += 1
        if len(recs) < 8:
            recs.append({"prompt": prompt[:80], "gold": gold, "pred": pred,
                         "ok": ok, "want": want, "got": count_elems(pred)})
    n = len(pairs)
    return {"n": n, "exact": hit, "rate": round(hit / n, 4),
            "empty": empty, "empty_rate": round(empty / n, 4),
            "len_ok": len_ok, "len_ok_rate": round(len_ok / n, 4),
            "samples": recs}


def position_check(eng):
    """固定列表 [4,5,4,7,2]，只变删除目标位置 1..5，每位置 40 条。"""
    golds = {}
    for p in range(1, 6):
        rest = [v for i, v in enumerate(FIXED_LIST, start=1) if i != p]
        golds[p] = ",".join(str(v) for v in rest)

    per_pos = {}
    all_preds = []
    match_dist = {p: 0 for p in range(1, 6)}
    for p in range(1, 6):
        hit = 0
        prompts = [POS_TMPL % p] * 40
        for pr in prompts:
            pred = gen(eng, pr)
            all_preds.append((p, pred))
            if pred == golds[p]:
                hit += 1
            for q in range(1, 6):
                if pred == golds[q]:
                    match_dist[q] += 1
        per_pos[p] = {"n": 40, "exact": hit, "rate": round(hit / 40, 4)}

    rates = [per_pos[p]["rate"] for p in range(1, 6)]
    spread = round(100 * (max(rates) - min(rates)), 1)

    # 复制症状：预测是否集中在某一个固定输出上
    pred_counter = Counter(pred for _, pred in all_preds)
    top_pred, top_cnt = (pred_counter.most_common(1)[0] if pred_counter else ("", 0))
    fixed_share = round(top_cnt / len(all_preds), 4)

    # 正确解读：位置被正确使用 => 各位置都高且接近；复制 => 单一输出占主导
    uniform_high = min(rates) > 0.60 and spread < 15.0
    copying = fixed_share > 0.50

    return {
        "fixed_list": FIXED_LIST,
        "template": POS_TMPL,
        "per_position": per_pos,
        "golds": golds,
        "spread_pp": spread,
        "user_criterion": "差异 >30pp -> 位置索引参与；<10pp -> 复制固定模式",
        "pred_top": {"value": top_pred, "count": top_cnt, "share": fixed_share},
        "match_gold_distribution": match_dist,
        "correct_reading": {
            "uniform_high_all_positions": uniform_high,
            "copying_single_output_dominant": copying,
            "reading": (
                "各位置准确率 %s，spread %.1fpp；最高频预测 %r 占 %.1f%%。"
                % ({p: round(100 * r, 1) for p, r in
                    ((p, per_pos[p]["rate"]) for p in range(1, 6))},
                   spread, top_pred, 100 * fixed_share)),
            "note": ("注意方向：固定列表下「各位置都高且接近」= 位置被正确使用；"
                     "「单一输出占主导」= 复制。两者都会让 spread 变大或变小，"
                     "不能只看 spread 正负号下结论。"),
        },
    }


def main():
    for i, a in enumerate(sys.argv):
        if a == "--ckpt" and i + 1 < len(sys.argv):
            v = sys.argv[i + 1]
            globals()["CKPT"] = v if os.path.isabs(v) else os.path.join(RUNS, v)
        if a == "--prefix" and i + 1 < len(sys.argv):
            globals()["PREFIX"] = sys.argv[i + 1]
        if a == "--tag" and i + 1 < len(sys.argv):
            globals()["CKPT_TAG"] = sys.argv[i + 1]
        if a == "--no-curve":
            globals()["N_CURVE"] = 0

    if not os.path.exists(CKPT):
        raise SystemExit("missing %s" % CKPT)
    eng = D.Engine(CKPT)

    train_rows = D.load(os.path.join(RUNS, "simple_train_asls_full.jsonl"))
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
            tag = ""
            if task == "list":
                tag = "  [%s]" % {2: "删除类", 4: "插入类"}[LIST_WANT[k]]
            print("  %-3s %3d/%-3d = %5.1f%% | 长度 %5.1f%% | 空 %4.1f%%%s"
                  % (k, r["exact"], r["n"], 100 * r["rate"],
                     100 * r["len_ok_rate"], 100 * r["empty_rate"], tag))

    l1 = sum(per["add"][k]["rate"] for k in KEYS7) / len(KEYS7)
    l2 = sum(per["sub"][k]["rate"] for k in KEYS7) / len(KEYS7)
    l3 = sum(per["state"][k]["rate"] for k in KEYS7) / len(KEYS7)
    l4 = sum(per["list"][k]["rate"] for k in KEYS_LIST) / len(KEYS_LIST)
    l5 = sum(per["list"][k]["len_ok_rate"] for k in KEYS_LIST) / len(KEYS_LIST)

    # 关键拆分：删除类 vs 插入类
    del_keys = ["L0", "L1", "L2", "L3", "L4"]
    ins_keys = ["L5", "L6"]
    hard_keys = ["L3", "L4", "L5", "L6"]
    split = {
        "delete_last_only_L0_L1_L2": round(
            sum(per["list"][k]["rate"] for k in ("L0", "L1", "L2")) / 3, 4),
        "delete_middle_first_L3_L4": round(
            sum(per["list"][k]["rate"] for k in ("L3", "L4")) / 2, 4),
        "insert_L5_L6": round(
            sum(per["list"][k]["rate"] for k in ins_keys) / 2, 4),
        "hard_subset_L3_to_L6": round(
            sum(per["list"][k]["rate"] for k in hard_keys) / 4, 4),
    }

    pos = position_check(eng)
    print("== 位置对照（固定列表 [4,5,4,7,2]）==")
    for p in range(1, 6):
        print("  删第 %d 个: %d/40 = %5.1f%%"
              % (p, pos["per_position"][p]["exact"],
                 100 * pos["per_position"][p]["rate"]))
    print("  spread %.1fpp | 最高频预测 %r 占 %.1f%%"
          % (pos["spread_pp"], pos["pred_top"]["value"],
             100 * pos["pred_top"]["share"]))

    h2 = {}
    for task in ("add", "sub", "state", "list"):
        r = run(eng, eval_pairs, task, tmpl=H2[task][0])
        h2[task] = {kk: vv for kk, vv in r.items() if kk != "samples"}
        print("H2 %-5s %3d/%-3d = %5.1f%%" % (task, r["exact"], r["n"],
                                              100 * r["rate"]))
    l7 = min(h2[t]["rate"] for t in h2)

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
                rl0 = run(e2, cp, "list", tmpl_key="L0")["rate"]
                rl3 = run(e2, cp, "list", tmpl_key="L3")["rate"]
                rl5 = run(e2, cp, "list", tmpl_key="L5")["rate"]
                em_curve.append({"step": step, "add_V0": ra, "sub_V0": rs,
                                 "state_V0": rst, "list_L0": rl0,
                                 "list_L3": rl3, "list_L5": rl5})
                print("  %6d | 加 %5.1f | 减 %5.1f | 状态 %5.1f | 删最后 %5.1f | "
                      "删中间 %5.1f | 插入 %5.1f"
                      % (step, 100 * ra, 100 * rs, 100 * rst,
                         100 * rl0, 100 * rl3, 100 * rl5))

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
    p1, p2, p3 = l1 > 0.85, l2 > 0.80, l3 > 0.75
    p4, p5 = l4 > 0.50, l5 > 0.80
    p6 = pos["spread_pp"] > 30.0
    p7 = l7 > 0.50

    # L6 的正确解读（见 position_check 注释）
    pos_warn = None
    if p6 and pos["correct_reading"]["copying_single_output_dominant"]:
        pos_warn = ("spread 虽 >30pp，但最高频预测占 %.0f%%，属「总是输出同一结果」的复制症状，"
                    "不能判为「位置索引参与」。"
                    % (100 * pos["pred_top"]["share"]))
    elif not p6 and pos["correct_reading"]["uniform_high_all_positions"]:
        pos_warn = "各位置都高且接近，位置索引实际是正确使用的（与 spread 阈值结论相反）。"

    if p1 and p2 and p3 and p4 and p5 and p6 and p7 and not pos_warn:
        verdict = "LIST_OPERATIONS_LEARNED"
        nxt = "列表操作真学会，下一步加「多步列表」（连续删两次）或「列表+状态混合」"
    elif l4 < 0.30:
        verdict = "LIST_HARD_TOO_HARD"
        nxt = "单独训列表 100000 步（7 模板 x 2500 列表）验证列表本身可学"
    elif split["hard_subset_L3_to_L6"] < 0.50:
        verdict = "LIST_COPY_SHORTCUT"
        nxt = "删除/插入定位仍不行：加「位置显式监督」（先输出「第 N 个」，再输出元素）"
    elif max(0.896 - l1, 0.848 - l2, 0.771 - l3) * 100 > 10:
        verdict = "LIST_INTERFERENCE"
        nxt = "列表干扰太强，改课程学习"
    else:
        verdict = "PARTIAL"
        nxt = "看具体未过项"

    out = {
        "experiment": "P0.13 · 四任务 + 7 种列表模板（含插入/删中间）",
        "ckpt": os.path.basename(CKPT), "ckpt_tag": CKPT_TAG,
        "why": ("P0.12 的列表 96% 是「复制+截断」变体（删最后=复制前两个），"
                "不是真列表操作。本轮扩到 7 模板，加入删中间/删首/插入，"
                "并加「固定列表只变目标位置」对照检验位置索引是否参与。"),
        "config": {"preset": "0.25oc", "lr": 2e-5, "loss": "CE only", "sea": False,
                   "rope_theta": 10000, "steps": steps,
                   "train_rows": len(train_rows),
                   "epochs": round(steps / len(train_rows), 2),
                   "rule_A_2epoch_steps": 2 * len(train_rows)},
        "L1_add": {"per_template": per["add"], "mean_rate": round(l1, 4),
                   "criterion": ">85%", "passed": p1, "baseline_P0_12": 0.896},
        "L2_sub": {"per_template": per["sub"], "mean_rate": round(l2, 4),
                   "criterion": ">80%", "passed": p2, "baseline_P0_12": 0.848},
        "L3_state": {"per_template": per["state"], "mean_rate": round(l3, 4),
                     "criterion": ">75%", "passed": p3, "baseline_P0_12": 0.771},
        "L4_list": {"per_template": per["list"], "mean_rate": round(l4, 4),
                    "criterion": ">50%", "passed": p4,
                    "difficulty_split": split},
        "L5_list_length": {"per_template": {k: per["list"][k]["len_ok_rate"]
                                            for k in KEYS_LIST},
                           "mean_rate": round(l5, 4), "criterion": ">80%",
                           "passed": p5},
        "L6_position_index": {**pos, "criterion": "spread >30pp", "passed": p6,
                              "warning": pos_warn},
        "L7_heldout_H2": h2, "L7_min_rate": round(l7, 4), "L7_passed": p7,
        "ce_curve": ce, "exact_match_curve": em_curve,
        "verdict": verdict, "next_step": nxt,
        "layers_passed": {"L1": p1, "L2": p2, "L3": p3, "L4": p4,
                          "L5": p5, "L6": p6, "L7": p7},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"experiment": "P0.13 位置对照", "ckpt": os.path.basename(CKPT),
               "ckpt_tag": CKPT_TAG, **pos},
              open(OUT_POS, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    print("L1 加法保持 %.1f%%  (>85%%)  -> %s" % (100 * l1, "过" if p1 else "不过"))
    print("L2 减法保持 %.1f%%  (>80%%)  -> %s" % (100 * l2, "过" if p2 else "不过"))
    print("L3 状态保持 %.1f%%  (>75%%)  -> %s" % (100 * l3, "过" if p3 else "不过"))
    print("L4 列表学会 %.1f%%  (>50%%)  -> %s" % (100 * l4, "过" if p4 else "不过"))
    print("   拆分: 删最后 %.1f%% | 删中间/删首 %.1f%% | 插入 %.1f%%"
          % (100 * split["delete_last_only_L0_L1_L2"],
             100 * split["delete_middle_first_L3_L4"],
             100 * split["insert_L5_L6"]))
    print("L5 列表长度 %.1f%%  (>80%%)  -> %s" % (100 * l5, "过" if p5 else "不过"))
    print("L6 位置 spread %.1fpp  (>30pp)  -> %s" % (pos["spread_pp"], "过" if p6 else "不过"))
    if pos_warn:
        print("   ⚠ " + pos_warn)
    print("L7 H2 留出  min %.1f%%  (>50%%)  -> %s" % (100 * l7, "过" if p7 else "不过"))
    if ce:
        print("CE 首 %.4f 末 %.4f 最低 %.4f @%d"
              % (ce["first"], ce["last"], ce["min"], ce["min_step"]))
    print("VERDICT:", verdict)
    print("NEXT:", nxt)
    print("->", os.path.basename(OUT), "/", os.path.basename(OUT_POS))


if __name__ == "__main__":
    main()
