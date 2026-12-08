# -*- coding: utf-8 -*-
"""
P0.83 三条基线（零训练）：随机 / 恒猜 / 对照臂 X 的「可检索性」验证
另外复算旧 KV 数据（v2_p0_68）的答案分布，核对 P0.82 的三条引用读数。

C1 对照臂 X 的 exact 应为 0% —— 零训练版的验证是：
   ① 查询键**不在** prompt 的键集合里
   ② gold 值**不作为子串**出现在 prompt 里
   两条同时成立 ⇒ 任何「靠检索 prompt」的模型在 X 上都不可能答对。
"""
from __future__ import annotations

import collections
import json
import math
import os
import re

RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")
NUM = re.compile(r"\d+")


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def entropy(seq):
    c = collections.Counter(seq)
    n = len(seq)
    return -sum((v / n) * math.log(v / n) for v in c.values())


def old_kv_diag():
    """复算 P0.82 对旧 KV 数据的三条读数。"""
    rows = load(os.path.join(RUNS, "v2_p0_68_kv_train.jsonl"))
    ans = [str(r["answer"]) for r in rows]
    c = collections.Counter(ans)
    top1 = c.most_common(1)[0]
    return {
        "n": len(rows),
        "n_distinct_answers": len(c),
        "top1_answer": top1[0], "top1_count": top1[1], "top1_rate_pct": round(top1[1] / len(rows) * 100, 3),
        "H_answer_bits": round(entropy(ans), 4),
        "ln_n_distinct": round(math.log(len(c)), 4),
        "len_2char_pct": round(sum(1 for a in ans if len(a) == 2) / len(ans) * 100, 1),
        "H_length_bits": round(entropy([len(a) for a in ans]), 4),
        "note": "用于核对 P0.82 的三条引用读数（该产物不在仓库内）",
    }


def parse_keys(prompt):
    """只解析「键值对」部分的键。

    prompt 结构 = "<k1 v1>，<k2 v2>，...<kT vT>，" + "<查询k>？"
    所以先按 "？" 切掉查询尾巴，再按最后一个 "，" 切掉被拼上去的查询键。
    """
    body = prompt.split("？")[0]
    pairs_part = body.rsplit("，", 1)[0]
    keys = set()
    for seg in pairs_part.split("，"):
        seg = seg.strip()
        if not seg:
            continue
        keys.add(int(seg.split(" ")[0]))
    return keys, pairs_part


def armX_check(samples):
    out = {}
    for T, rows in samples.items():
        key_absent = gold_absent = 0
        for r in rows:
            keys, body = parse_keys(r["prompt"])
            if r["query_key"] not in keys:
                key_absent += 1
            if str(r["gold_value"]) not in body:
                gold_absent += 1
        n = len(rows)
        out[T] = {"n": n, "query_key_absent_pct": round(key_absent / n * 100, 1),
                  "gold_not_in_prompt_pct": round(gold_absent / n * 100, 1),
                  "C1_holds": key_absent == n and gold_absent == n}
    return out


def data_checks(samples, alphabet, val_len):
    ans = []
    for T, rows in samples.items():
        ans += [str(r["answer"]) for r in rows]
    c = collections.Counter(ans)
    lens = set(len(a) for a in ans)
    return {
        "n": len(ans), "distinct": len(c),
        "all_len_eq": lens == {val_len}, "lens": sorted(lens),
        "H_answer_bits": round(entropy(ans), 4),
        "space": len(alphabet) ** val_len,
        "guess_rate_pct": round(1 / len(alphabet) ** val_len * 100, 7),
        "top1_rate_pct": round(c.most_common(1)[0][1] / len(ans) * 100, 3),
        "H_length_bits": round(entropy([len(a) for a in ans]), 4),
    }


def main() -> int:
    out = {}
    out["old_kv_v2_p0_68"] = old_kv_diag()

    from string import ascii_lowercase, digits
    per = {}
    for tag, alpha, vl in (("v2", ascii_lowercase, 4), ("digits", digits, 4)):
        ev = json.load(open(os.path.join(RUNS, f"v2_p0_83_kv_{tag}_eval.json"), encoding="utf-8"))["samples"]
        evX = json.load(open(os.path.join(RUNS, f"v2_p0_83_kv_{tag}_eval_armX.json"), encoding="utf-8"))["samples"]
        tr = load(os.path.join(RUNS, f"v2_p0_83_kv_{tag}_train.jsonl"))
        tr_top = collections.Counter(str(r["answer"]) for r in tr).most_common(1)[0]
        space = len(alpha) ** vl
        per[tag] = {
            "eval_data_checks": data_checks(ev, alpha, vl),
            "armX_check": armX_check(evX),
            "baselines": {
                # C2/C3 的理论值：答案在 space 上均匀，所以随机 = 恒猜 = 1/space
                "random_pct": round(100 / space, 8),
                "constant_guess_pct_theory": round(100 / space, 8),
                # 实测：训练集 20001 条里最大频次 / n（受采样限制，只用于确认"没有高频答案"）
                "train_top1_answer": tr_top[0], "train_top1_count": tr_top[1],
                "train_top1_rate_pct": round(tr_top[1] / len(tr) * 100, 4),
                "train_n": len(tr),
            },
        }
    out["kv_v2"] = per
    out["C2_C3_ok"] = {tag: (d["baselines"]["random_pct"] < 0.001) for tag, d in per.items()}
    out["C1_X_ok"] = {tag: all(v["C1_holds"] for v in d["armX_check"].values())
                      for tag, d in per.items()}

    p = os.path.join(RUNS, "v2_p0_83_baselines.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    o = out["old_kv_v2_p0_68"]
    print("=== 旧 KV 数据复算（核对 P0.82 引用）===")
    print(f"  n={o['n']} 取值数={o['n_distinct_answers']} top1={o['top1_answer']}({o['top1_rate_pct']}%) "
          f"H={o['H_answer_bits']} (ln(99)={o['ln_n_distinct']}) 2字符占比={o['len_2char_pct']}% "
          f"H(长度)={o['H_length_bits']}")
    for tag, d in per.items():
        b, x, c = d["baselines"], d["armX_check"], d["eval_data_checks"]
        print(f"=== {tag} ===")
        print(f"  数据: 取值数={c['distinct']} 等长={c['all_len_eq']} H={c['H_answer_bits']} "
              f"空间={c['space']}")
        print(f"  C2 随机={b['random_pct']}%  C3 恒猜(理论)=1/空间={b['constant_guess_pct_theory']}%  "
              f"→ ok={out['C2_C3_ok'][tag]}")
        print(f"     训练集 top1 = '{b['train_top1_answer']}' × {b['train_top1_count']}"
              f"/{b['train_n']} = {b['train_top1_rate_pct']}%（受采样限制，确认无高频答案）")
        print(f"  C1 对照臂X 键不存在/值不在prompt → ok={out['C1_X_ok'][tag]} "
              f"{ {t: v['C1_holds'] for t, v in x.items()} }")
    print(f"[out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

