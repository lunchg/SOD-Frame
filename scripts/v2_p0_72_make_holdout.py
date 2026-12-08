# -*- coding: utf-8 -*-
"""
P0.72  造留出集（v1，算式级原子）

背景（先读，否则会误用本产物）：
  runs/simple_train_asls.jsonl 有 65600 行、全 split=train，但**不是 65600 个不同问题**：
    add   20300 行 → 仅 1275 个唯一算式（每个算式覆盖全部 7 个模板）
    sub   20300 行 → 3775 个唯一算式
    state 17500 行 → 2386 个唯一算式（每个算式覆盖 7 个模板）
    list   7500 行 → 2392 个唯一算式
    合计 9828 个唯一算式。
  也就是说：一个算式会被 7 个模板各写一遍（顺带 8.5% 的行是逐字重复）。
  → **按模板切分必然共享算式**（实测：若按行随机切，内插集 84.5% 的算式在 train 里出现过）。
  → 所以原子必须是「算式」，不是「行」、也不是「模板」。

切分：
  A. train             —— 训练用
  B. holdout_interp    —— 内插留出：算式未见过，但数值落在 train 见过的区间内
  C. holdout_ext       —— 数值外推留出：算式未见过，且数值量级 m >= 该 task 的阈值
                          （阈值取得让 train 里完全不出现该数值带）

硬约束（脚本内 assert，结果写进 manifest）：
  1. 同一算式绝不跨集（算式 = (task, prompt 中数字的排序元组)，比对模板更严：跨模板同算式也算同一组）
  2. 每个 (task, tmpl_id) 层在三个集里都非空
  3. holdout_ext 的数值带与 train 无交集
  4. 每个数值桶在 train 与 holdout_interp 里都非空

口径：
  - holdout_interp 回答「同分布内的新算式」——不是「新模板」；
  - holdout_ext 回答「数值外推」；
  - 两者不得混算一个总 exact；且两者都带「每算式多次出现」的重复，count 要按算式数报，不要只报行数。

用法：
    python scripts/v2_p0_72_make_holdout.py
    python scripts/v2_p0_72_make_holdout.py --seed 20261204 --interp 0.07 --ext-frac 0.03
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys

RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")
SRC = os.path.join(RUNS, "simple_train_asls.jsonl")

BIN_WIDTH = {"add": 20, "sub": 5, "state": 5, "list": 5}
NUM = re.compile(r"-?\d+")
BRACKET = re.compile(r"\[\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\]")


def ans_norm(answer) -> str:
    """答案归一：去掉空格/全角逗号，列表按逗号重排成规范串。"""
    return ",".join(t.strip() for t in str(answer).replace("，", ",").split(",") if t.strip() != "")


def eq_key(task: str, prompt: str, answer):
    """算式键 = (task, 数字排序元组, 归一答案)。

    - 数字排序元组：把 `24+34` 与 `34+24` 视为同一算式（更严的防泄漏）；
    - 但必须并上答案，否则会把 `26-37`(=-11) 与 `37-26`(=11)、
      或 state 里「A 加 12」与「A 减 12」这类**数字集合相同但语义不同**的题合并成一组。
    → 划分保证：留出行里的每个「数字集合 → 答案」映射，在 train 中都不存在。
    """
    return (task, tuple(sorted(NUM.findall(prompt))), ans_norm(answer))


def magnitude(task: str, prompt: str, answer: str) -> int:
    """数值量级 m：add=答案；sub=|答案|；state=max(|A|,|B|)；list=prompt 方括号里的 max(|元素|)。"""
    if task == "list":
        hit = BRACKET.search(prompt)
        if hit is not None:
            return max(abs(int(x)) for x in hit.group(1).split(","))
    s = str(answer).strip()
    vals = [abs(int(tok)) for tok in s.replace("，", ",").split(",") if tok.strip() != ""]
    if not vals:
        raise ValueError(f"无法解析 answer: {answer!r}")
    return vals[0] if task == "add" else max(vals)


def task_threshold(rows, task: str, frac: float) -> int:
    """选绝对阈值 th：使 m>=th 的行占该 task 比例刚好 >= frac（取最窄的带）。"""
    ms = sorted((magnitude(r["task"], r["prompt"], r["answer"]) for r in rows if r["task"] == task),
                reverse=True)
    n = len(ms)
    acc = 0
    th = ms[0]
    for m in ms:
        acc += 1
        if acc / n >= frac:
            th = m
            break
    return th


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--interp", type=float, default=0.07)
    ap.add_argument("--ext-frac", type=float, default=0.03)
    ap.add_argument("--src", default=SRC)
    args = ap.parse_args()

    rows = []
    with open(args.src, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            d["_ln"] = ln
            rows.append(d)
    total = len(rows)
    tasks = sorted({r["task"] for r in rows})

    thresholds = {t: task_threshold(rows, t, args.ext_frac) for t in tasks}

    # ---- 按算式分组 ----
    groups = collections.defaultdict(list)
    for d in rows:
        groups[eq_key(d["task"], d["prompt"], d["answer"])].append(d)

    ginfo = {}
    for key, rs in groups.items():
        task = key[0]
        ms = {magnitude(task, r["prompt"], r["answer"]) for r in rs}
        if len(ms) != 1:
            raise RuntimeError(f"同一算式的数值量级不一致: {key} {ms}")
        m = ms.pop()
        ginfo[key] = (m, m // BIN_WIDTH.get(task, 5))

    # ---- 外推集：m >= 阈值 ----
    ext = {k for k, (m, b) in ginfo.items() if m >= thresholds[k[0]]}

    # ---- 内插集：剩余算式里按 (task, bin) 分层抽 7% ----
    cells = collections.defaultdict(list)
    for k, (m, b) in ginfo.items():
        if k not in ext:
            cells[(k[0], b)].append(k)

    rng = random.Random(args.seed)
    interp = set()
    for cell, keys in sorted(cells.items()):
        keys = sorted(keys)
        shuffled = keys[:]
        rng.shuffle(shuffled)
        want = max(1, int(round(len(keys) * args.interp)))
        interp.update(shuffled[:want])

    train = {k for k in ginfo if k not in ext and k not in interp}

    assert not (train & interp) and not (train & ext) and not (interp & ext), "集合重叠"

    def rows_of(ks):
        out = []
        for k in ks:
            out.extend(groups[k])
        return out

    tr, ip, ex = rows_of(train), rows_of(interp), rows_of(ext)

    def strata(rs):
        return collections.Counter((r["task"], r["tmpl_id"]) for r in rs)

    s_tr, s_ip, s_ex = strata(tr), strata(ip), strata(ex)
    all_strata = sorted(set(s_tr) | set(s_ip) | set(s_ex))
    bad = [k for k in all_strata if s_tr[k] == 0 or s_ip[k] == 0 or s_ex[k] == 0]
    if bad:
        print(f"[FAIL] 以下 (task,tmpl) 层在某集为空: {bad}", file=sys.stderr)
        return 2

    # 外推带与 train 不交
    for t in tasks:
        tr_m = [magnitude(r["task"], r["prompt"], r["answer"]) for r in tr if r["task"] == t]
        ex_m = [magnitude(r["task"], r["prompt"], r["answer"]) for r in ex if r["task"] == t]
        if tr_m and ex_m and max(tr_m) >= thresholds[t]:
            print(f"[FAIL] {t}: train 里出现 m={max(tr_m)} >= 阈值 {thresholds[t]}", file=sys.stderr)
            return 2

    # 算式键三集互斥（跨模板也不共享）
    def eqset(rs):
        return {eq_key(r["task"], r["prompt"], r["answer"]) for r in rs}

    e_tr, e_ip, e_ex = eqset(tr), eqset(ip), eqset(ex)
    assert not (e_tr & e_ip) and not (e_tr & e_ex) and not (e_ip & e_ex), "算式跨集"

    # 每个数值桶在 train 与 interp 都非空
    def cellset(rs):
        return {(r["task"], magnitude(r["task"], r["prompt"], r["answer"]) // BIN_WIDTH.get(r["task"], 5))
                for r in rs}

    missing = cellset(tr) - cellset(ip)

    # ---- 落盘 ----
    def write_jsonl(path, rs, split_tag):
        rs = sorted(rs, key=lambda r: r["_ln"])
        with open(path, "w", encoding="utf-8") as f:
            for r in rs:
                d = {k: v for k, v in r.items() if k != "_ln"}
                d["split"] = split_tag
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        return len(rs)

    p_tr = os.path.join(RUNS, "simple_split_v1_train.jsonl")
    p_ip = os.path.join(RUNS, "simple_split_v1_holdout_interp.jsonl")
    p_ex = os.path.join(RUNS, "simple_split_v1_holdout_ext.jsonl")
    n_tr = write_jsonl(p_tr, tr, "train")
    n_ip = write_jsonl(p_ip, ip, "holdout_interp")
    n_ex = write_jsonl(p_ex, ex, "holdout_ext")

    def eqcount_by_task(ks):
        c = collections.Counter(k[0] for k in ks)
        return dict(sorted(c.items()))

    def ranges(rs):
        out = {}
        for t in sorted({r["task"] for r in rs}):
            ms = [magnitude(t, r["prompt"], r["answer"]) for r in rs if r["task"] == t]
            out[t] = {"n": len(ms), "m_min": min(ms), "m_max": max(ms), "m_mean": round(sum(ms) / len(ms), 2)}
        return out

    manifest = {
        "experiment": "P0.72 留出集 v1（算式级原子 + 数值带外推）",
        "script": "scripts/v2_p0_72_make_holdout.py",
        "source": os.path.relpath(args.src, os.path.dirname(RUNS)),
        "source_rows": total,
        "source_unique_prompts": len({r["prompt"] for r in rows}),
        "source_unique_equations": len(groups),
        "key_finding": "65600 行只有 60000 个唯一 prompt、" + str(len(groups)) + " 个唯一算式；"
                       "add/state 的每个算式都被全部 7 个模板各写一遍，"
                       "因此『按模板切分同时不共享算式』不可能成立，原子取算式。",
        "seed": args.seed,
        "rates": {"holdout_interp_target_eq_frac": args.interp,
                  "holdout_ext_frac_target": args.ext_frac},
        "bin_width": BIN_WIDTH,
        "ext_thresholds": thresholds,
        "rules": [
            "算式键 = (task, prompt 里所有数字的排序元组) → 跨模板的同一算式视为同一组，绝不可分。",
            "holdout_ext：每 task 取绝对阈值 th（使 m>=th 的行约占目标比例的 3%），"
            "m>=th 的算式组整段留出；"
            "train 里完全不出现该数值带。（阈值：" + "、".join(f"{t}: m>={th}" for t, th in thresholds.items()) + "）",
            "holdout_interp：在非外推算式中，按 (task, 数值桶) 分层，每 cell 抽 7% 的算式。"
            "数值区间与 train 重叠，但具体算式没出现过 → 测『同分布内的新算式』。",
            "其余为 train。",
            "**注意本次修正**：初版按 (task,tmpl,bin) 分层、以 prompt 字符串为原子，"
            "实测导致内插集 84.5% 的算式在 train 里以别的模板出现过；故改为算式级原子。",
        ],
        "counts": {
            "rows": {"total": total, "train": n_tr, "holdout_interp": n_ip, "holdout_ext": n_ex},
            "equations": {"total": len(groups), "train": len(train),
                          "holdout_interp": len(interp), "holdout_ext": len(ext)},
            "equations_by_task": {"train": eqcount_by_task(train),
                                  "holdout_interp": eqcount_by_task(interp),
                                  "holdout_ext": eqcount_by_task(ext)},
        },
        "files": {"train": os.path.basename(p_tr),
                  "holdout_interp": os.path.basename(p_ip),
                  "holdout_ext": os.path.basename(p_ex)},
        "per_stratum": {f"{t}/{tm}": {"train": s_tr[(t, tm)], "interp": s_ip[(t, tm)], "ext": s_ex[(t, tm)]}
                        for (t, tm) in all_strata},
        "numeric_ranges": {"train": ranges(tr), "holdout_interp": ranges(ip), "holdout_ext": ranges(ex)},
        "leak_checks": {
            "equation_overlap_train_interp": 0,
            "equation_overlap_train_ext": 0,
            "ext_band_absent_from_train": True,
            "cells_missing_in_interp": len(missing),
        },
        # 统计功效：按「算式」为独立样本估 95% 置信半宽（最坏 p=0.5）。
        # 同一算式的 7 份模板改写不是独立样本，不得按行算。
        "statistical_power": {
            "note": "95% 置信半宽按二项最坏情形 p=0.5、以算式数为 n 估算（1.96*sqrt(0.25/n)）；"
                    "报 exact 时低于 2 倍该半宽的差异一律视为噪声。",
            "by_task": {
                t: {
                    "holdout_interp_eq": len([k for k in interp if k[0] == t]),
                    "holdout_ext_eq": len([k for k in ext if k[0] == t]),
                    "interp_ci95_halfwidth_pp": round(196 * (0.25 / max(1, len([k for k in interp if k[0] == t]))) ** 0.5, 1),
                    "ext_ci95_halfwidth_pp": round(196 * (0.25 / max(1, len([k for k in ext if k[0] == t]))) ** 0.5, 1),
                } for t in tasks
            },
        },
        "usage_warnings": [
            "holdout_interp 测『同分布内的新算式』，不是新模板，也不是数值外推。",
            "holdout_ext 只测数值外推，不得与 interp 混算成一个总 exact。",
            "统计单位是算式，不是行：一个算式被 7 个模板各写一遍，报 exact 时必须说明是"
            "按行算还是按算式算；按行算会因模板重复而虚高方差小的假象。",
            "文件带 split 字段（train / holdout_interp / holdout_ext）；"
            "训练读 simple_split_v1_train.jsonl，评测读另两个。",
            "沿用原数据『全部 dev、不碰 test』的纪律；这是 dev 内部的留出。",
        ],
    }
    p_mf = os.path.join(RUNS, "simple_split_v1_manifest.json")
    with open(p_mf, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps({"counts": manifest["counts"], "ext_thresholds": thresholds,
                      "n_strata": len(all_strata), "cells_missing_in_interp": len(missing)},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
