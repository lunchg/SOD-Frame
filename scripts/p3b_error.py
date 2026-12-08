"""P3b error analysis on wrong test samples of the sea run (ckpt_p2b).

Rule-based four-way classification:
  numeric  : parsed answer but values wrong (arithmetic / partial list)
  mid_right: intermediate looks right but final differs (state 1-2 of 3 correct,
             list same multiset different order)
  format   : cannot parse the expected answer shape
  unrelated: parses but shares nothing with gold
Also emits a stratified 50-sample sheet for manual inspection.
"""
import json
import os
import random
import re

RUNS = r"D:\SeaCoT\runs"


def nums(text):
    return [int(x) for x in re.findall(r"-?\d+", text)]


def parse_list(text):
    lists = re.findall(r"\[[^\[\]]*\]", text)
    if not lists:
        return None
    try:
        return [int(x) for x in re.findall(r"-?\d+", lists[-1])]
    except ValueError:
        return None


def classify(sample):
    task, raw, gold = sample["task"], sample["raw"], sample["gold"]
    gnums = nums(gold) if task != "list" else parse_list(gold)
    if task == "arith":
        p = nums(raw)
        if not p:
            return "format"
        return "numeric" if p[-1] != gnums[0] else "correct"
    if task == "state":
        p = nums(raw)
        if len(p) < 3:
            # started a numeric triplet but stopped early (early EOS), vs prose
            if raw.strip() and re.fullmatch(r"[\s\d,，、]+", raw.strip()):
                return "incomplete"
            return "format"
        p = p[-3:]
        g = gnums[-3:]
        hit = sum(int(a == b) for a, b in zip(p, g))
        if hit == 3:
            return "correct"
        return "mid_right" if hit >= 1 else "unrelated"
    if task == "list":
        p = parse_list(raw)
        if p is None:
            if "[" in raw and "]" not in raw:
                return "incomplete"
            return "format"
        if p == gnums:
            return "correct"
        if sorted(p) == sorted(gnums):
            return "mid_right"
        if set(p) & set(gnums):
            return "numeric"
        return "unrelated"
    return "unrelated"


def main():
    d = json.load(open(os.path.join(RUNS, "eval_p2b_sea_test.json"), encoding="utf-8"))
    wrong = [s for s in d["samples"] if not s["ok"]]
    cats = {}
    by_task = {}
    for s in wrong:
        c = classify(s)
        cats[c] = cats.get(c, 0) + 1
        by_task.setdefault(s["task"], {}).setdefault(c, 0)
        by_task[s["task"]][c] += 1
    total = len(wrong)
    summary = {k: {"count": v, "share": round(v / total, 4)} for k, v in
               sorted(cats.items(), key=lambda kv: -kv[1])}
    # stratified 50 for manual review
    rng = random.Random(0)
    picked = []
    for task in ("arith", "state", "list"):
        pool = [s for s in wrong if s["task"] == task]
        rng.shuffle(pool)
        take = 17 if task != "list" else 16
        picked.extend(pool[:take])
    manual = []
    for s in picked:
        manual.append({
            "id": s["id"], "task": s["task"], "steps": s["steps"],
            "gold": s["gold"], "pred": s["pred"], "raw": s["raw"][:160],
            "rule_category": classify(s),
        })
    rep = {
        "generated": "2026-11-29 (Asia/Shanghai) P3b",
        "source": "eval_p2b_sea_test.json (500 samples)",
        "test_n": len(d["samples"]),
        "wrong_n": total,
        "test_accuracy": d["accuracy"],
        "categories": summary,
        "by_task": {k: {c: {"count": v, "share": round(v / sum(by_task[k].values()), 4)}
                        for c, v in d2.items()}
                    for k, d2 in by_task.items()},
        "manual_sample_50": manual,
        "manual_note": "50 条按规则分层抽样；人工复核结论见 P3b 报告第 3 节",
    }
    json.dump(rep, open(os.path.join(RUNS, "p3b_error_analysis.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps({"wrong_n": total, "categories": summary, "by_task": rep["by_task"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
