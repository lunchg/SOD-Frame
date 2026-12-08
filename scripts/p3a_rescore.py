"""Rescore P3a baselines from saved raw generations with a task-aware final-answer extractor.

No regeneration. Applies the same extraction policy to CoT and direct baselines:
  1) an explicit "答案：" line wins;
  2) state: the last three numbers (x,y,z);
  3) list: the last bracketed list;
  4) otherwise: the last number in the text.
"""
import json
import os
import re

RUNS = r"D:\SeaCoT\runs"


def norm(s):
    s = s.strip().lower()
    s = re.sub(r"\s+", "", s)
    return s.rstrip("。.!?；;，,")


def extract(raw, task):
    m = re.findall(r"答案[:：]\s*([^\n]+)", raw)
    if m:
        return m[-1].strip()
    if task == "state":
        nums = re.findall(r"-?\d+", raw)
        if len(nums) >= 3:
            return ",".join(nums[-3:])
    if task == "list":
        lists = re.findall(r"\[[^\[\]]*\]", raw)
        if lists:
            return lists[-1]
    nums = re.findall(r"-?\d+", raw)
    if nums:
        return nums[-1]
    return raw.strip().splitlines()[-1] if raw.strip() else ""


def rescore(name):
    path = os.path.join(RUNS, name)
    d = json.load(open(path, encoding="utf-8"))
    correct = 0
    per_step, per_task = {}, {}
    strict_n = 0
    for s in d["samples"]:
        pred = extract(s["raw"], s["task"])
        ok = norm(pred) == norm(s["gold"])
        s["pred"] = pred
        s["ok"] = bool(ok)
        s["strict"] = bool(re.findall(r"答案[:：]", s["raw"]))
        strict_n += int(s["strict"])
        correct += int(ok)
        per_step.setdefault(s["steps"], [0, 0]); per_step[s["steps"]][0] += int(ok); per_step[s["steps"]][1] += 1
        per_task.setdefault(s["task"], [0, 0]); per_task[s["task"]][0] += int(ok); per_task[s["task"]][1] += 1
    d["accuracy"] = correct / len(d["samples"])
    d["by_steps"] = {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                     for k, v in sorted(per_step.items())}
    d["by_task"] = {k: {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                    for k, v in sorted(per_task.items())}
    d["strict_answer_marker_rate"] = strict_n / len(d["samples"])
    d["extraction"] = "task-aware final-answer extraction (see p3a_rescore.py)"
    json.dump(d, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(name, "acc %.4f" % d["accuracy"], "marker %.3f" % d["strict_answer_marker_rate"],
          {k: round(v["acc"], 4) for k, v in d["by_steps"].items()},
          {k: round(v["acc"], 4) for k, v in d["by_task"].items()})


if __name__ == "__main__":
    rescore("eval_p3a_cot_dev.json")
    rescore("eval_p3a_direct_dev.json")
