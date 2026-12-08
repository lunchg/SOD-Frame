"""P3b: recompute strict vs lenient correctness for sea / no-sea evals (dev+test)."""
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
    return nums[-1] if nums else raw.strip()


def rescore(path):
    d = json.load(open(path, encoding="utf-8"))
    strict = lenient = 0
    per_step = {}
    for s in d["samples"]:
        raw = s.get("raw", s.get("pred", ""))
        ok_s = norm(raw) == norm(s["gold"])
        pred = extract(raw, s["task"])
        ok_l = norm(pred) == norm(s["gold"])
        s["pred_lenient"] = pred
        s["ok_strict"] = bool(ok_s)
        s["ok_lenient"] = bool(ok_l)
        strict += int(ok_s)
        lenient += int(ok_l)
        per_step.setdefault(s["steps"], [0, 0, 0])
        per_step[s["steps"]][0] += int(ok_l)
        per_step[s["steps"]][1] += 1
        per_step[s["steps"]][2] += int(ok_s)
    d["accuracy_strict"] = strict / len(d["samples"])
    d["accuracy_lenient"] = lenient / len(d["samples"])
    d["by_steps_strict"] = {str(k): {"correct": v[2], "n": v[1], "acc": v[2] / v[1]}
                            for k, v in sorted(per_step.items())}
    d["by_steps_lenient"] = {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                             for k, v in sorted(per_step.items())}
    json.dump(d, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(os.path.basename(path), "strict %.4f lenient %.4f"
          % (d["accuracy_strict"], d["accuracy_lenient"]),
          {k: round(v["acc"], 4) for k, v in d["by_steps_lenient"].items()})


if __name__ == "__main__":
    for split in ("dev", "test"):
        for mode in ("sea", "nosea"):
            p = os.path.join(RUNS, "eval_p2b_%s_%s.json" % (mode, split))
            if os.path.exists(p):
                rescore(p)
