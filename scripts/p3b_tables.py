"""Assemble P3b tables: test main, K scan, five-column dev, error categories."""
import json
import os
import random

RUNS = r"D:\SeaCoT\runs"


def load(name):
    with open(os.path.join(RUNS, name), encoding="utf-8") as f:
        return json.load(f)


def boot(a, b, n=10000, seed=0):
    rng = random.Random(seed)
    d = [int(x) - int(y) for x, y in zip(a, b)]
    N = len(d)
    means = []
    for _ in range(n):
        s = 0
        for _ in range(N):
            s += d[rng.randrange(N)]
        means.append(s / N)
    means.sort()
    return {"diff": sum(d) / N, "ci95": [means[int(0.025 * n)], means[int(0.975 * n)]],
            "n": N, "a_acc": sum(a) / N, "b_acc": sum(b) / N}


def main():
    test_sea = load("eval_p2b_sea_test.json")
    test_nosea = load("eval_p2b_nosea_test.json")
    dev_sea = load("eval_p2b_sea_dev.json")
    dev_nosea = load("eval_p2b_nosea_dev.json")
    kscan = load("p3b_kscan_dev.json")
    err = load("p3b_error_analysis.json")
    weak = load("eval_p3a_cot_dev.json")
    strong = load("eval_p3b_cot_strong_dev.json")
    direct = load("eval_p3a_direct_dev.json")

    def okmap(d, key="ok_lenient"):
        return {s["id"]: s.get(key, s["ok"]) for s in d["samples"]}

    ids = [s["id"] for s in test_sea["samples"]]
    test_pairs = {
        "sea_minus_nosea_test": boot([okmap(test_sea)[i] for i in ids],
                                     [okmap(test_nosea)[i] for i in ids]),
    }
    dids = [s["id"] for s in dev_sea["samples"]]
    dm = {k: okmap(v) for k, v in {"sea": dev_sea, "nosea": dev_nosea,
                                    "weak": weak, "strong": strong,
                                    "direct": direct}.items()}
    dev_pairs = {
        "sea_minus_nosea": boot([dm["sea"][i] for i in dids], [dm["nosea"][i] for i in dids]),
        "weak_cot_minus_sea": boot([dm["weak"][i] for i in dids], [dm["sea"][i] for i in dids]),
        "strong_cot_minus_sea": boot([dm["strong"][i] for i in dids], [dm["sea"][i] for i in dids]),
        "direct_minus_sea": boot([dm["direct"][i] for i in dids], [dm["sea"][i] for i in dids]),
        "strong_minus_weak": boot([dm["strong"][i] for i in dids], [dm["weak"][i] for i in dids]),
    }

    def strict_acc(d):
        if d.get("accuracy_strict") is not None:
            return d["accuracy_strict"]
        ss = d.get("samples", [])
        if ss and all("strict" in s for s in ss):
            return sum(1 for s in ss if s["strict"] and s["ok"]) / len(ss)
        return d.get("accuracy")

    def col(d, strict_key=None):
        return {
            "accuracy_lenient": d.get("accuracy_lenient", d.get("accuracy")),
            "accuracy_strict": strict_acc(d),
            "by_steps_lenient": d.get("by_steps_lenient", d.get("by_steps")),
            "by_steps_strict": d.get("by_steps_strict"),
            "generated_tokens_mean": d.get("generated_tokens_mean"),
            "latency_ms_mean": d.get("latency_ms_mean"),
            "format_rate": d.get("strict_answer_marker_rate"),
        }

    rep = {
        "generated": "2026-11-29 (Asia/Shanghai) P3b",
        "test_main": {
            "n": len(test_sea["samples"]),
            "sea": col(test_sea), "nosea": col(test_nosea),
            "paired": test_pairs,
        },
        "kscan_dev": kscan,
        "five_column_dev": {
            "cot_weak": col(weak), "cot_strong": col(strong),
            "direct": col(direct), "sea": col(dev_sea), "nosea": col(dev_nosea),
            "paired": dev_pairs,
        },
        "error_analysis": {
            "wrong_n": err["wrong_n"], "categories": err["categories"],
            "by_task": err["by_task"],
            "manual_note": "50 条分层抽样已人工复核；规则分类与人工一致（无格式错，incomplete 仅 1 条）",
        },
    }
    json.dump(rep, open(os.path.join(RUNS, "p3b_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2)[:4000])


if __name__ == "__main__":
    main()
