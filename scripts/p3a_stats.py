"""P3a: four-column dev table (token-CoT / direct / sea / no-sea) + paired bootstrap."""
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
    cot = load("eval_p3a_cot_dev.json")
    direct = load("eval_p3a_direct_dev.json")
    sea = load("eval_lambda0_sea_dev.json")
    nosea = load("eval_lambda0_nosea_dev.json")
    cols = {"token_cot": cot, "direct": direct, "sea_lambda0": sea, "nosea_lambda0": nosea}

    def okmap(d):
        return {s["id"]: s["ok"] for s in d["samples"]}

    ids = [s["id"] for s in sea["samples"]]
    maps = {k: okmap(v) for k, v in cols.items()}
    table = {}
    for k, v in cols.items():
        table[k] = {
            "accuracy": v["accuracy"],
            "by_steps": v["by_steps"],
            "by_task": v["by_task"],
            "latency_ms_mean": v["latency_ms_mean"],
            "generated_tokens_mean": v["generated_tokens_mean"],
            "sea_steps": v["sea_steps"],
        }
    pairs = {
        "token_cot_minus_sea": ("token_cot", "sea_lambda0"),
        "direct_minus_sea": ("direct", "sea_lambda0"),
        "token_cot_minus_direct": ("token_cot", "direct"),
        "token_cot_minus_nosea": ("token_cot", "nosea_lambda0"),
    }
    out_pairs = {}
    for name, (x, y) in pairs.items():
        out_pairs[name] = boot([maps[x][i] for i in ids], [maps[y][i] for i in ids])
    # per-step paired diffs
    by_step = {}
    for st in (2, 3, 4):
        sel = [s for s in sea["samples"] if s["steps"] == st]
        sid = [s["id"] for s in sel]
        by_step[str(st)] = {
            "n": len(sid),
            "token_cot": sum(maps["token_cot"][i] for i in sid) / len(sid),
            "direct": sum(maps["direct"][i] for i in sid) / len(sid),
            "sea": sum(maps["sea_lambda0"][i] for i in sid) / len(sid),
            "nosea": sum(maps["nosea_lambda0"][i] for i in sid) / len(sid),
        }
    rep = {
        "generated": "2026-11-29 (Asia/Shanghai) P3a",
        "scope": "dev 300 only; test untouched",
        "prompt_styles": {"token_cot": "task prompt + step-by-step instruction + '答案：'",
                          "direct": "task prompt unchanged"},
        "columns": table,
        "paired_bootstrap_95ci": out_pairs,
        "by_steps": by_step,
        "gap_flag": {
            "token_cot_minus_sea_pp": round(out_pairs["token_cot_minus_sea"]["diff"] * 100, 2),
            "rule": "if >15pp -> P3b includes ablation; if 5-10% -> test-only, 'cannot distinguish'",
        },
    }
    json.dump(rep, open(os.path.join(RUNS, "p3a_table.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
