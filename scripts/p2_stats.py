"""Paired bootstrap on P2 dev results (sea vs no-sea, main vs lambda0)."""
import json
import os
import random

RUNS = r"D:\SeaCoT\runs"


def load(name):
    with open(os.path.join(RUNS, name), encoding="utf-8") as f:
        return json.load(f)


def boot_diff(a, b, n=10000, seed=0):
    rng = random.Random(seed)
    d = [int(x) - int(y) for x, y in zip(a, b)]
    N = len(d)
    obs = sum(d) / N
    means = []
    for _ in range(n):
        s = 0
        for _ in range(N):
            s += d[rng.randrange(N)]
        means.append(s / N)
    means.sort()
    return {"diff": obs, "ci95": [means[int(0.025 * n)], means[int(0.975 * n)]],
            "n": N, "a_acc": sum(a) / N, "b_acc": sum(b) / N}


def main():
    out = {}
    sets = {}
    for run in ("main", "lambda0"):
        for mode in ("sea", "nosea"):
            d = load("eval_%s_%s_dev.json" % (run, mode))
            sets[(run, mode)] = d
    for run in ("main", "lambda0"):
        s = [x["ok"] for x in sets[(run, "sea")]["samples"]]
        n = [x["ok"] for x in sets[(run, "nosea")]["samples"]]
        out["%s_sea_minus_nosea" % run] = boot_diff(s, n)
        changed = sum(1 for x, y in zip(sets[(run, "sea")]["samples"],
                                        sets[(run, "nosea")]["samples"])
                      if x["pred"] != y["pred"])
        out["%s_sea_minus_nosea" % run]["prediction_changed"] = changed
    a = [x["ok"] for x in sets[("main", "sea")]["samples"]]
    b = [x["ok"] for x in sets[("lambda0", "sea")]["samples"]]
    out["sea_main_minus_lambda0"] = boot_diff(a, b)
    # per-step paired diff (sea vs nosea, pooled over runs)
    for st in (2, 3, 4):
        aa, bb = [], []
        for run in ("main", "lambda0"):
            for x, y in zip(sets[(run, "sea")]["samples"], sets[(run, "nosea")]["samples"]):
                if x["steps"] == st:
                    aa.append(x["ok"]); bb.append(y["ok"])
        out["step%d_sea_minus_nosea_pooled" % st] = boot_diff(aa, bb)
    json.dump(out, open(os.path.join(RUNS, "p2_stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
