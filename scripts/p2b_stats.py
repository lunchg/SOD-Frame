"""P2b summary + paired comparison against the P2 lambda_d=0 checkpoint."""
import json
import os
import random

RUNS = r"D:\SeaCoT\runs"


def load(name):
    with open(os.path.join(RUNS, name), encoding="utf-8") as f:
        return json.load(f)


def steps_of(run):
    rows = []
    for line in open(os.path.join(RUNS, "train_%s.jsonl" % run), encoding="utf-8"):
        r = json.loads(line)
        if r.get("type") == "step":
            rows.append(r)
    return rows


def summarize(rows, kind):
    ce = [r["ce"] for r in rows]
    if kind == "p2b":
        H = [r["H_E"] for r in rows]
        lent = [r["L_ent"] for r in rows]
        active = sum(1 for x in lent if x > 0)
    else:
        H = [r["E_entropy"] for r in rows]
        lent = [0.0] * len(rows)
        active = 0
    return {
        "logged_points": len(rows),
        "ce_mean": round(sum(ce) / len(ce), 4),
        "ce_last": round(ce[-1], 4),
        "H_first": round(H[0], 4), "H_last": round(H[-1], 4),
        "H_min": round(min(H), 4), "H_max": round(max(H), 4),
        "L_ent_active_points": active,
        "L_ent_last": round(lent[-1], 5),
        "gate_last": round(rows[-1]["gate"], 7),
        "wo_r_norm_last": round(rows[-1]["wo_r_norm"], 3),
        "sea_grad_norm_last": round(rows[-1]["sea_grad_norm"], 5),
    }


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
    p2b = summarize(steps_of("p2b"), "p2b")
    lam0 = summarize(steps_of("lambda0"), "lambda0")
    dev = {}
    for run in ("p2b", "lambda0"):
        d = load("eval_%s_sea_dev.json" % run)
        dev[run] = {"accuracy": d["accuracy"], "by_steps": d["by_steps"],
                    "by_task": d["by_task"], "latency_ms_mean": d["latency_ms_mean"],
                    "generated_tokens_mean": d["generated_tokens_mean"]}
    a = [x["ok"] for x in load("eval_p2b_sea_dev.json")["samples"]]
    b = [x["ok"] for x in load("eval_lambda0_sea_dev.json")["samples"]]
    cmp = boot(a, b)
    rep = {"generated": "2026-11-29 (Asia/Shanghai) P2b",
           "config": {"loss": "CE + 0.5*max(0, 1.4 - H(E))", "lam_ent": 0.5, "h_min": 1.4,
                      "distill": "removed (teacher pass removed)", "steps": 4800,
                      "epochs": 2, "lr": 5e-4, "T": 384, "B": 1, "seed": 0},
           "train": {"p2b": p2b, "lambda0": lam0},
           "dev": dev,
           "p2b_vs_lambda0_dev": cmp}
    json.dump(rep, open(os.path.join(RUNS, "p2b_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
