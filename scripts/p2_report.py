"""Assemble runs/p2_report.json from memory smoke, training logs, and dev evals."""
import glob
import json
import os

RUNS = r"D:\SeaCoT\runs"


def load(name):
    with open(os.path.join(RUNS, name), encoding="utf-8") as f:
        return json.load(f)


def curve(run, every=400):
    rows = []
    for line in open(os.path.join(RUNS, "train_%s.jsonl" % run), encoding="utf-8"):
        r = json.loads(line)
        if r.get("type") != "step":
            continue
        if r["step"] == 1 or r["step"] % every == 0:
            rows.append({k: r[k] for k in ("step", "ce", "distill", "E_entropy",
                                            "lambda_d", "gate", "wo_r_norm",
                                            "sea_grad_norm", "alpha_r")})
    return rows


def stats(run):
    steps = []
    for line in open(os.path.join(RUNS, "train_%s.jsonl" % run), encoding="utf-8"):
        r = json.loads(line)
        if r.get("type") == "step":
            steps.append(r)
    ce = [r["ce"] for r in steps]
    ent = [r["E_entropy"] for r in steps if r["E_entropy"] is not None]
    return {
        "logged_points": len(steps),
        "ce_mean": round(sum(ce) / len(ce), 4),
        "ce_last": round(ce[-1], 4),
        "distill_first": round(steps[0]["distill"], 5),
        "distill_last": round(steps[-1]["distill"], 5),
        "entropy_first": round(ent[0], 4),
        "entropy_last": round(ent[-1], 4),
        "entropy_min": round(min(ent), 4),
        "entropy_baseline": 2.0768,
        "alarm_points": sum(1 for r in steps if r.get("entropy_alarm")),
        "gate_last": round(steps[-1]["gate"], 7),
        "wo_r_norm_last": round(steps[-1]["wo_r_norm"], 3),
        "alpha_r_last": round(steps[-1]["alpha_r"], 4),
        "sea_grad_norm_last": round(steps[-1]["sea_grad_norm"], 5),
    }


def main():
    rep = {
        "generated": "2026-11-29 (Asia/Shanghai) P2",
        "stage": "P2",
        "memory_smoke": load("p2_mem_smoke.json"),
        "config": {
            "model": "Qwen2.5-0.5B-Instruct", "insert_layer": 12, "n_slots": 8,
            "d_slot": 128, "K": 4, "B": 1, "T_max": 384, "dtype": "bf16",
            "epochs": 2, "train_n": 2400, "steps": 4800, "lr": 5e-4,
            "optimizer": "AdamW(wd=0.01)", "grad_clip": 1.0,
            "lambda_d": {"main": "1.0 first 20% -> linear to 0.2", "lambda0": 0.0},
            "lambda_s": 0.0, "stop_head": "interface only, no loss",
            "teacher": "same instance, no_grad, H_T detached to CPU, precomputed once",
        },
        "train_summary": {"main": stats("main"), "lambda0": stats("lambda0")},
        "curves": {"main": curve("main"), "lambda0": curve("lambda0")},
        "dev": {},
        "notes": [
            "T=384 chosen because the measured single-step peak was 1933.1 MB < 3500 MB.",
            "An earlier eval round had a bug: generate_greedy always enabled the sea, so the no-sea arm "
            "was also sea-on. Fixed with an explicit use_sea flag and all evaluations were re-run; only "
            "the corrected numbers are reported here.",
            "With the fix, sea vs no-sea changes 223/300 (main) and 207/300 (lambda0) dev predictions; "
            "main +2.33pp [0.33,4.67], lambda0 +3.00pp [0.67,5.33] paired-bootstrap 95% CI.",
            "lambda_d=1.0 raised training CE (1.40 vs 0.98) and drove stronger E-entropy collapse "
            "(0.588 vs 1.486); main-vs-lambda0 sea accuracy difference is -0.67pp [-2.33,+1.00].",
            "All absolute dev accuracies are 2.0%-5.0%, near chance for exact numeric/list answers; "
            "at 4 steps (1% vs 0%) the groups are indistinguishable (R14).",
            "test and en_mini were not used for any decision; en_mini is a sanity row only.",
        ],
    }
    for p in sorted(glob.glob(os.path.join(RUNS, "eval_*_dev.json"))):
        name = os.path.basename(p)[5:-9]  # run_mode
        d = load(os.path.basename(p))
        rep["dev"][name] = {
            "accuracy": d["accuracy"], "by_steps": d["by_steps"], "by_task": d["by_task"],
            "latency_ms_mean": d["latency_ms_mean"], "peak_mem_mb": d["peak_mem_mb"],
            "generated_tokens_mean": d["generated_tokens_mean"], "sea_steps": d["sea_steps"],
        }
    en = os.path.join(RUNS, "eval_main_sea_en_mini.json")
    if os.path.exists(en):
        d = load("eval_main_sea_en_mini.json")
        rep["en_mini_sanity"] = {"accuracy": d["accuracy"], "by_steps": d["by_steps"],
                                  "by_task": d["by_task"], "latency_ms_mean": d["latency_ms_mean"]}
    stats_path = os.path.join(RUNS, "p2_stats.json")
    if os.path.exists(stats_path):
        rep["paired_bootstrap"] = load("p2_stats.json")
    out = os.path.join(RUNS, "p2_report.json")
    json.dump(rep, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", out)
    for run in ("main", "lambda0"):
        print(run, rep["train_summary"][run])
    for k, v in rep["dev"].items():
        print(k, "acc %.4f" % v["accuracy"], {s: round(x["acc"], 4) for s, x in v["by_steps"].items()})


if __name__ == "__main__":
    main()
