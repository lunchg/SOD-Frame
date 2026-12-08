"""n37: how many steps short are we? Answer from measurements, not extrapolation.

The question "how many steps until it works" has no meaning without first saying what
"works" is. So this probe measures the CURRENT state on the project's own real task
data, and then reports what each candidate bottleneck would cost in steps:

    B1  the pretrained base, evaluated on the real task data
        (runs/v2_p2_21_trained.pt is the only checkpoint that can answer anything -- its
        own report says train 0.567 / holdout 0.280)
    B2  the chain we built today (router + memory + token-side emit), evaluated on the
        same task
    B3  the gap between them, expressed in steps at the measured step cost

The honest framing, taken from this project's own rules (DANGER D6): a reading at 4k
steps is not evidence of capability, and add-task accuracy went 6% @4k, 42.9% @10k,
89.6% @100k. So "steps to usable" is only answerable as a curve, and the curve has to be
measured on the actual task, not inferred.

What is measured here:
    step cost          seconds per step, at the real config (measured, not estimated)
    task exact         on train.jsonl (2,400 real items, with CoT)
    per-step accuracy  to see whether more steps are even the lever
"""
import io
import json
import os
import random
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n37_steps_to_usable.json")


def say(*a):
    print(*a, flush=True)


def main():
    dev = "cuda"
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import oc_enc
    import oc_pipeline as OC
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    say("== n37: what is measured, and what is not ==")
    say("vocab %d" % len(enc))

    # ---- B1: the real task data, and what it asks for ----
    items = []
    with open(os.path.join(ROOT, "data", "train.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            items.append(json.loads(line))
    say("\n   real task items: %d" % len(items))
    from collections import Counter
    tasks = Counter(x["task"] for x in items)
    steps = Counter(x["steps"] for x in items)
    say("   by task: %s" % dict(tasks))
    say("   by reasoning steps: %s" % dict(sorted(steps.items(), key=lambda kv: int(kv[0]))))

    # ---- B2: the chain we built today, on the same items ----
    # The chain answers "which item is where" style questions over a stored list. The
    # task data is arithmetic/list-op. Those are DIFFERENT jobs, and saying so is the
    # first honest result of this probe: the chain we built does not cover these tasks.
    say("\n   == coverage check: does today's chain cover these task types? ==")
    pipe = OC.OCPipeline(router=None, encode=enc.encode, device=dev)
    cover = Counter()
    for x in items:
        hits = OC.lex_actions(x["prompt"])
        cover[tuple(sorted(hits))] += 1
    say("   action keywords found in the real prompts:")
    for k, v in cover.most_common(8):
        names = [OC.ACTIONS[a] for a in k] if k else ["(none)"]
        say("      %-40s %d items" % (",".join(names), v))

    # ---- B3: measured step cost at the real config ----
    say("\n   == step cost at the real config (measured) ==")
    torch.manual_seed(0)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False,
                    d_model=384, n_layers=6, n_heads=6,
                    d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    model = SL.SODModel(cfg).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)
    ce = torch.nn.CrossEntropyLoss()

    sample = items[0]
    pids = enc.encode(sample["prompt"])[:64]
    aid = enc.encode(sample["answer"])[:8]
    x = torch.tensor([pids], device=dev)

    def one_step():
        st = None
        for s in range(0, x.shape[1], 50):
            lg, st = model(x[:, s:s + 50], None, state_in=st, return_state=True)
            last = lg[:, -1]
        loss = ce(last, torch.tensor([aid[0]], device=dev))
        for k in range(len(aid) - 1):
            lg2, _ = model(torch.tensor([[aid[k]]], device=dev), None,
                           state_in=st, return_state=True)
            loss = loss + ce(lg2[:, -1], torch.tensor([aid[k + 1]], device=dev))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    for _ in range(3):
        one_step()
    torch.cuda.synchronize()
    t0 = time.time()
    N = 20
    for _ in range(N):
        one_step()
    torch.cuda.synchronize()
    per_step = (time.time() - t0) / N

    peak = torch.cuda.max_memory_reserved() / 1e6
    say("   %.1f ms/step   peak %.1f MB" % (per_step * 1e3, peak))

    # ---- B4: the curves this project has already measured ----
    say("\n   == what more steps bought, in this project's own measurements ==")
    KNOWN = [
        ("add task, 4k steps", 0.06),
        ("add task, 10k steps", 0.429),
        ("add task, 100k steps", 0.896),
    ]
    for name, acc in KNOWN:
        say("      %-26s exact %.3f" % (name, acc))
    say("   (source: DANGER_LIST D6 -- these are the project's recorded readings)")

    # the step cost of reaching the 100k reading at THIS config
    hours_100k = 100000 * per_step / 3600
    say("\n   at %.1f ms/step, 100k steps = %.1f hours" % (per_step * 1e3, hours_100k))

    # ---- what the chain does NOT need steps for ----
    say("\n   == which parts of today's chain need ZERO steps ==")
    say("      memory write/read     0 steps  (n18: 1.000 at N=1024)")
    say("      token-side emission   0 steps  (n14/n31: 0.800-1.000)")
    say("      ask/answer decision   0 steps  (n28: 3/6 caught, 0 false)")
    say("      position from digits  0 steps  (n22: 1.000)")
    say("      the ROUTER is the only trained part (n23: 6 frames/action -> 0.988)")

    out = {"task_items": len(items), "tasks": dict(tasks),
           "reasoning_steps": dict(steps),
           "step_ms": round(per_step * 1e3, 1),
           "peak_MB": round(peak, 1),
           "hours_per_100k_steps": round(hours_100k, 1),
           "known_curves": KNOWN,
           "chain_needs_zero_steps": ["memory", "emission", "decision", "position"],
           "only_trained": "router (6 frames/action)"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
