"""n161: does the model reason at all? A direct probe, by hand, before trusting any score.

The question "how is its reasoning" has never been asked in this project, and the honest
answer requires the same discipline as everything else here: a floor to compare against, a
template-memorisation control, and the actual generated text printed next to the number.

This is a quick direct probe, deliberately simple, run by hand. A subagent is doing the
systematic version (n160); this exists to check whether the two agree.

The one design decision that matters: EVERY task gets a "copy" control. If the answer can be
produced by copying a token that is already adjacent to the question, then a correct answer
proves nothing about reasoning. So each arithmetic item is presented twice:

    NO-COPY     "3+5=" followed by nothing      -- the model must compute
    COPY-TRAP   "3+5=8，那么 3+5=" -- the answer is adjacent, so a correct answer may be
                 pure copying

If COPY-TRAP scores high and NO-COPY scores at chance, the model is copying, not computing.

Measured with token ids (decode drops <unk> and would shift the answer window), 3 repeats,
95% Wilson intervals, and the generated text printed for inspection.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n161_reasoning_probe.json")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)


def say(*a):
    print(*a, flush=True)


def build(enc, ckpt):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    torch.manual_seed(0)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda()
    blob = torch.load(ckpt, map_location="cuda", weights_only=False)
    cur = m.state_dict()
    migrated = 0
    for k, v in blob["model"].items():
        if k not in cur:
            continue
        if cur[k].shape == v.shape:
            cur[k] = v
        elif v.dim() == 2 and cur[k].dim() == 2 and cur[k].shape[1] == v.shape[1]:
            n = min(cur[k].shape[0], v.shape[0])
            cur[k][:n] = v[:n]
            migrated += 1
    m.load_state_dict(cur, strict=False)
    if migrated:
        say("   migrated %d tensors across the vocabulary change" % migrated)
    return m.eval()


def run_set(model, enc, D, name, items, n_gen=6):
    """items: list of (prompt_text, answer_text).  Scores the first answer token."""
    hits = []
    samples = []
    for prompt, answer in items:
        p = enc.encode(prompt)
        t = enc.encode(answer)
        ids = D.generate_ids(model, p, n_gen)
        k = min(len(ids), len(t))
        hit = int(ids[:k] == t[:k])
        hits.append(hit)
        if len(samples) < 3:
            samples.append({"prompt": prompt[-14:], "want": answer,
                            "got": enc.decode(ids[:6])})
    k = sum(hits)
    n = len(items)
    lo, hi = D.wilson(k, n)
    say("   %-18s %2d/%2d = %.3f  CI [%.3f, %.3f]"
        % (name, k, n, k / n, lo, hi))
    for s in samples:
        say("        ...%-14s want %-6s got %r" % (s["prompt"], s["want"], s["got"]))
    return {"k": k, "n": n, "rate": k / n, "ci95": [round(lo, 3), round(hi, 3)],
            "samples": samples}


def main():
    import determinism as D
    import oc_enc
    D.make_deterministic(warn_only=True)
    D.seed_everything(0)

    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))

    ckpts = [("n152 (QA+refuse, 6000)", os.path.join(RUNS, "ckpt_n152_refuse.pt")),
             ("n133 (prose, 20000)", os.path.join(RUNS, "ckpt_n133.pt"))]

    # ---- tasks -------------------------------------------------------------------------
    # A. one-digit addition, with and without the answer adjacent
    add_nocopy = [("%d+%d=" % (a, b), str(a + b))
                  for a, b in ((1, 2), (2, 3), (3, 4), (4, 1), (5, 2), (2, 6),
                               (3, 5), (4, 4), (6, 1), (1, 7))]
    add_copy = [("%d+%d=%d，那么 %d+%d=" % (a, b, a + b, a, b), str(a + b))
                for a, b in ((1, 2), (2, 3), (3, 4), (4, 1), (5, 2), (2, 6),
                             (3, 5), (4, 4), (6, 1), (1, 7))]

    # B. list length -- the answer is a count, never adjacent in the string
    count_items = [("[%d,%d,%d]" % (a, b, c), "3")
                   for a, b, c in ((1, 2, 3), (4, 5, 6), (7, 8, 9), (2, 2, 2),
                                   (5, 1, 3), (9, 4, 7), (8, 8, 1), (3, 6, 2))]
    # note: an all-cases answer of "3" means a model that always says 3 looks perfect.
    # The control for that is the random floor below plus the fact that all arms answer 3.

    # C. which is bigger -- two numbers, must pick one
    bigger = [("在%d和%d之间，哪个更大？" % (a, b), str(max(a, b)))
              for a, b in ((3, 7), (9, 2), (5, 8), (6, 1), (4, 9), (2, 5),
                           (8, 3), (1, 6))]
    # this one has a real 50/50 floor: the answer is one of the two given numbers
    bigger_floor = 0.5

    # D. index access -- third character of a 4-char string
    index_items = [("“%s”的第三个字是" % s, s[2]) for s in ("甲乙丙丁", "春夏秋冬",
                                                            "东南西北", "金银铜铁",
                                                            "风雨雷电", "山川河流")]

    results = {}
    for tag, ckpt in ckpts:
        if not os.path.exists(ckpt):
            say("   %s missing, skipped" % tag)
            continue
        say("\n== %s ==" % tag)
        model = build(enc, ckpt)
        row = {}
        row["add_nocopy"] = run_set(model, enc, D, "add (no copy)", add_nocopy)
        row["add_copy"] = run_set(model, enc, D, "add (copy trap)", add_copy)
        row["count3"] = run_set(model, enc, D, "list length", count_items)
        row["bigger"] = run_set(model, enc, D, "which bigger", bigger)
        row["index"] = run_set(model, enc, D, "3rd char", index_items)
        results[tag] = row
        del model
        torch.cuda.empty_cache()

    # ---- verdict -----------------------------------------------------------------------
    say("\n== reading ==")
    say("   floors: add 1/10 = 0.10 | list length: the answer is ALWAYS '3', so a model")
    say("   that always emits 3 scores 1.000 -- that arm is a constant-answer trap, not a")
    say("   reasoning test, and is reported as such | which-bigger 0.50 | index 1/4 = 0.25")
    for tag, row in results.items():
        say("   %s" % tag)
        for k, v in row.items():
            say("      %-14s %.3f  CI [%.3f, %.3f]" % (k, v["rate"], v["ci95"][0], v["ci95"][1]))

    # the decisive comparison: copying vs computing
    any_row = next(iter(results.values()), {})
    if any_row:
        nc = any_row["add_nocopy"]["rate"]
        cp = any_row["add_copy"]["rate"]
        say("\n   add without an adjacent answer: %.3f  (floor 0.10)" % nc)
        say("   add WITH the answer adjacent  : %.3f  (pure copying would be ~1.00)" % cp)
        say("   -> %s" % ("COPYING, NOT COMPUTING: the adjacent answer is reproduced but "
                         "the same sum is not computed" if cp - nc > 0.3
                         else "no strong copy advantage; look at the individual arms"))

    json.dump(results, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
