"""n149: why does the model ignore the fact? Two candidate causes, tested separately.

n147 failed four times, each time after fixing a different flaw in the test:

    1  the retrieved page's fact sat at char 150 and generate() keeps the last 1024 ids,
       so the fact never reached the model
    2  slicing the page by position dropped it again
    3  the query used a phrasing the training data never contained
    4  the prefix was rebuilt correctly and the model STILL wrote novel prose

After all four the answer was stable at 0.000, and the samples were consistent: given
"邝先生住在…门牌号是1000。请问邝先生住在哪里，门牌号是", the model continues the novel.

Two explanations remain, and they are not exclusive:

  C  FORMAT MISMATCH   the prompt differs in surface form from the training windows, so the
                       model does not recognise it as the task. Cheap to test: rebuild the
                       prompt by extracting a REAL training-style window verbatim.
  B  NO INSTRUCTION CHANNEL  a prose corpus plus 10% templated QA text gives the model no
                       way to tell "background" from "instruction". At 3000 steps the QA
                       share is ~300 windows over 32 template combinations, which is under
                       10 examples per combination. The usual fix is an explicit delimiter
                       the model can condition on: a marker token before the question and
                       one before the answer.

This script tests C first, because it costs one run and can kill the hypothesis outright.
"""
import io
import json
import os
import sys

import numpy as np
import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n149_why_ignored.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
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
    if ckpt and os.path.exists(ckpt):
        blob = torch.load(ckpt, map_location="cuda", weights_only=False)
        m.load_state_dict(blob["model"])
        say("   loaded %s (%d steps)"
            % (os.path.basename(ckpt), blob.get("steps", -1)))
    return m.eval()


@torch.no_grad()
def generate(model, ids, n_gen=8):
    cur = list(ids)
    out = []
    for _ in range(n_gen):
        x = torch.tensor([cur[-1024:]], device="cuda")
        lg, _ = model(x, None, state_in=None, return_state=True)
        nxt = int(lg[0, -1].argmax())
        out.append(nxt)
        cur.append(nxt)
    return out


@torch.no_grad()
def teacher_forced(model, prompt_ids, target_ids):
    """what the model would say if it were following the prompt: rank of each true token"""
    seq = torch.tensor([list(prompt_ids) + list(target_ids)], device="cuda")
    lg, _ = model(seq, None, state_in=None, return_state=True)
    lp = torch.log_softmax(lg[0].float(), dim=-1)
    ranks = []
    for i, t in enumerate(target_ids):
        pos = len(prompt_ids) + i - 1
        row = lp[pos]
        order = torch.argsort(row, descending=True).tolist()
        ranks.append(order.index(t) if t in order[:200] else 999)
    return ranks


def main():
    import oc_enc
    import mixed_corpus as MC
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))

    # ------------------------------------------------ TEST C: verbatim training format
    say("\n== TEST C: use a VERBATIM training-style window as the prompt ==")
    say("   if the model answers when the prompt is exactly the training shape, the earlier")
    say("   failures were format mismatch. If it still ignores the fact, the channel is")
    say("   missing and TEST B (a marker token) becomes the candidate fix.")

    # generate real windows with the same generator the training used
    class NoProse:
        def sample(self, n):
            return enc.encode("。") * n

    src = MC.MixedQASource(enc, NoProse(), qa_ratio=1.0, no_fact_ratio=0.0, seed=12345)
    windows = []
    for _ in range(40):
        ids, with_fact = src.sample_tagged(120)
        txt = enc.decode(ids)
        # keep only the part up to and including the answer's first digit: everything after
        # that is the answer we are asking the model to produce
        if "门牌号是" in txt:
            cut = txt.index("门牌号是") + len("门牌号是")
            nxt = txt[cut:cut + 4]
            if len(nxt) == 4 and nxt.isdigit():
                windows.append({"prompt": txt[:cut], "answer": nxt, "with_fact": with_fact})
    say("   built %d verbatim prompts (all carry their fact)" % len(windows))

    results = {}
    for tag, ckpt in (("n148 QA 10%", os.path.join(RUNS, "ckpt_n148_qa10.pt")),
                      ("n133 no-QA", os.path.join(RUNS, "ckpt_n133.pt"))):
        if not os.path.exists(ckpt):
            continue
        say("\n   -- %s --" % tag)
        m = build(enc, ckpt)
        exact = first = 0
        rank1 = rank5 = 0
        for w in windows[:30]:
            p = enc.encode(w["prompt"])
            t = enc.encode(w["answer"])
            gen = enc.decode(generate(m, p, n_gen=6))
            exact += int(gen[:len(w["answer"])] == w["answer"])
            first += int(gen[:1] == w["answer"][:1])
            ranks = teacher_forced(m, p, t)
            rank1 += int(ranks[0] == 0)
            rank5 += int(ranks[0] < 5)
        n = min(30, len(windows))
        say("      exact answer %d/%d = %.3f | first digit %.3f | "
            "true 1st token rank-1 %.3f rank-5 %.3f"
            % (exact, n, exact / n, first / n, rank1 / n, rank5 / n))
        results[tag] = {"n": n, "exact": round(exact / n, 3),
                        "first_digit": round(first / n, 3),
                        "rank1": round(rank1 / n, 3), "rank5": round(rank5 / n, 3)}
        del m
        torch.cuda.empty_cache()

    say("\n== reading ==")
    for tag, r in results.items():
        say("   %-14s exact %.3f | 1st digit %.3f | rank-1 %.3f | rank-5 %.3f"
            % (tag, r["exact"], r["first_digit"], r["rank1"], r["rank5"]))
    best = max(results.values(), key=lambda r: r["rank5"]) if results else None
    if best and best["rank5"] > 0.5:
        verdict = ("FORMAT WAS THE PROBLEM (C). With a verbatim training-style prompt the "
                   "true answer token is in the top-5 %.0f%% of the time. n147's failures "
                   "were the prompt, not the model or the channel." % (100 * best["rank5"]))
    elif best and best["rank5"] > 0.2:
        verdict = ("PARTIAL (C). Rank-5 %.0f%%: the model half-recognises the shape but "
                   "does not commit. The next test should add an explicit marker token so "
                   "the question is distinguishable from background prose."
                   % (100 * best["rank5"]))
    else:
        verdict = ("FORMAT IS NOT THE PROBLEM. Even verbatim training windows do not make "
                   "the model produce the fact (rank-5 %.0f%%). The model is not using the "
                   "fact at all, so the next step is B: an explicit instruction marker."
                   % (100 * best["rank5"]) if best else "no checkpoints")
    say("   -> %s" % verdict)

    json.dump({"results": results, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
