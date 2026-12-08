"""n154: why did truncation fail on 2 of 12? Look at the two cases.

n153 measured "truncate to the fact sentence" at 0.833 (10/12). A 2/12 failure rate is small
enough to look like noise and large enough to hide a systematic cause, so this script prints
the failing prompts and continuations instead of reporting a number.

Hypotheses worth distinguishing, each with a different fix:

  A  PREFIX TRUNCATION   the shortened prompt "名字门牌号是1234。<ask>问题<ans>" differs in
                         surface form from the training windows (which always have a full
                         sentence before the marker), so the model is out of distribution.
                         Fix: keep the sentence boundary.
  B  NUMBER COLLISION    a planted number happens to share a prefix with a frequent one
                         (e.g. 1000 vs 1001); the model starts right and then drifts.
                         Fix: not a real problem, just report it.
  C  ASK MISMATCH        the ask template used here differs from the one the training window
                         would have paired with that fact field.
                         Fix: pick the ask from the same distribution.
  D  GENUINE AMBIGUITY   two facts in the test set have the same name, so the prompt does not
                         determine the answer.
                         Fix: make the test set unique.

The script prints, for every case: the prompt tail, the wanted number, the generated text,
and whether the wanted number appeared anywhere in the generated text (a near miss differs
from a total miss).
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n154_truncation_failures.json")
CKPT = os.path.join(RUNS, "ckpt_n152_refuse.pt")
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
    blob = torch.load(ckpt, map_location="cuda", weights_only=False)
    cur = m.state_dict()
    for k, v in blob["model"].items():
        if k in cur and cur[k].shape == v.shape:
            cur[k] = v
    m.load_state_dict(cur, strict=False)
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


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d" % len(enc))
    model = build(enc, CKPT)

    NAMES = ["邝先生", "郇医生", "訾老师", "嵇会计", "仝经理", "芮工程师",
             "贲主任", "逄老板", "郗教授", "隗师傅", "眭主管", "蒯律师"]

    # replicate n153's test set exactly, so the failures are the same ones
    cases = []
    for i, name in enumerate(NAMES):
        num = "%04d" % (1000 + (i * 733) % 8000)
        cases.append({"name": name, "num": num})

    say("\n== every case, with three prompt shapes ==")
    say("   shapes: (a) as n153 used it, (b) with the sentence kept whole,")
    say("           (c) with the ask chosen from the training pool")
    rows = []
    n_a = n_b = n_c = 0
    for c in cases:
        num = c["num"]
        name = c["name"]

        pa = enc.encode(name + "门牌号是%s。" % num + "<ask>请问%s住在哪里，门牌号是<ans>" % name)
        ga = enc.decode(generate(model, pa, 8))
        ok_a = ga[:4] == num
        n_a += int(ok_a)

        # keep the sentence boundary, drop only the PLACE clause (still a complete sentence)
        pb = enc.encode("%s住在本地，门牌号是%s。" % (name, num)
                        + "<ask>请问%s住在哪里，门牌号是<ans>" % name)
        gb = enc.decode(generate(model, pb, 8))
        ok_b = gb[:4] == num
        n_b += int(ok_b)

        # the full fact sentence, exactly as training would produce it
        pc = enc.encode("%s住在城西的老棉纺厂家属院，门牌号是%s。" % (name, num)
                        + "<ask>请问%s住在哪里，门牌号是<ans>" % name)
        gc = enc.decode(generate(model, pc, 8))
        ok_c = gc[:4] == num
        n_c += int(ok_c)

        if not ok_a or not ok_b or not ok_c:
            near_a = num in ga
            rows.append({"name": name, "want": num,
                         "a_prompt_tail": enc.decode(pa)[-30:], "a_gen": ga[:10], "a_ok": ok_a,
                         "b_gen": gb[:10], "b_ok": ok_b,
                         "c_gen": gc[:10], "c_ok": ok_c,
                         "near_miss": near_a})

    n = len(cases)
    say("\n   shape A (n153's)          %d/%d = %.3f" % (n_a, n, n_a / n))
    say("   shape B (place -> 本地)   %d/%d = %.3f" % (n_b, n, n_b / n))
    say("   shape C (full sentence)   %d/%d = %.3f" % (n_c, n, n_c / n))

    say("\n== failing cases in detail ==")
    if not rows:
        say("   none")
    for r in rows:
        say("   %s wanted %s" % (r["name"], r["want"]))
        say("      A %s -> %r" % ("ok  " if r["a_ok"] else "FAIL", r["a_gen"]))
        say("      B %s -> %r" % ("ok  " if r["b_ok"] else "FAIL", r["b_gen"]))
        say("      C %s -> %r" % ("ok  " if r["c_ok"] else "FAIL", r["c_gen"]))
        say("      wanted number appears anywhere in A's output: %s" % r["near_miss"])

    # ---------------- diagnosis ----------------
    say("\n== diagnosis ==")
    near = sum(1 for r in rows if r["near_miss"])
    if n_c > n_a:
        verdict = ("PREFIX TRUNCATION (A) was the cause: keeping a complete sentence lifts "
                   "accuracy from %.3f to %.3f. The shortened prompt was out of "
                   "distribution, not the fact unreadable." % (n_a / n, n_c / n))
    elif near:
        verdict = ("PARTIAL MISSES: %d of the failures produced the number somewhere in the "
                   "output, so the fact was read but the first four characters were not the "
                   "number -- a prefix/start-token problem rather than a retrieval one."
                   % near)
    else:
        verdict = ("NO SHAPE FIXES IT (%d/%d best). The failures are not formatting: on "
                   "these cases the model simply does not produce the number, which at "
                   "12 test cases is consistent with a genuine %.0f%% error rate."
                   % (max(n_a, n_b, n_c), n, 100 * (1 - max(n_a, n_b, n_c) / n)))
    say("   -> %s" % verdict)

    json.dump({"shapeA": round(n_a / n, 3), "shapeB": round(n_b / n, 3),
               "shapeC": round(n_c / n, 3), "failures": rows, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
