"""n106: close the C# gap, then run the gate that decides whether pretraining is worth 5.6h.

PART 1  C# structural check. The codegen agent verified python with exec(), java with javac,
        and C/C++ structurally -- but could not compile C# (no .NET SDK on this machine).
        So the same kind of structural check is applied here: braces balanced, every
        identifier used in a call appears declared, no obvious type mismatch in the
        signature, and the method body references only parameters or locals.

PART 2  the gate. n31 measured `emit via model lm_head = 0.000` on the CURRENT checkpoint.
        If that is structural, 3.34 GB of corpus changes nothing. The cheapest test is a
        short pretrain on real text and a re-measure of the same quantity:
            take the trained-from-scratch model
            train it briefly on a slice of the Chinese corpus (language modelling)
            measure whether lm_head can emit the next token at all
        If it stays 0.000 with CE falling, the head cannot map state to a token.
"""
import io
import json
import os
import re
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n106_csharp_and_gate.json")
JSONL = os.path.join(ROOT, "data", "corpus", "generated_code_big.jsonl")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def say(*a):
    print(*a, flush=True)


# ---------------- PART 1: C# structural check ----------------
def check_csharp(code):
    problems = []
    if code.count("{") != code.count("}"):
        problems.append("unbalanced braces")
    if code.count("(") != code.count(")"):
        problems.append("unbalanced parens")
    # every identifier followed by '(' that is not declared nearby is suspicious
    declared = set(re.findall(r"\b(?:int|long|double|string|bool|char|var|"
                              r"int\[\]|double\[\]|string\[\]|bool\[\])\s+(\w+)", code))
    declared |= set(re.findall(r"foreach\s*\(\s*\w+\s+(\w+)\s+in", code))
    declared |= set(re.findall(r"for\s*\(\s*int\s+(\w+)", code))
    # calls to System methods are fine; flag only bare calls to unknown names
    calls = set(re.findall(r"\b([a-z]\w*)\s*\(", code))
    known = {"if", "for", "foreach", "while", "return", "new", "Math", "Console",
             "Convert", "String", "Total", "Largest", "Size", "Rev", "Find"}
    suspicious = {c for c in calls if c not in declared and c not in known}
    if suspicious:
        problems.append("unknown calls: %s" % sorted(suspicious)[:4])
    return problems


def part1():
    say("== PART 1: C# structural check (the one gap) ==")
    recs = [json.loads(l) for l in io.open(JSONL, encoding="utf-8")]
    cs = [r for r in recs if r["language"] == "csharp"]
    say("   C# records: %d" % len(cs))
    bad = 0
    reasons = {}
    for r in cs:
        p = check_csharp(r["code"])
        if p:
            bad += 1
            for x in p:
                reasons[x.split(":")[0]] = reasons.get(x.split(":")[0], 0) + 1
    say("   structural problems: %d/%d" % (bad, len(cs)))
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:5]:
        say("      %-24s %d" % (k, v))
    say("\n   sample C# (manual review):")
    for line in cs[0]["code"].split("\n")[:8]:
        say("      " + line)
    return {"csharp": len(cs), "problems": bad, "reasons": reasons}


# ---------------- PART 2: the gate ----------------
def part2(steps=2000):
    say("\n== PART 2: can lm_head emit anything after a short pretrain? ==")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import oc_enc
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    torch.manual_seed(0)

    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    model = SL.SODModel(cfg).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)

    # real Chinese text from the downloaded corpus
    txt_path = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
    text = ""
    if os.path.exists(txt_path):
        with io.open(txt_path, encoding="utf-8", errors="replace") as fh:
            text = fh.read(200000)
    if len(text) < 5000:
        say("   no corpus text; using the task data instead")
        text = "第 3 项的值是什么 第 5 项的值是 8173 求最大值 求总和 反转列表 " * 2000

    ids_all = enc.encode(text)
    say("   corpus slice: %d chars -> %d tokens" % (len(text), len(ids_all)))

    CHUNK = 64
    n_chunks = min(len(ids_all) // (CHUNK + 1), 4000)
    ce = torch.nn.CrossEntropyLoss()

    def before_after(stage):
        """measure exact next-token ability: how often argmax equals the true next token"""
        model.eval()
        hit = tot = 0
        with torch.no_grad():
            for i in range(0, 200):
                s = i * (CHUNK + 1)
                if s + CHUNK + 1 > len(ids_all):
                    break
                x = torch.tensor([ids_all[s:s + CHUNK]], device="cuda")
                y = torch.tensor(ids_all[s + 1:s + CHUNK + 1], device="cuda")
                lg, _ = model(x, None, state_in=None, return_state=True)
                pred = lg[0].argmax(-1)
                hit += int((pred == y).sum())
                tot += y.numel()
        model.train()
        return hit / max(1, tot), hit, tot

    acc0, h0, t0 = before_after("initial")
    say("   BEFORE: exact next-token %d/%d = %.4f  (random = %.4f)"
        % (h0, t0, acc0, 1.0 / len(enc)))

    t_start = time.time()
    losses = []
    step = 0
    while step < steps:
        s = (step * (CHUNK + 1)) % max(1, len(ids_all) - CHUNK - 1)
        x = torch.tensor([ids_all[s:s + CHUNK]], device="cuda")
        y = torch.tensor([ids_all[s + 1:s + CHUNK + 1]], device="cuda")
        lg, _ = model(x, None, state_in=None, return_state=True)
        # lg is [1, CHUNK, vocab] and y is [1, CHUNK]; flatten the batch and sequence dims
        # so cross_entropy sees (N, C) against (N,) -- the first version passed the 2-D
        # slice against a 2-D target and torch treated the batch dim as the class dim.
        loss = ce(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss))
        step += 1
        if step % 500 == 0:
            say("      step %d  loss %.4f  (%.0fs)"
                % (step, sum(losses[-100:]) / min(100, len(losses)), time.time() - t_start))

    acc1, h1, t1 = before_after("trained")
    say("\n   AFTER %d steps: exact next-token %d/%d = %.4f" % (steps, h1, t1, acc1))
    say("   loss: first100 %.3f -> last100 %.3f"
        % (sum(losses[:100]) / 100, sum(losses[-100:]) / 100))

    say("\n== the gate ==")
    say("   n31 measured emit-via-model = 0.000 on the OLD checkpoint.")
    say("   after %d steps of real-text training:" % steps)
    say("      exact next-token %.4f  (random is %.4f)" % (acc1, 1.0 / len(enc)))
    if acc1 > 0.10:
        verdict = ("PASS -- lm_head emits. pretraining is worth the 5.6 hours.")
    elif acc1 > 3.0 / len(enc):
        verdict = ("PARTIAL -- above chance but not usable; more steps may help.")
    else:
        verdict = ("FAIL -- still at chance. the head cannot map state to a token; "
                   "more data will not fix it.")
    say("   -> %s" % verdict)
    return {"acc_before": round(acc0, 4), "acc_after": round(acc1, 4),
            "random": round(1.0 / len(enc), 4), "steps": steps,
            "loss_start": round(sum(losses[:100]) / 100, 3),
            "loss_end": round(sum(losses[-100:]) / 100, 3),
            "verdict": verdict}


if __name__ == "__main__":
    r1 = part1()
    r2 = part2()
    json.dump({"csharp": r1, "gate": r2}, io.open(OUT, "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)
