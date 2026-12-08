# -*- coding: utf-8 -*-
"""criterion 1, measured properly: can the trace arm reproduce a trace it was TRAINED on?

Three separate numbers, because "exact" hides the interesting part:
  full-trace exact on ids
  digit-correct: the answer the model states equals the training answer
  facts-correct: the person's district and street are the training ones (the hops were
                 followed, whatever the last number is)
Also measured: the same three for the NOTRACE arm fed the same prompt.
"""
import io
import json
import os
import sys

import torch

sys.path.insert(0, r"D:\SeaCoT")
sys.path.insert(0, os.path.join(r"D:\SeaCoT", "scripts"))

import determinism as D          # noqa: E402
import measure_util as U         # noqa: E402
import oc_enc                    # noqa: E402
import v2_n171_distill as G      # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
LOG = os.path.join(r"D:\SeaCoT", "runs", "_n171_c1.log")
_buf = io.open(LOG, "w", encoding="utf-8")


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    _buf.write(line + "\n")
    _buf.flush()


def main():
    data = json.load(io.open(os.path.join(r"D:\SeaCoT", "runs", "n171_distill_data.json"),
                             encoding="utf-8"))
    recs = data["records"]
    enc = oc_enc.OCEncoder()
    MARKS = [enc.encode("答案："), enc.encode("答案是"), enc.encode("答案")]

    for arm in ("trace", "notrace"):
        ck = os.path.join(r"D:\SeaCoT", "runs", "ckpt_n171_%s.pt" % arm)
        if not os.path.exists(ck):
            continue
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        T = blob.get("T", 256)
        D.make_deterministic(warn_only=True)
        model, _ = U.build_model(enc, ck, None)
        model.eval()
        seen = [recs[i] for i in range(0, len(recs), max(1, len(recs) // 40))][:40]
        n = len(seen)
        exact = digits_ok = facts_ok = 0
        shown = 0
        for c in seen:
            tgt = enc.encode(c["trace_student"])
            p = enc.encode(c["prompt"] + "\n" + G.ANS)
            g = G.gen_padded(model, enc, p, 64, T)
            txt = enc.decode(g)
            exact += int(len(g) >= len(tgt) and g[:len(tgt)] == tgt)
            run, _had = G.answer_ids(g, enc, MARKS)
            digits_ok += int(enc.decode(run) == c["num"])
            hops = int(c["district"] in txt) + int(c["street"] in txt)
            facts_ok += int(hops == 2)
            if shown < 5:
                shown += 1
                log("  want %s | %r" % (c["num"], c["trace_student"][:88]))
                log("  got       %r  (d=%s s=%s ans=%r)"
                    % (txt[:88], c["district"] in txt, c["street"] in txt,
                       enc.decode(run)))
        log("\n%s: full-trace exact %d/%d | answer-digit correct %d/%d | "
            "both hops correct %d/%d"
            % (arm.upper(), exact, n, digits_ok, n, facts_ok, n))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
