# -*- coding: utf-8 -*-
"""teacher-forced vs free-running, on the SAME training samples.

A low training loss and a greedy output that does not match can only coexist if either
  (a) the loss is dominated by positions that are easy, or
  (b) the model's own sampled tokens leave the training manifold, or
  (c) training and inference feed different inputs.
This distinguishes them: teacher-forced per-position accuracy on the labelled positions
tells us whether the mapping was learned at all, and the padded / unpadded / shifted arms
test (c) directly.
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
OUT = os.path.join(r"D:\SeaCoT", "runs", "_n171_teacher_forced.txt")


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    with io.open(OUT, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    io.open(OUT, "w", encoding="utf-8").close()
    data = json.load(io.open(os.path.join(r"D:\SeaCoT", "runs", "n171_distill_data.json"),
                             encoding="utf-8"))
    recs = data["records"]
    enc = oc_enc.OCEncoder()
    ck = os.path.join(r"D:\SeaCoT", "runs", "ckpt_n171_trace.pt")
    blob = torch.load(ck, map_location="cpu", weights_only=False)
    T = blob.get("T", 256)
    D.make_deterministic(warn_only=True)
    model, _ = U.build_model(enc, ck, None)
    model.eval()

    log("ckpt steps %s T %s | records %d" % (blob.get("steps"), T, len(recs)))

    for tag, pad in (("padded to T", True), ("no padding", False)):
        tot = ok = 0
        samples = []
        with torch.no_grad():
            for i in range(0, 400, 20):
                c = recs[i]
                text = c["prompt"] + "\n" + G.ANS + c["trace_student"]
                ids = enc.encode(text)
                if pad:
                    buf = [0] * max(0, T - len(ids)) + ids
                    x = torch.tensor([buf[-T:]], device="cuda")
                else:
                    x = torch.tensor([ids], device="cuda")
                lg, _ = model(x, None, state_in=None, return_state=True)
                # labelled positions: everything after the last 答：
                arrow = enc.encode(G.ANS)
                pos = -1
                for j in range(len(ids) - len(arrow) + 1):
                    if ids[j:j + len(arrow)] == arrow:
                        pos = j + len(arrow)
                off = (x.shape[1] - len(ids))
                n_s = 0
                for j in range(pos, len(ids) - 1):
                    pred = int(lg[0, off + j].argmax())
                    tot += 1
                    ok += int(pred == ids[j + 1])
                    n_s += int(pred == ids[j + 1])
                if i < 60:
                    samples.append((c["trace_student"][:60], n_s, len(ids) - 1 - pos))
        log("\n== %s ==  teacher-forced next-token accuracy %d/%d = %.3f"
            % (tag, ok, tot, ok / max(1, tot)))
        for s, a, b in samples:
            log("   %3d/%3d  %r" % (a, b, s))


if __name__ == "__main__":
    main()
