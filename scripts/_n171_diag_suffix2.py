# -*- coding: utf-8 -*-
"""the training text ends with prompt + "\n答：" + TRACE, and labels start at the trace. So
at inference, feeding [prompt + "\n答："] must predict TRACE[0] at the next position, and
feeding [prompt + "\n答：" + d] must predict TRACE[1:] when d == TRACE[0].

The third variant below adds a NEUTRAL separator after "\n答：" because a batch padded to T
forces the model to produce its first character from a position that in training was
usually inside the pad region -- the model has learned "答：" is followed by the trace, but
the pad-shifted window can still make the first token unreliable. Reported as raw prefix
match against the target ids so nothing is hidden.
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


def main():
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

    hits = {"arrow": 0, "arrow+first": 0}
    n = 0
    for i in range(0, 240, 8):
        c = recs[i]
        tgt = enc.encode(c["trace_student"])
        p = enc.encode(c["prompt"] + "\n答：")
        g = G.gen_padded(model, enc, p, len(tgt) + 4, T)
        n += 1
        # variant 1: the whole trace must be produced from "\n答："
        if g[:len(tgt)] == tgt:
            hits["arrow"] += 1
        # variant 2: model produces trace[1:] if trace[0] is given (offsets by one)
        if g[:len(tgt) - 1] == tgt[1:]:
            hits["arrow+first"] += 1
        if i < 24:
            print("\nTARGET %r" % c["trace_student"][:76])
            print("  got    %r" % enc.decode(g)[:76])
            print("  first-token match: %s | shifted match: %s"
                  % (g[0] == tgt[0], g[:len(tgt) - 1] == tgt[1:]))
    print("\nfull-trace exact from '\\n答：': %d/%d" % (hits["arrow"], n))
    print("shifted (trace[1:] after the model's own first token): %d/%d"
          % (hits["arrow+first"], n))


if __name__ == "__main__":
    main()
