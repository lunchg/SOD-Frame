# -*- coding: utf-8 -*-
"""find the exact inference suffix that reproduces the training target.

The checkpoint was trained on [PAD]*k + 资料…问：…\n答： + TRACE, with labels on the trace
only. Training therefore never saw the model's own output as context: position after "\n答："
predicts the first trace character directly. Inference must do the same, so the test is
which prefix, fed to the padded model, makes the next k tokens equal the trace.

Variants differ only in what follows the prompt. Each is compared on ids.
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

    variants = {
        "prompt":              lambda c: c["prompt"],
        "prompt+\\n答：":        lambda c: c["prompt"] + "\n答：",
        "prompt+\\n答：+trace[0:1]": lambda c: c["prompt"] + "\n答：" + c["trace_student"][:1],
    }
    for ci in range(3):
        c = recs[ci * 53]
        tgt = enc.encode(c["trace_student"])
        print("\n" + "=" * 88)
        print("TARGET %r" % c["trace_student"][:80])
        for name, f in variants.items():
            p = enc.encode(f(c))
            g = G.gen_padded(model, enc, p, 40, T)
            n = 0
            while n < min(len(g), len(tgt)) and g[n] == tgt[n]:
                n += 1
            print("  %-28s prefix-match %3d/%3d  %r"
                  % (name, n, len(tgt), enc.decode(g)[:72]))


if __name__ == "__main__":
    main()
