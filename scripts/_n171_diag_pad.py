# -*- coding: utf-8 -*-
"""diagnose: the trace checkpoint memorised the training set (loss 0.038 response-only) yet
reproduces nothing. Two candidate causes, tested directly:

  A  PADDING MISMATCH. pad_batch left-pads every training sample to T=256 with token id 0;
     determinism.generate_ids feeds the prompt with NO padding at all. If the model keyed on
     the pad region, training and inference see different inputs.
  B  SEPARATOR. training text is prompt + "\n答：" + trace, so the response begins with
     "\n答：". The evaluation that scored 0.000 fed either the bare prompt (and compared
     against the trace, so a correct "\n答：" first token already counts as a miss) or the
     prompt with "\n答：" appended.

both are checked on the same seen prompt, side by side.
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

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


@torch.no_grad()
def gen_padded(model, prompt_ids, n_gen, T):
    """feed exactly what training fed: [PAD]*(T-n) + ids, then extend on the right."""
    cur = [0] * max(0, T - len(prompt_ids)) + list(prompt_ids)
    out = []
    for _ in range(n_gen):
        x = torch.tensor([cur[-T:]], device="cuda")
        lg, _ = model(x, None, state_in=None, return_state=True)
        nxt = int(lg[0, -1].argmax())
        out.append(nxt)
        cur.append(nxt)
    return out


def main():
    data = json.load(io.open(os.path.join(r"D:\SeaCoT", "runs", "n171_distill_data.json"),
                             encoding="utf-8"))
    recs = data["records"]
    enc = oc_enc.OCEncoder()
    ck = os.path.join(r"D:\SeaCoT", "runs", "ckpt_n171_trace.pt")
    blob = torch.load(ck, map_location="cpu", weights_only=False)
    print("ckpt steps", blob.get("steps"), "T", blob.get("T"))
    D.make_deterministic(warn_only=True)
    model, rep = U.build_model(enc, ck, None)
    model.eval()
    T = blob.get("T", 256)

    for ci in range(4):
        c = recs[ci * 37]
        tgt = enc.encode(c["trace_student"])
        print("\n" + "=" * 90)
        print("trace target: %r" % c["trace_student"][:80])
        for name, pids, pad, use_T in (
            ("bare prompt, NO pad", enc.encode(c["prompt"]), False, 1024),
            ("bare prompt, pad to T", enc.encode(c["prompt"]), True, T),
            ("prompt+\\n答：, NO pad", enc.encode(c["prompt"] + "\n答："), False, 1024),
            ("prompt+\\n答：, pad to T", enc.encode(c["prompt"] + "\n答："), True, T),
        ):
            if pad:
                g = gen_padded(model, pids, min(len(tgt) + 6, 70), use_T)
            else:
                g = D.generate_ids(model, pids, min(len(tgt) + 6, 70))
            same = int(len(g) >= len(tgt) and g[:len(tgt)] == tgt)
            print("  %-26s exact=%d  %r" % (name, same, enc.decode(g)[:100]))


if __name__ == "__main__":
    main()
