"""is the causal conv actually the identity at init?

Two attempts have now failed to make a zero-ish init preserve the model, so this checks
the operator in isolation instead of inside the model. If the conv is not the identity on
a random input, no amount of wrapping will make the model equivalent, and the alignment
of the padding has to be fixed first.
"""
import importlib.util
import os
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    m136 = load(os.path.join(ROOT, "scripts", "v2_n136_conv_and_signal.py"), "n136")
    d, T = 8, 6
    x = torch.arange(T, dtype=torch.float32).view(1, T, 1).expand(1, T, d).clone()

    conv = m136.CausalDepthwiseConv(d, kernel=4).cuda()
    y = conv(x.cuda())
    print("x[0, :, 0] =", x[0, :, 0].tolist())
    print("y[0, :, 0] =", y[0, :, 0].tolist())
    print("identity? max|diff| =", float((x.cuda() - y).abs().max()))

    # where does the tap live?  weight layout is [d, 1, kernel] for groups=d
    w = conv.conv.weight[0, 0].tolist()
    print("kernel taps =", w, " (index 0 is the OLDEST tap after left padding)")

    # reference: a hand-written causal conv on the same input
    wv = torch.tensor(w, device="cuda")
    ref = torch.zeros_like(x.cuda())
    xp = torch.nn.functional.pad(x.cuda().transpose(1, 2), (3, 0))   # left pad only
    for k in range(4):
        ref += wv[k] * xp[:, :, k:k + T].transpose(1, 2)
    print("hand-written causal conv max|diff| vs module =", float((ref - y).abs().max()))


if __name__ == "__main__":
    main()
