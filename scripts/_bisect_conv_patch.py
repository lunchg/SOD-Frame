"""bisect the conv-patch discrepancy: which layer diverges first?

The patch is supposed to be a no-op at zero init and it is not (max|dlogit| 2.016 with a
logit scale of 2.02 -- the whole output moves, not a perturbation). Guessing at the cause
twice has already failed, so this walks the model layer by layer and reports where the
two models stop agreeing. That names the fault instead of speculating about it.
"""
import importlib.util
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    V = len(enc)
    m136 = load(os.path.join(ROOT, "scripts", "v2_n136_conv_and_signal.py"), "n136")
    T, B = 32, 2

    torch.manual_seed(0)
    base, _ = m136.build(enc, seed=0)
    torch.manual_seed(0)
    patched, _ = m136.build(enc, seed=0)

    # 1. are the weights identical BEFORE patching?
    same = all(torch.equal(a, b) for a, b in
               zip(base.state_dict().values(), patched.state_dict().values()))
    print("weights identical before patch:", same)

    m136.patch_conv(patched, kernel=4)

    # 2. after patching, are the ORIGINAL weights still identical?
    sb, sp = base.state_dict(), patched.state_dict()
    diffs = [(k, float((sb[k].float() - sp[k].float()).abs().max()))
             for k in sb if k in sp]
    bad = [(k, d) for k, d in diffs if d > 0]
    print("original tensors that changed after patch: %d" % len(bad))
    for k, d in bad[:5]:
        print("   %s  max|diff| %.3e" % (k, d))

    # 3. does the conv actually compute the identity at zero init?
    x = torch.randn(B, T, 384, device="cuda")
    for i, cell in enumerate(patched.sea_cells):
        y = cell.conv_pre(x)
        d = float((x - y).abs().max())
        print("conv %d: identity? max|diff| = %.3e  weight_norm %.3e  bias %.3e"
              % (i, d, float(cell.conv_pre.conv.weight.abs().sum()),
                 float(cell.conv_pre.conv.bias.abs().sum())))
        if i == 0:
            break

    # 4. walk the layers and find the first divergence
    ids = torch.randint(0, V, (B, T), device="cuda")
    with torch.no_grad():
        xb = base.emb(ids)
        xp = patched.emb(ids)
        print("\nemb identical: %.3e" % float((xb - xp).abs().max()))
        for li, (lb, lp) in enumerate(zip(base.layers, patched.layers)):
            xb = lb(xb)
            xp = lp(xp)
            d = float((xb - xp).abs().max())
            print("layer %d: max|diff| %.3e %s"
                  % (li, d, "<-- DIVERGES" if d > 1e-5 else ""))
            if d > 1e-5:
                print("   this layer has sea: %s" % (lb.sea is not None))
                if lb.sea is not None:
                    hb = lb.n1(xb)
                    print("   NOTE: compared post-layer, so the sea cell is the suspect")
                break


if __name__ == "__main__":
    main()
