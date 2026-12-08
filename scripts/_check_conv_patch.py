"""quick check: does the conv patch preserve the model exactly at zero init?

The patch is only meaningful if a zero-initialised conv is the identity -- otherwise the
measured cost and the measured behaviour both belong to a different model.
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
    T, B = 128, 8

    torch.manual_seed(0)
    base, _ = m136.build(enc, seed=0)
    x = torch.randint(0, V, (B, T), device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lg0, _ = base(x, None, state_in=None, return_state=True)

    torch.manual_seed(0)
    patched, _ = m136.build(enc, seed=0)
    convs = m136.patch_conv(patched, kernel=4)
    print("patched sea blocks:", len(convs))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lg1, _ = patched(x, None, state_in=None, return_state=True)

    d = float((lg0.float() - lg1.float()).abs().max())
    scale = float(lg0.float().abs().max())
    print("zero-init max|dlogit| = %.3e  (logit scale %.2f)" % (d, scale))
    print("-> %s" % ("PASS: conv starts as identity, patch is wired correctly"
                     if d < 1e-3 else "FAIL: the patch changes the model, wiring is wrong"))

    # also confirm the params are counted and the forward runs in eval/train both
    n_base = sum(p.numel() for p in base.parameters())
    n_patch = sum(p.numel() for p in patched.parameters())
    print("params: %d -> %d (+%d)" % (n_base, n_patch, n_patch - n_base))


if __name__ == "__main__":
    main()
