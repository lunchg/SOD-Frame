"""find which of the six sea cells diverges after patching, in a real model.

The single-cell test proved the wrapper is exact (max|diff| = 0.0). The model still
disagrees (1.62). So the difference appears in composition, and the way to find it is to
run the model's own layer loop by hand and compare each cell's output before and after the
patch, on the same input.

If every cell agrees and the logits still differ, the fault is downstream of the cells
(the norm, the head, or the state carry). If one cell disagrees, look at that cell.
"""
import copy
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
    m138 = load(os.path.join(ROOT, "scripts", "v2_n138_conv_equivalence.py"), "n138")
    import sod_layer as SL

    # build a model, then a deepcopy, then patch only the copy
    base = m138.build(enc, seed=1)
    twin = copy.deepcopy(base)
    added, n = m138.patch_conv_in_place(twin, 4)
    print("patched %d cells, +%d params" % (n, added))

    x = torch.randint(0, len(enc), (2, 32), device="cuda")

    def walk(model, tag):
        """reproduce SODModel.forward by hand, recording each layer's output"""
        outs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.emb(x)
            for i, l in enumerate(model.layers):
                h = l(h)
                outs.append(h.float().clone())
            h = model.norm(h)
            lg = model.lm_head(h)
        return outs, lg.float()

    ob, lb = walk(base, "base")
    ot, lt = walk(twin, "twin")

    print("\nper-layer divergence:")
    for i, (a, b) in enumerate(zip(ob, ot)):
        d = float((a - b).abs().max())
        flag = "  <-- DIVERGES" if d > 1e-4 else ""
        print("   layer %d: max|diff| %.3e%s" % (i, d, flag))

    print("\nfinal logits: max|diff| %.3e" % float((lb - lt).abs().max()))

    # is the conv actually being called?  count invocations
    calls = {"n": 0}
    for l in twin.layers:
        cell = getattr(l, "sea", None)
        if cell is not None:
            orig = cell.conv_pre.forward
            def count(xx, _o=orig, _c=calls):
                _c["n"] += 1
                return _o(xx)
            cell.conv_pre.forward = count
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _ = twin.emb(x)
        h = twin.emb(x)
        for l in twin.layers:
            h = l(h)
    print("\nconv invocations during one forward: %d (expected %d)" % (calls["n"], n))
    print("-> %s" % ("conv is wired into the forward path" if calls["n"] >= n
                     else "CONV IS NEVER CALLED: the patch is not in the path"))


if __name__ == "__main__":
    main()
