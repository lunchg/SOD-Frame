"""isolate the conv patch on ONE SeaCell, with everything else held fixed.

Six attempts to show the patched model equals the unpatched one have failed, and each
time a different excuse was eliminated:

    1  closure over bound method          -> fixed
    2  zero kernel is not the identity    -> fixed (delta init)
    3  padding alignment                  -> operator verified at 0.0
    4  same-seed rebuild shifts RNG       -> fixed (deepcopy)
    5  sea_cells is not layers' sea       -> fixed (iterate layers)
    6  still 1.62 -> this script

So drop the model entirely. Build one SeaCell, run it on a fixed H, then patch that SAME
cell and run it again. Nothing else can differ: same weights, same object, same input,
same training flag. If the results differ, the wrapper is wrong. If they match, the fault
is in how the model composes cells -- and that narrows it to one place.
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
    import sod_layer as SL
    from sod_v1_config import SODConfig

    m138 = load(os.path.join(ROOT, "scripts", "v2_n138_conv_equivalence.py"), "n138")

    torch.manual_seed(0)
    cfg = SODConfig(vocab_size=8621, grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False

    cell = SL.SeaCell(cfg).cuda().eval()
    H = torch.randn(2, 32, cfg.d_model, device="cuda")

    with torch.no_grad():
        out_before = cell(H).clone()
    print("unpatched output: shape %s, |out| = %.3f"
          % (tuple(out_before.shape), float(out_before.norm())))

    # patch this exact object
    conv = m138.CausalDepthwiseConv(cell.d, 4).cuda()
    with torch.no_grad():
        x = torch.randn(2, 32, cell.d, device="cuda")
        print("conv identity on random input: max|diff| = %.3e"
              % float((x - conv(x)).abs().max()))

    cell.conv_pre = conv
    cell._orig_fwd = cell.forward

    def forward(Hh, *a, **kw):
        return cell._orig_fwd(cell.conv_pre(Hh), *a, **kw)

    cell.forward = forward

    with torch.no_grad():
        out_after = cell(H).clone()

    d = float((out_before - out_after).abs().max())
    scale = float(out_before.abs().max())
    print("patched output: max|diff| = %.3e  (scale %.3f)" % (d, scale))
    print("-> %s" % ("IDENTICAL: the wrapper is correct" if d < 1e-4
                     else "DIFFERENT: the wrapper itself changes the result"))

    # if identical, the model-level failure is in composition; check the model forward
    if d < 1e-4:
        print("\nThe single cell is fine, so test a 1-layer model:")
        import copy
        torch.manual_seed(1)
        m1, _ = m138.build(torch.__import__("oc_enc").OCEncoder(), seed=1)
        twin = copy.deepcopy(m1)
        added, n = m138.patch_conv_in_place(twin, 4)
        xin = torch.randint(0, 8621, (2, 32), device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            la, _ = m1(xin, None, state_in=None, return_state=True)
            lb, _ = twin(xin, None, state_in=None, return_state=True)
        print("  model max|dlogit| = %.3e" % float((la.float() - lb.float()).abs().max()))
        print("  m1.training=%s twin.training=%s" % (m1.training, twin.training))


if __name__ == "__main__":
    main()
