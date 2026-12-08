"""N1 probe: does the P2.24 model have enough VRAM at each candidate size?

Why a separate probe: P2.15 was the error where a paper estimate (70% saving) was
reported as a measurement. So before promising anything about the 32M/69M runs,
measure peak VRAM for the exact P2.24 shape (batch 1, prompt ~25 tokens, chunk 50,
+ 3 answer tokens) at each candidate size -- with and without grad checkpoint.
"""
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
torch.manual_seed(0)

import sod_layer as SL  # noqa: E402
from sod_v1_config import SODConfig  # noqa: E402

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}

SIZES = [
    ("anchor_12M", dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)),
    ("mid_30M", dict(d_model=512, n_layers=8, n_heads=8, d_state=96, slots=6, K=4, sea_every_n=3)),
    ("big_67M", dict(d_model=768, n_layers=8, n_heads=12, d_state=128, slots=8, K=4, sea_every_n=3)),
]
PROMPT_LEN = 21   # "计算 10 + 10。只输出数字。" measured below, not assumed
ANS_LEN = 2


def one_step(cfg, dev="cuda"):
    m = SL.SODModel(cfg).to(dev).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, foreach=False)
    torch.cuda.reset_peak_memory_stats()
    x = torch.randint(3, 100, (1, PROMPT_LEN), device=dev)
    ce = torch.nn.CrossEntropyLoss()
    st = None
    for s in range(0, x.shape[1], 50):
        lg, st = m(x[:, s:s + 50], None, state_in=st, return_state=True)
    loss = ce(lg[:, -1], torch.tensor([5], device=dev))
    for i in range(ANS_LEN):
        lg2, _ = m(torch.tensor([[5]], device=dev), None, state_in=st, return_state=True)
        loss = loss + ce(lg2[:, -1], torch.tensor([7], device=dev))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    peak = torch.cuda.max_memory_allocated() / 1e6
    resv = torch.cuda.max_memory_reserved() / 1e6
    n = sum(p.numel() for p in m.parameters()) / 1e6
    del m, opt, loss
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return n, peak, resv


def main():
    import v2_p0_19_eval as EV
    print("prompt sample len:", len(EV.encode("计算 10 + 10。只输出数字。", EV.STOI)), flush=True)
    global PROMPT_LEN
    PROMPT_LEN = len(EV.encode("计算 10 + 10。只输出数字。", EV.STOI))
    print("%-12s %8s %10s %10s %10s  %s" % ("size", "params", "peak_alloc", "peak_resv", "grad_ckpt", "fit(4096MB)"), flush=True)
    for gckpt in (False, True):
        for name, kw in SIZES:
            cfg = SODConfig(vocab_size=108, grad_checkpoint=gckpt, **kw)
            for k, v in EXTRA.items():
                setattr(cfg, k, v)
            try:
                n, peak, resv = one_step(cfg)
                print("%-12s %7.1fM %9.0fMB %9.0fMB %10s  %s"
                      % (name, n, peak, resv, gckpt, "yes" if resv < 4096 else "NO"), flush=True)
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                print("%-12s %-8s OOM (%s)" % (name, "", str(e).split("\n")[0][:90]), flush=True)


if __name__ == "__main__":
    main()
