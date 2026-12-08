"""N1 step-time probe: how long is one training step at each candidate size?

Needed before promising a schedule. P2.15's lesson: never state a time/saving that
was not measured. This prints seconds/step measured over 20 real steps.
"""
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.argv = [sys.argv[0]]

import sod_layer as SL  # noqa: E402
from sod_v1_config import SODConfig  # noqa: E402
import v2_p0_19_eval as EV  # noqa: E402

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}

SIZES = [
    ("anchor_12M", dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)),
    ("mid_30M", dict(d_model=512, n_layers=8, n_heads=8, d_state=96, slots=6, K=4, sea_every_n=3)),
    ("big_67M", dict(d_model=768, n_layers=8, n_heads=12, d_state=128, slots=8, K=4, sea_every_n=3)),
]
CHUNK = 50
NSTEP = 20


def main():
    dev = "cuda"
    torch.manual_seed(0)
    pids = EV.encode("计算 7 + 8。只输出数字。", EV.STOI)
    aids = EV.encode("15", EV.STOI)
    print("prompt len", len(pids), "answer ids", aids, flush=True)
    ce = torch.nn.CrossEntropyLoss()
    for name, kw in SIZES:
        cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **kw)
        for k, v in EXTRA.items():
            setattr(cfg, k, v)
        m = SL.SODModel(cfg).to(dev).train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4, foreach=False)
        x = torch.tensor([pids], device=dev)

        def step():
            st = None
            for s in range(0, x.shape[1], CHUNK):
                lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
            loss = ce(lg[:, -1], torch.tensor([aids[0]], device=dev))
            seq = list(aids) + [EV.EOS]
            for i in range(len(seq) - 1):
                lg2, _ = m(torch.tensor([[seq[i]]], device=dev), None, state_in=st,
                           return_state=True)
                loss = loss + ce(lg2[:, -1], torch.tensor([seq[i + 1]], device=dev))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()

        for _ in range(3):
            step()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(NSTEP):
            step()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / NSTEP
        n = sum(p.numel() for p in m.parameters()) / 1e6
        print("%-12s %7.1fM  %6.1f ms/step  -> 3000 steps = %5.1f min  peakR %.0f MB"
              % (name, n, dt * 1e3, dt * 3000 / 60,
                 torch.cuda.max_memory_reserved() / 1e6), flush=True)
        del m, opt
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main()
