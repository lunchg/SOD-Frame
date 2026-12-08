"""n87: does growing experts raise VRAM at inference, and by how much?

The worry is concrete: more experts means more parameters, and parameters live in VRAM. But
WHERE they live at inference depends on the deployment, and the three options differ by
orders of magnitude. This probe measures each on the real card.

    A  all experts on GPU, all resident     the naive deployment
    B  all experts on GPU, only routed used  same footprint, less compute -- NOT less memory
    C  experts on CPU, moved in on demand    footprint = base + ONE expert + transfer

Option B is the trap: a router that only *runs* one expert does not *free* the others. Only
moving them off the GPU does. That distinction is the whole answer.

Measured: base model VRAM, then +N experts for N in {1, 4, 16, 64} under A and C, plus the
per-transfer cost for C.
"""
import gc
import io
import json
import os
import sys
import time

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n87_expert_vram.json")

DS = 256
WIDTH = 256
N_CLASSES = 64


def say(*a):
    print(*a, flush=True)


def clean():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def vram_mb():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / 1e6


class Expert(nn.Module):
    def __init__(self, d_in=DS, width=WIDTH, d_out=N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, width), nn.Tanh(),
                                 nn.Linear(width, width), nn.Tanh(),
                                 nn.Linear(width, d_out))

    def forward(self, x):
        return self.net(x)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n87: does growing experts raise VRAM? ==")
    if not torch.cuda.is_available():
        say("   no CUDA device; this probe needs the real card")
        return

    clean()
    base = vram_mb()
    say("   baseline (empty context): %.2f MB" % base)

    e = Expert()
    per_expert_params = sum(p.numel() for p in e.parameters())
    per_expert_mb = per_expert_params * 4 / 1e6
    say("   one expert: %d params = %.2f MB fp32" % (per_expert_params, per_expert_mb))

    # ---------- A: all resident on GPU ----------
    say("\n-- A: all experts resident on GPU --")
    rows_a = {}
    for N in (1, 4, 16, 64):
        clean()
        experts = [Expert().cuda() for _ in range(N)]
        clean()
        used = vram_mb() - base
        rows_a[N] = round(used, 2)
        say("   %2d experts: %7.2f MB   (%.2f MB each, expected %.2f)"
            % (N, used, used / N, per_expert_mb))
        del experts
        clean()

    # ---------- B: routed but resident -- show it does NOT free ----------
    say("\n-- B: 'only one is routed' -- does that free the others? --")
    clean()
    experts = [Expert().cuda() for _ in range(16)]
    clean()
    all_resident = vram_mb() - base
    # run only one
    x = torch.randn(1, DS, device="cuda")
    with torch.no_grad():
        _ = experts[3](x)
    torch.cuda.synchronize()
    after_one_call = vram_mb() - base
    say("   16 experts resident      : %.2f MB" % all_resident)
    say("   after calling ONE of them: %.2f MB" % after_one_call)
    say("   -> calling one does not free the others (delta %.2f MB)"
        % (after_one_call - all_resident))
    del experts
    clean()

    # ---------- C: experts on CPU, moved on demand ----------
    say("\n-- C: experts on CPU, one moved to GPU on demand --")
    cpu_experts = [Expert() for _ in range(16)]          # stays on CPU
    clean()
    base_c = vram_mb()
    say("   16 experts on CPU, GPU holds: %.2f MB" % (base_c - base))

    # move exactly one
    hot = cpu_experts[0].cuda()
    clean()
    one_on_gpu = vram_mb() - base
    say("   after moving ONE to GPU   : %.2f MB  (expected ~%.2f)"
        % (one_on_gpu, per_expert_mb))

    # transfer cost
    t0 = time.time()
    for _ in range(20):
        tmp = cpu_experts[1].cuda()
        _ = tmp(x)
        torch.cuda.synchronize()
        tmp.cpu()
        torch.cuda.synchronize()
    dt = (time.time() - t0) / 20 * 1e3
    say("   transfer+run+return        : %.2f ms per expert swap" % dt)
    del hot
    clean()

    # ---------- the comparison ----------
    say("\n== the comparison ==")
    say("   %-10s %-16s %-16s %-16s" % ("experts", "A all on GPU", "B routed only", "C CPU + 1 hot"))
    for N in (1, 4, 16, 64):
        a = N * per_expert_mb
        b = N * per_expert_mb
        c = per_expert_mb
        say("   %-10d %-16s %-16s %-16s"
            % (N, "%.2f MB" % a, "%.2f MB (same)" % b, "%.2f MB" % c))

    say("\n   so the answer depends entirely on where they live:")
    say("      A/B: VRAM grows linearly with the number of experts")
    say("           %d experts = %.1f MB, %d experts = %.1f MB"
        % (16, 16 * per_expert_mb, 64, 64 * per_expert_mb))
    say("      C  : VRAM holds ONE expert at a time, regardless of how many exist")
    say("           %d experts = %.2f MB, at %.1f ms per swap"
        % (64, per_expert_mb, dt))

    # ---------- and the alternative: no expert at all ----------
    say("\n== the alternative worth comparing against ==")
    state_mb = 256 * 256 * 4 / 1e6
    say("   an OC block at ds=256 holds 256 items for %.2f MB" % state_mb)
    say("   one expert holds no items (it is a function) and costs %.2f MB" % per_expert_mb)
    say("   so experts are the expensive part; keep the ITEM storage in OC blocks")
    say("   (%.2f MB per 256 items) and only grow experts for RULES.")
    say("   1024 items in OC: %.2f MB.  16 experts: %.2f MB."
        % (4 * state_mb, 16 * per_expert_mb))

    out = {"per_expert_params": per_expert_params,
           "per_expert_MB": round(per_expert_mb, 3),
           "A_all_gpu": rows_a,
           "B_routed_no_free": {"resident_16": round(all_resident, 2),
                                "after_one_call": round(after_one_call, 2)},
           "C_cpu_one_hot": {"gpu_MB": round(one_on_gpu, 2),
                             "swap_ms": round(dt, 2)},
           "oc_block_MB_ds256": round(state_mb, 3)}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
