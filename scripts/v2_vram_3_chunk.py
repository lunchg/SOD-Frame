"""The cheapest lever on the 514M wall: chunk length.

Measured wall (v2_vram_2_wall514.json, B=1):
    12M   peak 195 MB      in-VRAM
    30M   peak 455 MB      in-VRAM
    67M   peak 1026 MB     in-VRAM
    514M  peak 6185 MB     PAGING (1.7 GB over physical)

activations are ~1.9-2.3x weights at every size, which is a structural property of
the matrix-sea state [B,T,n,ds,ds], not one runaway tensor. The matrix state alone is
    chunk * slots * ds^2 * 4 B * layers
    50 * 8 * 192^2 * 4 * 16 = 944 MB  at 514M
so shortening the chunk attacks it proportionally, without touching the architecture,
without changing what the model computes (only how much of the sequence is in flight
at once), and without the checkpoint() path that this model cannot use.

This probe measures, at 514M only:
    chunk in {50, 32, 16, 8, 4}  -> peak, and whether it clears physical VRAM
    plus the same at 67M as a sanity ladder
Cost: a few minutes per config. If chunk=8 does not fit, the answer is that chunk
alone is not enough and the next lever must be weight/grad precision -- which is a
different measurement, so it is not assumed here.
"""
import gc
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_vram_3_chunk.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}

SIZES = {
    "67M": dict(d_model=768, n_layers=8, n_heads=12, d_state=128, slots=8, K=4, sea_every_n=3),
    "514M": dict(d_model=1536, n_layers=16, n_heads=16, d_state=192, slots=8, K=4, sea_every_n=3),
}


def say(*a):
    print(*a, flush=True)


def clean():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def run(tag, size_kw, chunk, n=2):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    import v2_p0_19_eval as EV

    clean()
    cfg = SODConfig(vocab_size=108, grad_checkpoint=False, **size_kw)
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    try:
        m = SL.SODModel(cfg).cuda().train()
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    except Exception as e:
        return {"size": tag, "chunk": chunk, "error": str(e)[:100]}

    # A sequence long enough that the chunk setting actually binds
    pids = EV.encode("计算 7 + 8。只输出数字。" * 4, EV.STOI)[:chunk + 8]
    aids = EV.encode("15", EV.STOI)
    seq = list(aids) + [EV.EOS]
    x = torch.tensor([pids], device="cuda")
    ce = torch.nn.CrossEntropyLoss()

    def step():
        st, last = None, None
        for s in range(0, x.shape[1], chunk):
            lg, st = m(x[:, s:s + chunk], None, state_in=st, return_state=True)
            last = lg[:, -1]
        loss = ce(last, torch.tensor([aids[0]], device="cuda"))
        for i in range(len(seq) - 1):
            lg2, _ = m(torch.tensor([[seq[i]]], device="cuda"), None, state_in=st,
                       return_state=True)
            loss = loss + ce(lg2[:, -1], torch.tensor([seq[i + 1]], device="cuda"))
        opt.zero_grad()
        loss.backward()
        opt.step()

    try:
        step()                      # warm-up (also the first allocation peak)
        clean()
        for _ in range(n):
            step()
        peak = torch.cuda.max_memory_reserved() / 1e6
        alloc = torch.cuda.max_memory_allocated() / 1e6
    except torch.cuda.OutOfMemoryError as e:
        del m, opt
        clean()
        return {"size": tag, "chunk": chunk, "oom": True, "msg": str(e).split("\n")[0][:90]}

    phys = torch.cuda.get_device_properties(0).total_memory / 1e6
    row = {"size": tag, "chunk": chunk, "seq_len": len(pids),
           "peak_reserved_MB": round(peak, 1), "peak_allocated_MB": round(alloc, 1),
           "physical_MB": round(phys, 1),
           "paging": alloc > phys,
           "headroom_MB": round(phys - peak, 1)}
    say("   [%-5s chunk=%-3d seq=%3d] peak_resv %8.1f  peak_alloc %8.1f  headroom %+8.1f  %s"
        % (tag, chunk, len(pids), row["peak_reserved_MB"], row["peak_allocated_MB"],
           row["headroom_MB"], "PAGING" if row["paging"] else "in-VRAM"))
    del m, opt
    clean()
    return row


def main():
    say("== vram.3: chunk as the lever on the 514M wall ==")
    say("   physical VRAM %.2f GB, bnb AdamW8bit throughout (only proven lever)" %
        (torch.cuda.get_device_properties(0).total_memory / 1e9))
    rows = []
    for tag in ("67M", "514M"):
        say("\n-- %s --" % tag)
        for chunk in (50, 32, 16, 8, 4):
            rows.append(run(tag, SIZES[tag], chunk))
            json.dump({"rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    for tag in ("67M", "514M"):
        pts = [r for r in rows if r.get("size") == tag and "peak_reserved_MB" in r]
        if len(pts) >= 2:
            a, b = pts[0], pts[-1]
            say("   %s: chunk %d -> %d  reduced peak %.0f -> %.0f MB (%.1fx)"
                % (tag, a["chunk"], b["chunk"], a["peak_reserved_MB"],
                   b["peak_reserved_MB"], a["peak_reserved_MB"] / b["peak_reserved_MB"]))
    json.dump({"rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
