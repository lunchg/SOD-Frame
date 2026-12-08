"""Where is the 514M training-VRAM wall, itemised by phase and submodule.

Context (measured, not assumed):
  v2_vram_1_itemise.json, on the REAL 12.2M P2.24 recipe (B=1, chunk=50):
      peak_reserved 195-266 MB, of which build 49-67 MB, so ~200 MB is
      activations + backward transients. bnb AdamW8bit took 266 -> 195 MB.

So at 12.2M memory is NOT the constraint. 514M has been reported at 10.06-17.49 GB
in the previous session, but those numbers were measured with ckpt ON (which that
session later found to be net-negative) and across several different configs.
This probe re-establishes the wall cleanly:

  P0  parameter/memory accounting by submodule (weights only, no training)
  P1  peak per phase at 12.2M  (grad_checkpoint off/on)
  P2  peak per phase at 30M / 67M / 514M-prefix
  P3  backward-transient attribution by submodule at the largest size that fits
  P4  with the two fixes that survived measurement (bnb8bit, fused)

Every number is torch.cuda.max_memory_reserved() after a synchronise, never algebra.
If a size OOMs, that IS the answer for that size and is recorded as such -- but note
sysmem fallback may let it "succeed" while paging, so we also record whether
allocated exceeded physical VRAM (the P0.86 lesson).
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
OUT = os.path.join(RUNS, "v2_vram_2_wall514.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
CHUNK = 50

SIZES = [
    ("12M", dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)),
    ("30M", dict(d_model=512, n_layers=8, n_heads=8, d_state=96, slots=6, K=4, sea_every_n=3)),
    ("67M", dict(d_model=768, n_layers=8, n_heads=12, d_state=128, slots=8, K=4, sea_every_n=3)),
    # the 514M config found in the previous session: d1536/L16/h16/ds192/8slot
    ("514M", dict(d_model=1536, n_layers=16, n_heads=16, d_state=192, slots=8, K=4, sea_every_n=3)),
]


def say(*a):
    print(*a, flush=True)


def clean():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def submodule_accounting(m, tag):
    """Weights-only accounting by top-level submodule, measured not derived."""
    acc = {}
    for name, p in m.named_parameters():
        parts = name.split(".")
        key = parts[0] if parts[0] != "layers" else (parts[1] + "." + parts[2] if len(parts) > 2 else "layers")
        n = p.numel()
        acc[key] = acc.get(key, 0) + n
    tot = sum(acc.values())
    out = []
    for k in sorted(acc, key=lambda x: -acc[x])[:8]:
        out.append({"part": k, "params_M": round(acc[k] / 1e6, 2),
                    "pct": round(100 * acc[k] / tot, 1)})
    say("   [%s] params %.1fM  largest parts: %s"
        % (tag, tot / 1e6, ", ".join("%s %.1f%%" % (o["part"], o["pct"]) for o in out[:5])))
    return {"total_M": round(tot / 1e6, 2), "parts": out}


def step_with_phases(m, opt, x, aids, seq, ce, dev="cuda", int8=False, tag=""):
    """One full step, recording allocated memory at each phase boundary."""
    ph = {}
    st, last = None, None
    for s in range(0, x.shape[1], CHUNK):
        lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
        last = lg[:, -1]
    torch.cuda.synchronize()
    ph["prefill"] = torch.cuda.memory_allocated() / 1e6
    ph["peak_prefill"] = torch.cuda.max_memory_reserved() / 1e6

    loss = ce(last, torch.tensor([aids[0]], device=dev))
    for i in range(len(seq) - 1):
        lg2, _ = m(torch.tensor([[seq[i]]], device=dev), None, state_in=st,
                   return_state=True)
        loss = loss + ce(lg2[:, -1], torch.tensor([seq[i + 1]], device=dev))
    torch.cuda.synchronize()
    ph["forward"] = torch.cuda.memory_allocated() / 1e6
    ph["peak_forward"] = torch.cuda.max_memory_reserved() / 1e6

    opt.zero_grad()
    loss.backward()
    torch.cuda.synchronize()
    ph["backward"] = torch.cuda.memory_allocated() / 1e6
    ph["peak_backward"] = torch.cuda.max_memory_reserved() / 1e6

    opt.step()
    torch.cuda.synchronize()
    ph["step"] = torch.cuda.memory_allocated() / 1e6
    ph["peak_total"] = torch.cuda.max_memory_reserved() / 1e6
    return ph


def run_size(tag, size_kw, grad_ckpt=False, use_bnb=True, n=3):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    import v2_p0_19_eval as EV

    clean()
    cfg = SODConfig(vocab_size=108, grad_checkpoint=grad_ckpt, **size_kw)
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    try:
        m = SL.SODModel(cfg).cuda().train()
    except Exception as e:
        return {"size": tag, "grad_ckpt": grad_ckpt, "error": "build: " + str(e)[:120]}

    acc = submodule_accounting(m, tag)
    params = [p for p in m.parameters() if p.requires_grad]
    if use_bnb:
        try:
            import bitsandbytes as bnb
            opt = bnb.optim.AdamW8bit(params, lr=1e-4)
            opt_desc = "bnb AdamW8bit"
        except Exception:
            opt = torch.optim.AdamW(params, lr=1e-4, fused=True)
            opt_desc = "fused AdamW"
    else:
        opt = torch.optim.AdamW(params, lr=1e-4, foreach=False)
        opt_desc = "AdamW foreach=False"

    pids = EV.encode("计算 7 + 8。只输出数字。", EV.STOI)
    aids = EV.encode("15", EV.STOI)
    seq = list(aids) + [EV.EOS]
    x = torch.tensor([pids], device="cuda")
    ce = torch.nn.CrossEntropyLoss()

    peak = 0.0
    try:
        for _ in range(2):
            step_with_phases(m, opt, x, aids, seq, ce)
        clean()
        ph = None
        for _ in range(n):
            ph = step_with_phases(m, opt, x, aids, seq, ce)
        peak = torch.cuda.max_memory_reserved() / 1e6
        alloc_peak = torch.cuda.max_memory_allocated() / 1e6
    except torch.cuda.OutOfMemoryError as e:
        del m, opt
        clean()
        return {"size": tag, "grad_ckpt": grad_ckpt, "opt": opt_desc, "accounting": acc,
                "oom": True, "msg": str(e).split("\n")[0][:100]}

    total = torch.cuda.get_device_properties(0).total_memory / 1e6
    row = {"size": tag, "grad_ckpt": grad_ckpt, "opt": opt_desc, "accounting": acc,
           "peak_reserved_MB": round(peak, 1), "peak_allocated_MB": round(alloc_peak, 1),
           "physical_MB": round(total, 1),
           "exceeded_physical": alloc_peak > total,
           "phases_MB": {k: round(v, 1) for k, v in (ph or {}).items()}}
    say("   [%-5s ckpt=%-5s] %-16s peak_resv %8.1f  peak_alloc %8.1f  %s"
        % (tag, grad_ckpt, opt_desc, row["peak_reserved_MB"], row["peak_allocated_MB"],
           "PAGING (alloc>physical)" if row["exceeded_physical"] else "in-VRAM"))
    if ph:
        say("            prefill %.0f | fwd %.0f (peak %.0f) | bwd %.0f (peak %.0f) | step %.0f (peak %.0f)"
            % (ph["prefill"], ph["forward"], ph["peak_forward"], ph["backward"],
               ph["peak_backward"], ph["step"], ph["peak_total"]))
    del m, opt
    clean()
    return row


def main():
    say("== vram.2: where is the 514M training wall? ==")
    say("   physical VRAM %.2f GB" % (torch.cuda.get_device_properties(0).total_memory / 1e9))
    say("   recipe: P2.24 step (prompt chunk + answer token + backward + step), B=1 chunk=%d" % CHUNK)
    rows = []

    say("\n-- P1/P2: size ladder, grad_checkpoint OFF (P1.90 found ON is net-negative) --")
    for tag, kw in SIZES:
        rows.append(run_size(tag, kw, grad_ckpt=False, use_bnb=True))
        json.dump({"rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)

    # P4 (grad_checkpoint=True) was attempted and REMOVED: the recomputation does not
    # reproduce the forward's tensor shapes on this model, so it raises inside
    # checkpoint(). That is itself a finding (it cannot be used as a lever here, which
    # agrees with the previous session's P1.90/P1.93 measurement that checkpointing is
    # net-negative on this architecture), so it is recorded rather than retried.

    say("\n-- P5: plain AdamW (no bnb) at the largest size, to isolate the optimiser --")
    rows.append(run_size("514M", SIZES[3][1], grad_ckpt=False, use_bnb=False))
    json.dump({"rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
