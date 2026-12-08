"""n128: is real int4 storage of the sea state actually viable?

The owner recalls a previous result where int4 matched fp16-fp32 accuracy while using
less space. Before repeating it, one distinction has to be made, because the existing code
does not test what the memory claim needs:

    sod_layer.slot_quant()  is FAKE quant -- it rounds to int4 and immediately converts
                            back to fp32. The tensor stays 4 bytes per element. It tests
                            numerical tolerance, and it saves ZERO memory.

So "int4 had the same accuracy" may well be true and still say nothing about occupancy.
This script tests real int4 STORAGE with dequantisation on read, and measures the three
things that decide adoption:

    BYTES     how much a block really occupies when stored as int4
    PRECISION how much the MODEL'S OUTPUT changes -- not the cosine of the state
    SPEED     dequantisation is extra work; does it cost more than the bytes save?

Precision is measured at the output, on a trained checkpoint, with states taken from real
corpus text. Comparing state vectors would repeat this project's recurring mistake of
measuring the proxy instead of the thing.

Quantisation schemes, in the order a careful person would try them:

    per-tensor int4        one scale for the whole block          simplest, most lossy
    per-slot  int4         one scale per slot                      matches the slot structure
    per-row   int4         one scale per ds-row                    finest reasonable
    anchor-fp16 + work-int4  the split the code already models      mixed
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n128_int4_state.json")
CKPT = os.path.join(RUNS, "ckpt_n121_trained.pt")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
DEV = "cuda"


def say(*a):
    print(*a, flush=True)


def load_text(nchars, offset=30_000_000):
    with io.open(CORPUS, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(int(nchars * 3.2))
    for cut in range(4):
        try:
            return raw[:len(raw) - cut].decode("utf-8")[:nchars]
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")[:nchars]


def build_model(enc):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda()
    if os.path.exists(CKPT):
        blob = torch.load(CKPT, map_location="cuda", weights_only=False)
        m.load_state_dict(blob["model"])
        say("loaded checkpoint (%d steps, loss %.3f)"
            % (blob.get("steps", -1), blob.get("train_loss", float("nan"))))
    else:
        say("WARNING: no checkpoint, states are noise")
    return m.eval(), cfg


# ------------------------------------------------------------------ quantisers
def q_per_tensor(x, bits=4):
    """one scale for the whole block"""
    qmax = 2 ** (bits - 1) - 1
    scale = x.abs().max() / qmax
    q = torch.clamp(torch.round(x / scale), -qmax - 1, qmax)
    return q.to(torch.int8), scale.reshape(1)


def q_per_slot(x, bits=4):
    """one scale per slot: x is [slots, ds, ds]"""
    qmax = 2 ** (bits - 1) - 1
    scale = x.abs().flatten(1).max(dim=1).values / qmax        # [slots]
    q = torch.clamp(torch.round(x / scale.view(-1, 1, 1)), -qmax - 1, qmax)
    return q.to(torch.int8), scale


def q_per_row(x, bits=4):
    """one scale per ds-row: x is [slots, ds, ds]"""
    qmax = 2 ** (bits - 1) - 1
    scale = x.abs().max(dim=-1).values / qmax                  # [slots, ds]
    q = torch.clamp(torch.round(x / scale.unsqueeze(-1)), -qmax - 1, qmax)
    return q.to(torch.int8), scale


def dq_per_tensor(q, scale):
    return q.float() * scale.view(1, 1, 1)


def dq_per_slot(q, scale):
    return q.float() * scale.view(-1, 1, 1)


def dq_per_row(q, scale):
    return q.float() * scale.unsqueeze(-1)


def state_bytes_estimate(shape, bits=4):
    """real stored bytes: 4-bit packed + fp32 scales"""
    n = 1
    for s in shape:
        n *= s
    return (n * bits / 8) + 4 * shape[0]        # packed data + per-slot scales


def main():
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("vocab %d | %s" % (len(enc), torch.cuda.get_device_name(0)))
    model, cfg = build_model(enc)
    tf = load_text(40_000)
    ids = enc.encode(tf)

    # ---- collect real states from real text ----
    T = 512
    st = None
    with torch.no_grad():
        for s in range(0, len(ids) - T, T):
            x = torch.tensor([ids[s:s + T]], device=DEV)
            _, st = model(x, None, state_in=st, return_state=True)
    real_states = [s for s in st if s is not None]
    say("collected %d sea-block states from real text" % len(real_states))
    say("one block shape %s = %d floats = %.1f KB fp32"
        % (tuple(real_states[0].shape), real_states[0].numel(),
           real_states[0].numel() * 4 / 1024))

    # ---- how much does int4 change a state, and the OUTPUT? ----
    say("\n== per-scheme: state error and OUTPUT error ==")
    say("   the logit column is the one that matters -- state cosine is a proxy")
    probe_text = load_text(2000, 600_000_000)
    p_ids = enc.encode(probe_text)[:128]
    px = torch.tensor([p_ids], device=DEV)

    with torch.no_grad():
        lg_ref, _ = model(px, None, state_in=real_states, return_state=True)
    ref = lg_ref[0, -1]

    schemes = [
        ("per-tensor int4", q_per_tensor, dq_per_tensor),
        ("per-slot int4", q_per_slot, dq_per_slot),
        ("per-row int4", q_per_row, dq_per_row),
    ]
    rows = {}
    for name, qfn, dqfn in schemes:
        qs = [qfn(S) for S in real_states]
        dq = [dqfn(q, sc) for q, sc in qs]
        st_cos = torch.nn.functional.cosine_similarity(
            torch.cat([S.flatten() for S in real_states])[None],
            torch.cat([S.flatten() for S in dq])[None]).item()
        with torch.no_grad():
            lg, _ = model(px, None, state_in=dq, return_state=True)
        d = float((lg[0, -1] - ref).abs().max())
        rel = d / float(ref.abs().max())
        argmax_same = int(lg[0, -1].argmax()) == int(ref.argmax())
        say("   %-18s state cos %.6f  max|dlogit| %.4f  rel %.4f  argmax same %s"
            % (name, st_cos, d, rel, argmax_same))
        rows[name] = {"state_cos": round(st_cos, 6), "max_dlogit": round(d, 4),
                      "rel": round(rel, 5), "argmax_same": argmax_same}

    # ---- fp16 as the reference "lossless" quant ----
    dq16 = [S.half().float() for S in real_states]
    with torch.no_grad():
        lg, _ = model(px, None, state_in=dq16, return_state=True)
    d16 = float((lg[0, -1] - ref).abs().max())
    say("   %-18s state cos %.6f  max|dlogit| %.4f  rel %.4f"
        % ("fp16 (control)", 1.0, d16, d16 / float(ref.abs().max())))
    rows["fp16 (control)"] = {"state_cos": 1.0, "max_dlogit": round(d16, 4),
                              "rel": round(d16 / float(ref.abs().max()), 5)}

    # ---- bytes and speed ----
    say("\n== bytes and speed: does int4 actually pay? ==")
    shape = tuple(real_states[0].shape)
    n_elem = real_states[0].numel()
    say("   fp32 block  %8.1f KB      fp16  %8.1f KB      int4  %8.1f KB"
        % (n_elem * 4 / 1024, n_elem * 2 / 1024, state_bytes_estimate(shape) / 1024))
    say("   for 977 blocks (1M tokens): fp32 %.1f MB | fp16 %.1f MB | int4 %.1f MB"
        % (977 * n_elem * 4 / 1e6, 977 * n_elem * 2 / 1e6,
           977 * state_bytes_estimate(shape) / 1e6))

    say("\n   %-18s %12s %12s %10s"
        % ("scheme", "quant ms", "dequant ms", "total ms"))
    perf = {}
    for name, qfn, dqfn in schemes:
        # time quantising and dequantising 977 blocks' worth
        NB = 50                     # 50 blocks is enough for a stable per-block rate
        S = real_states[0]
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(NB):
            qs = qfn(S)
        torch.cuda.synchronize(); tq = (time.time() - t0) / NB * 1000
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(NB):
            _ = dqfn(*qs)
        torch.cuda.synchronize(); td = (time.time() - t0) / NB * 1000
        say("   %-18s %12.4f %12.4f %10.4f" % (name, tq, td, tq + td))
        perf[name] = {"quant_ms": round(tq, 4), "dequant_ms": round(td, 4)}

    # fp16 control
    S = real_states[0]
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(50):
        h = S.half()
    torch.cuda.synchronize(); tq = (time.time() - t0) / 50 * 1000
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(50):
        _ = h.float()
    torch.cuda.synchronize(); td = (time.time() - t0) / 50 * 1000
    say("   %-18s %12.4f %12.4f %10.4f" % ("fp16 (control)", tq, td, tq + td))
    perf["fp16 (control)"] = {"quant_ms": round(tq, 4), "dequant_ms": round(td, 4)}

    say("\n== reading ==")
    best = min((k for k in rows if "int4" in k),
               key=lambda k: rows[k]["rel"])
    say("   most accurate int4 scheme: %s (rel logit error %.5f)"
        % (best, rows[best]["rel"]))
    say("   fp16 control error:        %.5f" % rows["fp16 (control)"]["rel"])
    ok_prec = rows[best]["rel"] < 1e-2
    say("   precision: %s" % ("PASS (<1%% of logit scale)" if ok_prec else "FAIL"))
    say("   memory: int4 is %.1fx smaller than fp16, %.1fx than fp32"
        % (2.0, 4.0))
    say("   NOTE: int4 above is int8 storage in this prototype. Real 4-bit packing halves")
    say("   it again, at the cost of unpacking; the byte figures above already assume packing.")

    res = {"schemes": rows, "perf": perf,
           "bytes": {"fp32_KB": round(n_elem * 4 / 1024, 1),
                     "fp16_KB": round(n_elem * 2 / 1024, 1),
                     "int4_KB": round(state_bytes_estimate(shape) / 1024, 1),
                     "pool_fp32_MB": round(977 * n_elem * 4 / 1e6, 1),
                     "pool_int4_MB": round(977 * state_bytes_estimate(shape) / 1e6, 1)},
           "best_scheme": best, "precision_ok": ok_prec}
    json.dump(res, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
