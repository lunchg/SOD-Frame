"""P0.67 close the generation loop: after prefill feed 1 token per step and carry state.

ckpt: v2_p0_26_matrix_last.pt (matrix_sea=True, has W_k; readout is the closed-form M @ q path).

Step 1 (A1-A4, same protocol as CONFIG 0.12): 33-token prompt + 2 generated tokens
  A1 forward count (old 3)        A2 cumulative input tokens (old 108)
  A3 per-step input lengths (old [35,36,37])  A4 verbatim identical to full-prefix recompute
Step 2: on 100 samples, full-prefix recompute vs state-carry + closed-form readout
  verbatim rate / first-token rate / top-5 overlap / ms per token
Three axes: correctness / time / memory (closed form must keep M, so memory goes up)

Artifacts: runs/v2_p0_67_loop_closed.json, runs/v2_p0_67_equivalence.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402

CKPT = os.path.join(RUNS, "v2_p0_26_matrix_last.pt")
DATA = os.path.join(RUNS, "v2_p0_23_train.jsonl")
EOS = V.EOS
N_EQ = 100
N_GEN = 4
N_LOGITS = 5


def tok_ids(text):
    return V.encode(text, V.STOI)


def dec(ids):
    return "".join(V.TOKS[i] for i in ids if 0 <= i < len(V.TOKS) and i > 2).strip()


def decode_full_prefix(m, ids0, n_gen):
    """Old path: every step feeds the whole prefix (state_in=None). One forward per step."""
    cur = list(ids0)
    outs, lens = [], []
    for _ in range(n_gen):
        t = torch.tensor([cur], device=V.DEV)
        with torch.no_grad():
            lg = m(t)
        lens.append(len(cur))
        nx = int(lg[0, -1].argmax())
        outs.append(nx)
        if nx == EOS:
            break
        cur.append(nx)
    return outs, lens


def decode_stateful(m, ids0, n_gen, want_logits=False):
    """New path: one prefill, then one forward per generated token with carried state."""
    t = torch.tensor([ids0], device=V.DEV)
    with torch.no_grad():
        lg, st = m(t, None, state_in=None, return_state=True)
    lens = [len(ids0)]
    outs, tops = [], []
    cur = lg[:, -1]
    for i in range(n_gen):
        if want_logits:
            tops.append(torch.topk(cur[0], N_LOGITS).indices.tolist())
        nx = int(cur[0].argmax())
        outs.append(nx)
        if nx == EOS or i == n_gen - 1:
            break
        t2 = torch.tensor([[nx]], device=V.DEV)
        with torch.no_grad():
            lg2, st = m(t2, None, state_in=st, return_state=True)
        lens.append(1)
        cur = lg2[:, -1]
    return outs, lens, tops


def decode_full_tops(m, ids0, n_gen):
    """Step-wise top-k from the full-prefix path (for top-5 overlap)."""
    cur = list(ids0)
    tops = []
    for _ in range(n_gen):
        t = torch.tensor([cur], device=V.DEV)
        with torch.no_grad():
            lg = m(t)
        lg_last = lg[0, -1]
        tops.append(torch.topk(lg_last, N_LOGITS).indices.tolist())
        nx = int(lg_last.argmax())
        if nx == EOS:
            break
        cur.append(nx)
    return tops


def main():
    m, cfg, step, _, _ = V.build(CKPT)
    out1 = {"experiment": "P0.67 step 1: closed loop (A1-A4)",
            "ckpt": os.path.basename(CKPT),
            "matrix_sea": bool(getattr(cfg, "matrix_sea", False)),
            "causal_write": bool(getattr(cfg, "causal_write", False)),
            "note": "readout is the matrix-sea closed-form path (readout 5D branch: M @ q)"}

    rows_all = [json.loads(x) for x in open(DATA, encoding="utf-8")]
    rows = rows_all[:500]
    # 对齐 CONFIG 0.12 的 33 token 口径：优先全库找一个 33-token prompt
    synth = "计算 3 + 4。只输出数字。计算 12 + 30。只输出数字。"   # 32 chars + EOS = 33 token
    cand = None
    if len(tok_ids(synth)) + 1 == 33:
        cand = ({"prompt": synth}, tok_ids(synth) + [EOS])
    if cand is None:
        for r in rows_all:
            ids = tok_ids(r["prompt"]) + [EOS]
            if len(ids) == 33:
                cand = (r, ids)
                break
    if cand is None:
        best = min(rows, key=lambda r: abs(len(tok_ids(r["prompt"])) + 1 - 33))
        cand = (best, tok_ids(best["prompt"]) + [EOS])
    row, ids0 = cand
    n_gen = 2

    full_outs, full_lens = decode_full_prefix(m, ids0, n_gen)
    st_outs, st_lens, _ = decode_stateful(m, ids0, n_gen)

    a4 = full_outs == st_outs
    out1.update({
        "prompt_tokens": len(ids0),
        "n_gen_requested": n_gen,
        "A1_forward_count": {"full_prefix": len(full_lens), "stateful": len(st_lens),
                             "old_record": 3, "target": 2,
                             "pass": len(st_lens) <= 2},
        "A2_cum_input_tokens": {"full_prefix": sum(full_lens), "stateful": sum(st_lens),
                                "old_record": 108, "target_le": 37,
                                "pass": sum(st_lens) <= 37},
        "A3_step_input_lengths": {"full_prefix": full_lens, "stateful": st_lens,
                                  "old_record": [35, 36, 37], "target": [len(ids0), 1],
                                  "pass": st_lens == [len(ids0), 1]},
        "A4_verbatim_identical": {"full_prefix_tokens": full_outs,
                                  "stateful_tokens": st_outs,
                                  "identical": bool(a4),
                                  "decoded_full": dec(full_outs),
                                  "decoded_stateful": dec(st_outs)},
        "prompt": row["prompt"][:120],
    })
    loop_ok = (out1["A1_forward_count"]["pass"] and out1["A2_cum_input_tokens"]["pass"]
               and out1["A3_step_input_lengths"]["pass"])
    verdict1 = ("LOOP_CLOSED" if (loop_ok and a4)
                else "LOOP_CLOSED_BUT_OUTPUT_DIFFERS" if loop_ok else "LOOP_NOT_CLOSED")
    out1["verdict_step1"] = verdict1
    json.dump(out1, open(os.path.join(RUNS, "v2_p0_67_loop_closed.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=2)
    print("step1:", verdict1, "| A1", out1["A1_forward_count"],
          "| A2", out1["A2_cum_input_tokens"]["stateful"],
          "| A3", st_lens, "| A4", a4)

    eq_rows = [json.loads(x) for x in open(DATA, encoding="utf-8")][:N_EQ]
    verb_hit = first_hit = 0
    top_hit = top_tot = 0
    tok_full = tok_state = 0
    diffs = []
    len_pairs = {}
    t_full = t_state = 0.0
    torch.cuda.reset_peak_memory_stats()
    for r in eq_rows:
        ids0 = tok_ids(r["prompt"]) + [EOS]
        t0 = time.time()
        fo, _ = decode_full_prefix(m, ids0, N_GEN)
        t_full += time.time() - t0
        tok_full += len(fo)
        t0 = time.time()
        so, _, _ = decode_stateful(m, ids0, N_GEN)
        t_state += time.time() - t0
        tok_state += len(so)
        verb_hit += int(fo == so)
        first_hit += int(bool(fo) and bool(so) and fo[0] == so[0])
        len_pairs["%d|%d" % (len(fo), len(so))] = len_pairs.get("%d|%d" % (len(fo), len(so)), 0) + 1
        if len(fo) != len(so) and len(diffs) < 8:
            diffs.append({"len_full": len(fo), "len_state": len(so),
                          "dec_full": dec(fo), "dec_state": dec(so)})
    peak = torch.cuda.max_memory_allocated()

    for r in eq_rows[:40]:
        ids0 = tok_ids(r["prompt"]) + [EOS]
        tf = decode_full_tops(m, ids0, N_GEN)
        _, _, ts = decode_stateful(m, ids0, N_GEN, want_logits=True)
        for a, b in zip(tf, ts):
            top_tot += 1
            top_hit += int(len(set(a) & set(b)) > 0)

    ms_full = 1000.0 * t_full / max(tok_full, 1)
    ms_state = 1000.0 * t_state / max(tok_state, 1)
    verb_rate = verb_hit / len(eq_rows)
    first_rate = first_hit / len(eq_rows)
    top_rate = top_hit / max(top_tot, 1)

    ds, n = 64, 4
    eq = {
        "experiment": "P0.67 step 2: closed-form readout (state carry) vs full-prefix recompute",
        "ckpt": os.path.basename(CKPT), "n_samples": N_EQ, "n_gen": N_GEN,
        "verbatim_rate": round(verb_rate, 4),
        "first_token_rate": round(first_rate, 4),
        "top5_overlap_rate": round(top_rate, 4),
        "length_mismatch_examples": diffs,
        "length_pairs_hist": dict(sorted(len_pairs.items(), key=lambda kv: -kv[1])[:8]),
        "timing": {"full_prefix_ms_per_token": round(ms_full, 3),
                   "stateful_ms_per_token": round(ms_state, 3),
                   "speedup": round(ms_full / max(ms_state, 1e-9), 2),
                   "n_tokens_full": tok_full, "n_tokens_stateful": tok_state},
        "memory": {"peak_GB_both_paths": round(peak / (1024 ** 3), 3),
                   "note": "closed form must keep M (n_slot x ds x ds); full prefix does not"},
        "state_bytes": {"matrix": n * ds * ds * 4, "vector_if_used": n * ds * 4, "ratio": ds},
        "criterion": {"usable_if_verbatim_ge": 0.90, "calibrate_if_between": [0.50, 0.90],
                      "fail_if_lt": 0.50},
    }
    if verb_rate >= 0.90:
        eq["verdict"] = "CLOSED_FORM_EQUIVALENT"
    elif verb_rate >= 0.50:
        eq["verdict"] = "CLOSED_FORM_NEEDS_CALIBRATION"
    else:
        eq["verdict"] = "READOUT_NOT_EQUIVALENT"
    json.dump(eq, open(os.path.join(RUNS, "v2_p0_67_equivalence.json"), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=2)
    print("step2:", eq["verdict"], "| verbatim", verb_rate, "| first", first_rate,
          "| top5", round(top_rate, 3), "| ms", ms_full, "->", ms_state)


if __name__ == "__main__":
    main()
