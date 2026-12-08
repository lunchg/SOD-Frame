"""determinism.py -- make inference reproducible, which it currently is not.

The measure audit found the decisive evidence directly on disk: two JSON files written four
minutes apart, from the same checkpoint, the same prompt, the same greedy decode, report
COPY 0.833 and COPY 1.000.

    runs/v2_n153_context_compression.json  03:12:50  "2 truncate to the fact" copy 0.833
    runs/v2_n155_compression_grounded.json 03:16:00  "1 query-aware truncate" copy 1.000

Both scripts build the prompt with the same expression, so one of them is wrong and the
cause is that nothing pins the arithmetic: bf16 matmul reduction order is not fixed, argmax
flips on near-ties, and every threshold in today's work (0.8, 0.95, 0.05) sits inside a
2/12 = 0.167 band.

This module is the one place to set it:

    seed_everything(0)
    torch.use_deterministic_algorithms(True)   (with a warn-only fallback for ops that
                                                have no deterministic kernel)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

It also provides `score_ids` -- scoring generation in TOKEN IDS rather than in decoded text,
because `OCEncoder.decode` silently drops <unk> and therefore shifts the answer window: a
model emitting [unk, '1','0','0','0'] decodes to "1000" and scores as correct.
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_deterministic(warn_only: bool = True) -> dict:
    """pin the arithmetic. Returns what actually took effect, so a caller can print it."""
    state = {}
    try:
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
        state["deterministic_algorithms"] = True
    except Exception as e:                                    # pragma: no cover
        state["deterministic_algorithms"] = "failed: %s" % type(e).__name__
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        state["cudnn_deterministic"] = True
    except Exception as e:                                    # pragma: no cover
        state["cudnn_deterministic"] = "failed: %s" % type(e).__name__
    # CUBLAS_WORKSPACE_CONFIG must be set before CUDA context creation to matter; setting it
    # here helps the next process, and the current one if no matmul has run yet.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    state["cublas_workspace"] = os.environ["CUBLAS_WORKSPACE_CONFIG"]
    return state


@torch.no_grad()
def generate_ids(model, prompt_ids, n_gen=8):
    """greedy generation returning TOKEN IDS. Never decode before scoring."""
    cur = list(prompt_ids)
    out = []
    for _ in range(n_gen):
        x = torch.tensor([cur[-1024:]], device="cuda")
        lg, _ = model(x, None, state_in=None, return_state=True)
        nxt = int(lg[0, -1].argmax())
        out.append(nxt)
        cur.append(nxt)
    return out


def score_by_ids(gen_ids, target_ids):
    """exact-prefix match computed on ids, so an <unk> cannot shift the answer window.

    `OCEncoder.decode` skips <unk>, so decoding first and then slicing [:4] can pull the
    5th token into the answer. Comparing ids avoids that entirely.
    """
    k = min(len(gen_ids), len(target_ids))
    return int(gen_ids[:k] == target_ids[:k])


def repeat_measure(fn, times=3):
    """run a measurement repeatedly and report the spread, which n=12 needs."""
    vals = [fn() for _ in range(times)]
    return {"values": vals, "min": min(vals), "max": max(vals),
            "median": sorted(vals)[len(vals) // 2],
            "spread": max(vals) - min(vals)}


def wilson(k, n, z=1.96):
    """95% Wilson interval -- n=12 gives [0.757, 1.000] for 12/12, which is worth showing."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - s) / d, (c + s) / d)
