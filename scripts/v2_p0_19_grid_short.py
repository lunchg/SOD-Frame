"""P0.19 32 格补测：33-token 短档（有判别力）+ core state_V0，覆盖全部 2^5 组合。

长档 exact 全为地板（0），网格能力列无方差；这一列给同一批格子在训练分布内的读数。
输出 runs/v2_p0_19_grid_short.json
"""
from __future__ import annotations

import itertools
import json
import os
import sys

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402


def main():
    ckpt = os.path.join(RUNS, "v2_p0_19_coverage_last.pt")
    m, cfg, step, _, _ = V.build(ckpt)
    r16, _ = V.load_anchors()
    short = [r for r in r16 if r["tier"] == 0][:12]
    core = V.core_battery()["state_V0"]
    factors = ["rule", "limit", "readout", "phase", "recompute"]
    cells = []
    for bits in itertools.product([0, 1], repeat=5):
        sw = dict(zip(factors, bits))
        restore = V.apply_switches(m, sw)
        try:
            r = V.eval_rows(m, short, mode="full")
            eng = V.Eng(m)
            hits = [1 if V.E.gen(eng, p) == g else 0 for (p, g) in core]
            cells.append({"factors": sw,
                          "short_33tok": {"rate": r["rate"], "n": r["n"],
                                          "vectors": r["vectors"]},
                          "core_state_V0": {"rate": round(sum(hits) / len(hits), 4),
                                            "n": len(hits), "vectors": hits}})
        finally:
            restore()
    obj = {"experiment": "P0.19 32 格短档补测（33-token repeat + core state_V0）",
           "ckpt": os.path.basename(ckpt), "step": step,
           "note": "长档 exact 全为地板，此列提供训练分布内的机制判别力",
           "cells": cells}
    json.dump(obj, open(os.path.join(RUNS, "v2_p0_19_grid_short.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print("grid_short ->", len(cells), "cells")
    for c in cells:
        print(c["factors"], c["short_33tok"]["rate"], c["core_state_V0"]["rate"])


if __name__ == "__main__":
    main()
