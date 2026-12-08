# -*- coding: utf-8 -*-
"""offline self-test: run each script's summary/verdict plumbing with a FAKE model, so a
KeyError or a formatting crash is found in seconds instead of after a 15-minute GPU run.

The fake model is never claimed to be a measurement. It exists only to exercise every code
path that consumes the numbers: _summarise -> _log/_print -> _verdict -> U.emit.
"""
import io
import json
import os
import sys
import types

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)


def check_n155():
    """build synthetic arms shaped exactly like the real ones and call _verdict."""
    import importlib
    mod = importlib.import_module("v2_n155_compression_grounded")
    gids = ["A", "B", "C", "D"]
    ns = {"A": 12, "B": 8, "C": 8, "D": 8}
    metrics = ("copy", "wrong_slot", "grounded", "invented", "refused")

    def fake_arm(rate_by_group, other_rate=0.0):
        per_run = []
        for _ in range(3):
            counts = {g: {m: [0, 0] for m in metrics} for g in gids}
            for g in gids:
                n = ns[g]
                k = int(round(rate_by_group.get(g, 0.0) * n))
                counts[g]["copy"] = [k, n]
                counts[g]["grounded"] = [k, n]
                counts[g]["wrong_slot"] = [int(round(other_rate * n)), n]
                counts[g]["invented"] = [n - k, n]
                counts[g]["refused"] = [0, n]
            per_run.append({"by_group": counts})
        return mod._summarise(per_run, {g: [0] * ns[g] for g in gids})

    a0 = fake_arm({"A": 1.0, "B": 0.0, "C": 0.0, "D": 1.0})
    a1 = fake_arm({"A": 1.0, "B": 0.25, "C": 0.0, "D": 0.5})
    a2 = fake_arm({"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.875})
    a4 = fake_arm({"A": 1.0, "B": 0.0, "C": 0.0, "D": 1.0})
    a5 = fake_arm({"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0})
    a6 = fake_arm({"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0})
    a7 = fake_arm({"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0})
    blind_rows = {}
    for B, kept in ((22, 4), (26, 16), (28, 33)):
        blind_rows[B] = {"arm": fake_arm({"A": 1.0 if kept > 20 else 0.0, "B": 0.0,
                                          "C": 0.0, "D": 1.0 if kept > 20 else 0.0}),
                         "fp": "deadbeef", "bytes": float(B), "answer_kept": kept,
                         "decoy_kept": 0, "n": 36, "samples": []}
    verdict, reading = mod._verdict(a0, a1, a2, blind_rows, a4, a5, a6, a5, 36, 0.0, None)
    assert isinstance(verdict, str) and len(verdict) > 40, "verdict too short"
    for line in reading:
        assert isinstance(line, str)
    print("n155 _verdict OK  -> %s" % verdict[:90])
    return verdict


def check_n153():
    import importlib
    mod = importlib.import_module("v2_n153_context_compression")
    gids = ["A", "B", "C", "D"]
    ns = {"A": 12, "B": 8, "C": 8, "D": 8}
    metrics = ("copy", "grounded", "other_num", "refused")

    def fake_arm(rate):
        per_run = []
        for _ in range(3):
            counts = {g: {m: [0, 0] for m in metrics} for g in gids}
            for g in gids:
                n = ns[g]
                k = int(round(rate * n))
                counts[g]["copy"] = [k, n]
                counts[g]["grounded"] = [k, n]
                counts[g]["other_num"] = [0, n]
                counts[g]["refused"] = [n - k, n]
            per_run.append({"by_group": counts})
        return mod._summarise(per_run, {g: [0] * ns[g] for g in gids})

    good = fake_arm(1.0)
    zero = fake_arm(0.0)
    table = {
        "0 verbatim": {"arm": good, "fp": "a", "bytes": 73.8, "note": ""},
        "1 query-aware truncate": {"arm": good, "fp": "b", "bytes": 31.2, "note": ""},
        "2 blind 18-char budget": {"arm": zero, "fp": "c", "bytes": 54.0, "note": ""},
        "2 blind 24-char budget": {"arm": good, "fp": "d", "bytes": 67.1, "note": ""},
        "3 codebook 7-bit (128 codes)": {"arm": good, "fp": "e", "bytes": 23.8, "note": ""},
        "4 zlib lossless": {"arm": good, "fp": "f", "bytes": 84.7, "note": ""},
    }
    blind_rows = {18: {"arm": zero, "answer_kept": 0, "n": 36},
                  24: {"arm": good, "answer_kept": 20, "n": 36},
                  28: {"arm": good, "answer_kept": 28, "n": 36}}
    verdict, reading = mod._verdict(table, good, zero, fake_arm(0.0), True, 73.8,
                                    393216, 196608, zero, 0, 36, blind_rows,
                                    (18, 24, 28), None)
    assert isinstance(verdict, str) and len(verdict) > 40
    for line in reading:
        assert isinstance(line, str)
    print("n153 _verdict OK  -> %s" % verdict[:90])
    return verdict


def check_n151():
    """n151._summarise and _print_arm, with synthetic counters."""
    import importlib
    mod = importlib.import_module("v2_n151_marker_channel")
    gids = {"A": [0] * 12, "B": [0] * 8, "C": [0] * 8, "D": [0] * 8}
    metrics = ("hit", "refused", "emits_digit", "grounded")

    def fake_arm(rate):
        per_run = []
        for _ in range(3):
            counts = {g: {m: [0, 0] for m in metrics} for g in gids}
            for g, ks in gids.items():
                n = len(ks)
                k = int(round(rate * n))
                for m in metrics:
                    counts[g][m] = [k, n]
            per_run.append({"by_group": counts})
        return mod._summarise(per_run, gids, "copy")

    s = fake_arm(1.0)
    assert s["reproducible"] is True, "identical repeats must be reproducible"
    assert s["hit"]["n"] == 36
    s2 = fake_arm(0.0)
    for arm in ("copy", "guess"):
        mod._print_arm(lambda *a: None, s, arm)
    print("n151 _summarise/_print_arm OK (36 cases, reproducible=%s)" % s["reproducible"])
    return s


def main():
    check_n151()
    check_n155()
    check_n153()
    print("\nOFFLINE SELF-TEST PASS")


if __name__ == "__main__":
    main()
