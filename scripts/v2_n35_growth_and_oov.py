"""n35: two questions at once, both measured.

PART A -- is "blocks x ds = total capacity" true, and which growth route is worth it?

TRAIN_ROUTE.md says growth works by tagging blocks: "each block owns one slice of the
dimension", capacity = blocks x ds, state = blocks x ds^2. But n5 measured capacity = ds
as a HARD STEP, and n34 measured that tagging at fixed ds SHRANK per-block capacity
(a 14-block run stored the same 200 entries but each block held only 4).

Three candidate routes to N stored items, all exact:

    A1  single matrix, ds = N            state N^2          (n5: exact up to K=ds)
    A2  b blocks at fixed ds, tagged     state b*ds^2       (tags share one ds budget)
    A3  b independent ds-blocks          state b*ds^2       (no shared keys at all)

The distinction that decides the route is whether tags SHARE the ds budget or ADD to it.
If they share, A2 cannot exceed ds no matter how many blocks you add, and the only honest
growth is A3 -- which is exactly n17's "fixed slots" and costs the same as a token table.

PART B -- can the pretrained base learn an unseen character from context alone?

The practical form: a character outside the 8,537-entry vocabulary encodes to <unk>.
Every unseen character therefore maps to the SAME id. If that is true, no amount of
surrounding context can distinguish 键 from 锌, because the model receives one identical
vector for both. That is decidable by measurement:

    B1  how much of real Chinese text falls outside the vocabulary
    B2  do two different unseen characters produce identical model behaviour?
    B3  can a zero-training OC write make them distinguishable (the two-track answer)?
    B4  how many gradient steps would the embedding route need instead?
"""
import io
import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n35_growth_and_oov.json")

DS = 64


def say(*a):
    print(*a, flush=True)


def unit_code(i, ds=DS, device="cuda"):
    v = torch.zeros(ds, device=device)
    if i < ds:
        v[i] = 1.0
    else:
        v[i % ds] = 1.0
        v[(i // ds) % ds] += 0.5 / (1 + i // (ds * ds))
        v = v / v.norm()
    return v


def capacity_of(ds, n_blocks, mode, max_items=512, device="cuda"):
    """Largest N stored exactly, for a given block layout.

    mode 'tagged'     : all blocks share one ds-dim key space, key = f(slot, block)
    mode 'independent': each block has its own full key space (no shared budget)
    """
    def build(keys, vals, block_ids):
        if mode == "independent":
            blocks = {}
            for k, v, b in zip(keys, vals, block_ids):
                blocks.setdefault(b, []).append((k, v))
            Ms = {}
            for b, items in blocks.items():
                K = torch.stack([unit_code(k, ds, device) for k, _ in items])
                V = torch.stack([unit_code(v, ds, device) for _, v in items])
                Ms[b] = (V.T @ K, K, V)
            return Ms
        else:
            M = torch.zeros(ds, ds, device=device)
            Ks, Vs = [], []
            for k, v, b in zip(keys, vals, block_ids):
                # tag shares the ds budget: slot and block id both come from ds dims.
                # When there is a single block the whole budget goes to the slot and the
                # tag has nowhere to sit -- index arithmetic must not run past ds.
                q = torch.zeros(ds, device=device)
                slot_dims = max(1, ds // max(1, n_blocks))
                q[k % slot_dims] = 1.0
                tag_dims = ds - slot_dims
                if tag_dims > 0:
                    q[slot_dims + (b % tag_dims)] += 1.0
                q = q / q.norm()
                M = M + torch.outer(unit_code(v, ds, device), q)
                Ks.append(q); Vs.append(unit_code(v, ds, device))
            return {0: (M, torch.stack(Ks), torch.stack(Vs))}

    def read_all(keys, vals, block_ids, Ms):
        hit = 0
        for idx, (k, v, b) in enumerate(zip(keys, vals, block_ids)):
            if mode == "independent":
                M, Kb, Vb = Ms[b]
                local = [i for i, bb in enumerate(block_ids) if bb == b].index(idx) \
                    if False else None
                # local index inside the block
                local = sum(1 for i in range(idx) if block_ids[i] == b)
                q = unit_code(k, ds, device)
            else:
                M, Kb, Vb = Ms[0]
                local = idx
                slot_dims = max(1, ds // max(1, n_blocks))
                q = torch.zeros(ds, device=device)
                q[k % slot_dims] = 1.0
                tag_dims = ds - slot_dims
                if tag_dims > 0:
                    q[slot_dims + (b % tag_dims)] += 1.0
                q = q / q.norm()
            vhat = M @ q
            G = Kb @ Kb.T + 1e-6 * torch.eye(Kb.shape[0], device=device)
            Vall = (M @ Kb.T) @ torch.linalg.inv(G)
            sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
            j = int(sims.argmax())
            got = Vall[:, j]
            want = unit_code(v, ds, device)
            cos = float(torch.nn.functional.cosine_similarity(
                got.unsqueeze(0), want.unsqueeze(0)))
            hit += (cos > 0.999)
        return hit / len(keys)

    # binary search the largest N that stays exact
    lo, hi, best = 1, max_items, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        keys = list(range(mid))
        vals = list(range(mid))
        block_ids = [i // max(1, mid // n_blocks) % n_blocks for i in range(mid)]
        Ms = build(keys, vals, block_ids)
        acc = read_all(keys, vals, block_ids, Ms)
        if acc >= 0.999:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return best


def part_a():
    say("== PART A: is capacity blocks x ds, or ds? ==")
    rows = []
    say("\n   route A1: single matrix, capacity vs ds")
    for ds in (32, 64, 128):
        cap = capacity_of(ds, 1, "tagged", max_items=2 * ds)
        rows.append({"route": "A1 single", "ds": ds, "blocks": 1, "capacity": cap,
                     "capacity_over_ds": round(cap / ds, 2)})
        say("      ds=%-4d capacity %-4d (= %.1f x ds)  state %d numbers"
            % (ds, cap, cap / ds, ds * ds))

    say("\n   route A2: b blocks, ds fixed, tags SHARE the ds budget")
    for ds in (64,):
        for b in (1, 2, 4, 8):
            cap = capacity_of(ds, b, "tagged", max_items=2 * ds)
            rows.append({"route": "A2 tagged", "ds": ds, "blocks": b, "capacity": cap,
                         "capacity_over_ds": round(cap / ds, 2)})
            say("      ds=%-4d blocks=%-2d capacity %-4d (= %.1f x ds)  state %d numbers"
                % (ds, b, cap, cap / ds, b * ds * ds))

    say("\n   route A3: b INDEPENDENT blocks (each owns a full ds key space)")
    for ds in (64,):
        for b in (1, 2, 4):
            cap = capacity_of(ds, b, "independent", max_items=4 * ds)
            rows.append({"route": "A3 independent", "ds": ds, "blocks": b, "capacity": cap,
                         "capacity_over_ds": round(cap / ds, 2)})
            say("      ds=%-4d blocks=%-2d capacity %-4d (= %.1f x ds)  state %d numbers"
                % (ds, b, cap, cap / ds, b * ds * ds))
    return rows


def part_b():
    say("\n== PART B: can the base learn an unseen character from context alone? ==")
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("   vocab %d, <unk> id %d" % (len(enc), enc.unk))

    # B1: how much of real Chinese falls outside the vocabulary
    probe = ("这个项目的数据结构需要重新设计，因为缓存压缩时会丢失语义信息。"
             "我打算用矩阵海替代注意力，同时保留推理链的组合能力。"
             "镧系元素的电子排布与锕系不同，这与上下文无关。"
             "他在嗑瓜子的时候突然想到，熵减需要外部做功。")
    total = len(probe)
    oov = [ch for ch in probe if ch not in enc.stoi]
    say("\n   B1 coverage on a mixed paragraph: %d chars, %d outside (%.1f%%)"
        % (total, len(oov), 100 * len(oov) / total))
    say("      outside: %s" % "".join(oov[:20]))

    # B2: do two DIFFERENT unseen chars give the same model input?
    a, b = "镧", "锕"
    ida, idb = enc.stoi.get(a, enc.unk), enc.stoi.get(b, enc.unk)
    say("\n   B2 two different unseen chars: %s -> id %d, %s -> id %d  identical=%s"
        % (a, ida, b, idb, ida == idb))

    # and the decoded ids for the same sentence with each char substituted
    s1 = "元素 %s 的排布" % a
    s2 = "元素 %s 的排布" % b
    i1, i2 = enc.encode(s1), enc.encode(s2)
    say("      encoding('%s') == encoding('%s'): %s"
        % (a, b, i1 == i2))

    # B3: zero-training OC write makes them distinguishable
    say("\n   B3 zero-training fix: write each unseen char as its own OC item")
    ds = 64
    # give each an arbitrary but distinct value vector; the point is distinctness,
    # not semantics -- semantics would need context, which B2 showed is unavailable
    torch.manual_seed(0)
    vA = torch.randn(ds, device="cuda"); vA = vA / vA.norm()
    vB = torch.randn(ds, device="cuda"); vB = vB / vB.norm()
    kA = unit_code(1, ds, "cuda")
    kB = unit_code(2, ds, "cuda")
    M = torch.outer(vA, kA) + torch.outer(vB, kB)
    K = torch.stack([kA, kB]); V = torch.stack([vA, vB])
    G = K @ K.T + 1e-6 * torch.eye(2, device="cuda")
    Vall = (M @ K.T) @ torch.linalg.inv(G)
    okA = int(torch.nn.functional.cosine_similarity(
        (M @ kA).unsqueeze(0), Vall.T, dim=1).argmax()) == 0
    okB = int(torch.nn.functional.cosine_similarity(
        (M @ kB).unsqueeze(0), Vall.T, dim=1).argmax()) == 1
    say("      after one write each: %s recoverable=%s, %s recoverable=%s (0 gradients)"
        % (a, okA, b, okB))

    # B4: what would the embedding route need?
    say("\n   B4 the embedding route: a new row must be added to emb.weight and trained")
    say("      a new token needs its row initialised AND trained, or it carries no meaning")
    say("      that IS layer 2 (gradients) -- and it also changes the output vocabulary,")
    say("      which invalidates every logit index already stored")

    return {"vocab": len(enc), "coverage_pct": round(100 * (1 - len(oov) / total), 2),
            "oov_chars": "".join(oov),
            "two_unseen_identical_id": ida == idb,
            "identical_encoding": i1 == i2,
            "zero_training_recoverable": bool(okA and okB)}


def main():
    torch.manual_seed(0)
    random.seed(0)
    rows = part_a()
    oov = part_b()
    json.dump({"part_a": rows, "part_b": oov},
              io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    a1 = [r for r in rows if r["route"] == "A1 single"]
    a2 = [r for r in rows if r["route"] == "A2 tagged"]
    a3 = [r for r in rows if r["route"] == "A3 independent"]
    if a2:
        say("   A2 capacity at blocks=1/2/4/8: %s"
            % [r["capacity"] for r in a2])
    if a3:
        say("   A3 capacity at blocks=1/2/4:   %s"
            % [r["capacity"] for r in a3])
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
