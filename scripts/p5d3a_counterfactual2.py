"""P5d3a counterfactual 2: cross-label shuffle of S_K (inference only, ckpt_p5c1).

Protocol (fixed):
  1. Precompute S_K for all 300 dev items (K=4).
  2. For each i, pick j uniformly from items with label_j != label_i (label =
     last digit of the answer; fixed seed 0), replace S_K_i by S_K_j, keep H_i.
  3. Verify every pair (i,j) has label_i != label_j; report skipped count.
  4. Generate 24 tokens with the original readout and the injected S_K_j.

Output: runs/p5d3a_counterfactual_2.json
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
MAX_NEW = 24


def norm(s):
    s = s.strip().lower()
    s = re.sub(r"\s+", "", s)
    return s.rstrip("。.!?；;，,")


def last_digit(ans):
    nums = [int(x) for x in re.findall(r"-?\d+", ans)]
    return (nums[-1] % 10) if nums else 0


def bootstrap_paired(ok_a, ok_b, n_boot=10000, seed=0):
    a, b = np.asarray(ok_a, float), np.asarray(ok_b, float)
    d = a - b
    rng = np.random.RandomState(seed)
    bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"diff": float(d.mean()),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = [json.loads(x) for x in open(os.path.join(DATA, "dev.jsonl"), encoding="utf-8")]

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5c1.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode=cfg.get("write_mode", "token_soft"),
                  update_mode=cfg.get("update_mode", "p5c1"),
                  use_rmsnorm=cfg.get("use_rmsnorm", True))
    sq.sea.qk_norm = bool(cfg.get("qk_norm", False))
    sq.sea.use_s0_norm = bool(cfg.get("use_s0_norm", False))
    sq.sea.eval()

    # ---- 1. precompute S_K for all dev items ----
    print("precomputing S_K for %d items ..." % len(dev), flush=True)
    S_list, ids_list, pm_list = [], [], []
    with torch.no_grad():
        for it in dev:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)],
                               device=sq.device)
            sq.disable_sea()
            sq.capture_hidden = True
            sq.forward(ids, attention_mask=torch.ones_like(ids))
            H = sq.captured_H
            sq.capture_hidden = False
            sq.captured_H = None
            Hf = H.float()
            pm = torch.ones(Hf.shape[:2], dtype=torch.bool, device=Hf.device)
            S0 = sq.sea.write_state(Hf, pm)
            S, _ = sq.sea._recur(S0)
            S_list.append(S.detach().clone())
            ids_list.append(ids)
            pm_list.append(pm)

    labels = np.array([last_digit(it["answer"]) for it in dev])
    labels_full = [it["answer"] for it in dev]
    n = len(dev)
    rng = np.random.RandomState(0)
    perm = np.zeros(n, dtype=int)
    skipped = []
    for i in range(n):
        cand = np.where(labels != labels[i])[0]
        if len(cand) == 0:
            skipped.append(i)
            perm[i] = -1
            continue
        perm[i] = int(rng.choice(cand))
    valid = perm >= 0
    label_ok = int((labels[perm[valid]] != labels[valid]).sum())
    full_ok = int(sum(labels_full[perm[i]] != labels_full[i] for i in np.where(valid)[0]))
    print("shuffle check: %d/%d pairs have different last-digit labels, %d/%d different full answers, "
          "skipped=%d" % (label_ok, int(valid.sum()), full_ok, int(valid.sum()),
                          len(skipped)), flush=True)
    assert label_ok == int(valid.sum()), "shuffle produced same-label pairs"

    # ---- 2. evaluate with S_K_j ----
    print("evaluating with shuffled S_K ...", flush=True)
    rows, ratio = [], []
    for i in range(n):
        ids = ids_list[i]
        sq.inject_S = S_list[perm[i]] if perm[i] >= 0 else None
        sq.enable_sea(pm_list[i])
        torch.cuda.synchronize()
        gen = sq.generate_greedy(ids, max_new_tokens=MAX_NEW, eos_id=tok.eos_token_id,
                                 use_sea=True)
        torch.cuda.synchronize()
        sq.disable_sea()
        sq.inject_S = None
        if sq.last_inject_ratio is not None:
            ratio.append(float(sq.last_inject_ratio))
        pred = tok.decode(gen[0], skip_special_tokens=True)
        it = dev[i]
        rows.append({"id": it["id"], "steps": int(it["steps"]), "task": it["task"],
                     "gold": it["answer"], "raw": pred, "shuffle_src": int(perm[i]),
                     "label_i": int(labels[i]), "label_j": int(labels[perm[i]])
                     if perm[i] >= 0 else None,
                     "ok": bool(norm(pred) == norm(it["answer"]))})
    by_steps = {}
    for r in rows:
        by_steps.setdefault(r["steps"], [0, 0])
        by_steps[r["steps"]][0] += int(r["ok"])
        by_steps[r["steps"]][1] += 1
    acc = sum(r["ok"] for r in rows) / len(rows)

    # baseline from counterfactual 1 (same process/settings)
    base = None
    p1 = os.path.join(RUNS, "p5d3a_counterfactual_1_a.json")
    if os.path.exists(p1):
        b = json.load(open(p1, encoding="utf-8"))["baseline"]
        base = b
    out = {
        "counterfactual": "2", "description": "S_K 跨标签 shuffle（H_i 不变，S_K 换成异标签样本的 S_K）",
        "checkpoint": "ckpt_p5c1.pt", "n": n, "max_new_tokens": MAX_NEW,
        "shuffle": {"label": "answer last digit (10 classes)", "seed": 0,
                    "pairs_checked": int(valid.sum()),
                    "pairs_different_label": label_ok,
                    "pairs_different_full_answer": full_ok,
                    "skipped": len(skipped), "skipped_ids": skipped,
                    "perm": [int(x) for x in perm]},
        "result": {"accuracy": acc,
                   "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                                for k, v in sorted(by_steps.items())},
                   "inject_ratio_mean": round(float(np.mean(ratio)), 5) if ratio else None},
        "samples": rows,
        "baseline": {k: v for k, v in (base or {}).items() if k != "samples"} or None,
    }
    if base and base.get("samples"):
        out["vs_baseline"] = bootstrap_paired([int(r["ok"]) for r in rows],
                                              [int(x["ok"]) for x in base["samples"]])
    json.dump(out, open(os.path.join(RUNS, "p5d3a_counterfactual_2.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print("shuffled S_K acc %.4f (baseline %s)"
          % (acc, base["accuracy"] if base else "?"), flush=True)


if __name__ == "__main__":
    main()
