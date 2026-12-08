"""P5a: forward-only diagnosis of three write-interface fixes (no training, no loop/rot change).

For each write_mode (legacy baseline + 3 schemes), on 50 test samples (2/3/4 balanced):
  - cross-sample cosine of S0, slot-slot cosine of S0
  - K=1..8 trajectory: relative change, slot cosine, H(E)
  - cross-sample effective rank (centered SVD) and 5-fold ridge linear probes
    (task type, step count) as an anti-"fake isotropy" guard.
"""
from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
KMAX = 8


def cross_cos(mats):
    M = torch.stack([m.reshape(-1) for m in mats]).float()
    M = M / (M.norm(dim=-1, keepdim=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    off = [float(C[i, j]) for i in range(n) for j in range(i + 1, n)]
    return sum(off) / len(off)


def slot_cos(S):
    v = S[0].float()
    v = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
    C = v @ v.T
    n = C.shape[0]
    off = [float(C[i, j]) for i in range(n) for j in range(i + 1, n)]
    return sum(off) / len(off)


def erank(mats):
    M = torch.stack([m.reshape(-1) for m in mats]).float()
    M = M - M.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(M)
    p = (s ** 2) / (s ** 2).sum()
    p = p[p > 0]
    ent = float(-(p * p.log()).sum())
    return {"effective_rank": round(torch.exp(torch.tensor(ent)).item(), 3),
            "participation_ratio": round(float((s.sum() ** 2) / (s ** 2).sum()), 3),
            "top_sv_share": round(float(s[0] ** 2 / (s ** 2).sum()), 4)}


def ridge_probe(X, y, folds=5, lam=10.0, seed=0):
    """X [n,d] float, y [n] ints. Returns 5-fold CV accuracy."""
    n = X.shape[0]
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(n, generator=g)
    Xs = X - X.mean(0, keepdim=True)
    scale = Xs.std(0, keepdim=True).clamp_min(1e-6)
    Xs = Xs / scale
    Xs = torch.cat([Xs, torch.ones(n, 1)], dim=1)
    classes = sorted(set(int(v) for v in y))
    Y = torch.zeros(n, len(classes))
    for i, v in enumerate(y):
        Y[i, classes.index(int(v))] = 1.0
    correct = 0
    for f in range(folds):
        va = idx[f::folds]
        tr = torch.tensor([i for i in idx.tolist() if i not in set(va.tolist())])
        Xtr, Ytr = Xs[tr], Y[tr]
        d = Xtr.shape[1]
        W = torch.linalg.solve(Xtr.T @ Xtr + lam * torch.eye(d), Xtr.T @ Ytr)
        pred = (Xs[va] @ W).argmax(dim=1)
        truth = Y[va].argmax(dim=1)
        correct += int((pred == truth).sum())
    return round(correct / n, 4)


def main():
    torch.manual_seed(0)
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", insert_layer=12, K=KMAX,
                 local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p2b.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    sq.sea.eval()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    items = [json.loads(x) for x in open(os.path.join(DATA, "test.jsonl"), encoding="utf-8")]
    rng = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(items), generator=rng).tolist()
    sel, seen = [], {2: 0, 3: 0, 4: 0}
    for i in perm:
        it = items[i]
        cap = 16 if it["steps"] == 4 else 17
        if seen[it["steps"]] < cap:
            seen[it["steps"]] += 1
            sel.append(it)

    # capture H once
    Hs = []
    for it in sel:
        text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                       tokenize=False, add_generation_prompt=True)
        ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device="cuda")
        sq.disable_sea(); sq.capture_hidden = True
        with torch.no_grad():
            sq.forward(ids, attention_mask=torch.ones_like(ids))
            Hs.append(sq.captured_H)
        sq.capture_hidden = False; sq.captured_H = None

    results = {}
    for mode in ("legacy", "input_init", "multi_query", "token_soft"):
        sq.sea.write_mode = mode
        sq.sea.K = KMAX
        S0s, S8s = [], []
        traj = {k: {"rel": [], "slot": [], "H": []} for k in range(1, KMAX + 1)}
        slot0 = []
        with torch.no_grad():
            for H in Hs:
                mask = torch.ones(H.shape[:2], dtype=torch.bool, device=H.device)
                S0 = sq.sea.write_state(H.float(), mask)
                S0s.append(S0[0].float().cpu())
                slot0.append(slot_cos(S0))
                S8, Es, states = sq.sea._recur(S0, collect_states=True)
                S8s.append(S8[0].float().cpu())
                for k in range(1, KMAX + 1):
                    prev, cur = states[k - 1], states[k]
                    traj[k]["rel"].append(float((cur - prev).norm() / (prev.norm() + 1e-8)))
                    traj[k]["slot"].append(slot_cos(cur))
                    p = Es[k - 1][0].double()
                    traj[k]["H"].append(float((-(p.clamp_min(1e-30).log() * p).sum(-1)).mean()))
        X = torch.stack([m.reshape(-1) for m in S0s])
        task_y = torch.tensor([{"arith": 0, "state": 1, "list": 2}[it["task"]] for it in sel])
        step_y = torch.tensor([it["steps"] for it in sel])
        # parity of the final number: a weak but task-relevant signal that does not
        # trivially leak from prompt length/task format
        parity = []
        for it in sel:
            nums = [int(x) for x in __import__("re").findall(r"-?\d+", it["answer"])]
            parity.append(nums[-1] % 2 if nums else 0)
        parity_y = torch.tensor(parity)
        results[mode] = {
            "cross_sample_cos_S0": round(cross_cos(S0s), 6),
            "slot_cos_S0": round(sum(slot0) / len(slot0), 6),
            "slot_cos_S8": round(sum(slot_cos(torch.stack([m]).to("cuda")) for m in S8s) / len(S8s), 6),
            "S0_norm_mean": round(float(torch.stack([m.norm() for m in S0s]).mean()), 3),
            "effective_rank": erank(S0s),
            "probe_task_acc": ridge_probe(X, task_y),
            "probe_steps_acc": ridge_probe(X, step_y),
            "probe_parity_acc": ridge_probe(X, parity_y),
            "probe_chance": {"task": 1 / 3, "steps": 1 / 3, "parity": 0.5},
            "probe_note": ("task probe is confounded by prompt length/format and saturates at 1.0; "
                           "parity probe is the admission signal"),
            "trajectory": {str(k): {
                "rel_change": round(sum(traj[k]["rel"]) / len(traj[k]["rel"]), 6),
                "slot_cos": round(sum(traj[k]["slot"]) / len(traj[k]["slot"]), 6),
                "H_E": round(sum(traj[k]["H"]) / len(traj[k]["H"]), 6),
            } for k in range(1, KMAX + 1)},
        }
        print("done", mode, results[mode]["cross_sample_cos_S0"],
              results[mode]["slot_cos_S0"], results[mode]["effective_rank"],
              results[mode]["probe_task_acc"], flush=True)

    # admission
    for mode, r in results.items():
        checks = {
            "cross_sample_cos_S0_lt_099": r["cross_sample_cos_S0"] < 0.99,
            "slot_cos_S0_lt_09": r["slot_cos_S0"] < 0.90,
            "rel_change_k3_gt_005": r["trajectory"]["3"]["rel_change"] > 0.05,
            "slot_cos_S8_lt_095": r["slot_cos_S8"] < 0.95,
            "erank_ge_3": r["effective_rank"]["effective_rank"] >= 3.0,
            "probe_parity_ge_060": r["probe_parity_acc"] >= 0.60,
        }
        r["admission"] = {"checks": checks, "pass": all(checks.values()),
                          "n_pass": sum(checks.values())}
        # selection score (documented): parity probe + diversity + trajectory health
        r["score"] = round(0.30 * r["probe_parity_acc"] + 0.15 * r["probe_steps_acc"]
                           + 0.20 * min(r["effective_rank"]["effective_rank"] / 8.0, 1.0)
                           + 0.15 * r["trajectory"]["8"]["rel_change"]
                           + 0.20 * (1.0 - r["slot_cos_S8"]), 4)

    rep = {"generated": "2026-11-29 (Asia/Shanghai) P5a",
           "n": len(sel), "kmax": KMAX,
           "sampling": {"seed": 0, "n_by_step": {str(k): v for k, v in seen.items()}},
           "targets": {"cross_sample_cos_S0": "<0.99", "slot_cos_S0": "<0.90",
                       "rel_change_at_k3": ">0.05", "slot_cos_S8": "<0.95",
                       "guard": "effective_rank>=3 and probe(answer parity)>=0.60"},
           "schemes": results}
    json.dump(rep, open(os.path.join(RUNS, "p5a_write_diagnosis.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({m: {"admission": r["admission"]["pass"],
                          "n_pass": r["admission"]["n_pass"],
                          "score": r["score"],
                          "cross": r["cross_sample_cos_S0"],
                          "slot0": r["slot_cos_S0"],
                          "slot8": r["slot_cos_S8"],
                          "erank": r["effective_rank"]["effective_rank"],
                          "probe_task": r["probe_task_acc"],
                          "rel3": r["trajectory"]["3"]["rel_change"]}
                      for m, r in results.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
