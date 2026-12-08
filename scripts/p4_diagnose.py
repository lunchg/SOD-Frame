"""P4 Part 1: state-trajectory diagnosis with ckpt_p2b (no training, no architecture change).

For 50 test samples (seed 0, ~17 per 2/3/4 steps):
  - run the sea recurrence K=1..8 offline from the same H (layer-12 output),
  - record ||S_{k+1}-S_k||/||S_k||, global cos, per-slot mean cos, H(E_k),
  - read answers from S_1/S_2/S_4/S_8 by re-running the readout with K=k,
  - slot-slot cosine matrices for S_1 and S_8 on 10 samples.
The recurrence is replicated from the block's parameters; the model file is untouched.
"""
from __future__ import annotations

import json
import math
import os
import re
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


def norm(s):
    s = s.strip().lower()
    s = re.sub(r"\s+", "", s)
    return s.rstrip("。.!?；;，,")


def cos(a, b):
    a = a.reshape(-1).float()
    b = b.reshape(-1).float()
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))


def sea_states(sea, H):
    """Replicate SeaBlock.forward for KMAX steps, returning S_k (k=0..KMAX) and E_k."""
    Hf = H.float()
    B, T, _ = Hf.shape
    Kw = sea.wk_w(Hf)
    Vw = sea.wv_w(Hf)
    S = sea.s_init.unsqueeze(0).expand(B, -1, -1).contiguous()
    scores = torch.einsum("bnd,btd->bnt", S, Kw) * sea.scale
    A = torch.softmax(scores, dim=-1)
    S = S + torch.einsum("bnt,btd->bnd", A, Vw)
    states = [S.clone()]
    Es = []
    for _ in range(KMAX):
        Q = sea.wq(S); Kk = sea.wk(S); V = sea.wv(S)
        logits = torch.einsum("bnd,bmd->bnm", Q, Kk) * sea.scale
        E = torch.softmax(logits, dim=-1)
        U = torch.einsum("bnm,bmd->bnd", E, V)
        g = torch.sigmoid(sea.wg(torch.cat([S, U], dim=-1)))
        S = sea.ln(S + g * U + sea.e_id)
        states.append(S.clone())
        Es.append(E)
    return states, Es


def slot_cos_matrix(S):
    v = S[0].float()                                  # [8,128]
    v = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
    return (v @ v.transpose(0, 1)).cpu()


def entropy(E):
    p = E[0].double()
    return float((-(p.clamp_min(1e-30).log() * p).sum(-1)).mean())


def main():
    torch.manual_seed(0)
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", insert_layer=12,
                 n_slots=8, d_slot=128, K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p2b.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    sq.sea.eval()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)

    items = [json.loads(x) for x in open(os.path.join(DATA, "test.jsonl"), encoding="utf-8")]
    by_step = {2: [], 3: [], 4: []}
    rng = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(items), generator=rng).tolist()
    for i in perm:
        it = items[i]
        cap = 16 if it["steps"] == 4 else 17
        if len(by_step[it["steps"]]) < cap:
            by_step[it["steps"]].append(it)
    sample = [x for s in (2, 3, 4) for x in by_step[s]]

    rows = []
    for it in sample:
        msgs = [{"role": "user", "content": it["prompt"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
        sq.disable_sea()
        sq.capture_hidden = True
        with torch.no_grad():
            sq.forward(ids, attention_mask=torch.ones_like(ids))
            H = sq.captured_H
        sq.capture_hidden = False
        sq.captured_H = None
        states, Es = sea_states(sq.sea, H)

        steps = []
        for k in range(1, KMAX + 1):
            prev, cur = states[k - 1], states[k]
            rel = float((cur - prev).norm() / (prev.norm() + 1e-8))
            cg = cos(cur, prev)
            cs = sum(cos(cur[0, i], prev[0, i]) for i in range(8)) / 8
            steps.append({"k": k, "rel_change": rel, "cos_global": cg,
                          "cos_slot_mean": cs, "H_E": entropy(Es[k - 1])})
        m1 = slot_cos_matrix(states[1]).tolist()
        m8 = slot_cos_matrix(states[8]).tolist()
        rows.append({"id": it["id"], "task": it["task"], "steps_task": it["steps"],
                     "gold": it["answer"], "shape": list(states[1].shape),
                     "per_step": steps, "slot_cos_S1": m1, "slot_cos_S8": m8})

        # readout accuracy from S_k (re-run readout with K=k)
        for k in (1, 2, 4, 8):
            sq.sea.K = k
            sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
            with torch.no_grad():
                gen = sq.generate_greedy(ids, max_new_tokens=24,
                                         eos_id=tok.eos_token_id, use_sea=True)
            sq.disable_sea()
            pred = tok.decode(gen[0], skip_special_tokens=True)
            rows[-1].setdefault("readout", {})["S%d" % k] = {
                "pred": pred, "ok": norm(pred) == norm(it["answer"])}
        sq.sea.K = 4
        print("done", it["id"], flush=True)

    # aggregate
    def agg(rows_, key):
        out = {}
        for st in (2, 3, 4):
            sel = [r for r in rows_ if r["steps_task"] == st]
            out[str(st)] = round(sum(r[key] for r in sel) / len(sel), 6) if sel else None
        return out

    summary = {"n": len(rows), "by_steps": {}}
    for st in (2, 3, 4):
        sel = [r for r in rows if r["steps_task"] == st]
        entry = {"n": len(sel), "per_k": {}}
        for k in range(1, KMAX + 1):
            entry["per_k"][str(k)] = {
                "rel_change": round(sum(r["per_step"][k - 1]["rel_change"] for r in sel) / len(sel), 6),
                "cos_global": round(sum(r["per_step"][k - 1]["cos_global"] for r in sel) / len(sel), 6),
                "cos_slot_mean": round(sum(r["per_step"][k - 1]["cos_slot_mean"] for r in sel) / len(sel), 6),
                "H_E": round(sum(r["per_step"][k - 1]["H_E"] for r in sel) / len(sel), 6),
            }
        for k in (1, 2, 4, 8):
            correct = sum(1 for r in sel if r["readout"]["S%d" % k]["ok"])
            entry["readout_acc_S%d" % k] = {"correct": correct, "n": len(sel),
                                             "acc": correct / len(sel)}
        summary["by_steps"][str(st)] = entry

    # flags
    flags = {"early_frozen": [], "persistent": [], "neither": []}
    for r in rows:
        post = [s for s in r["per_step"] if s["k"] >= 2]
        frozen = all(s["rel_change"] < 0.05 and s["cos_global"] > 0.99 for s in post)
        persistent = (sum(s["rel_change"] for s in post) / len(post)) > 0.10
        if frozen:
            flags["early_frozen"].append(r["id"])
        elif persistent:
            flags["persistent"].append(r["id"])
        else:
            flags["neither"].append(r["id"])

    # slot-collapse counts at S8
    collapse = []
    for r in rows:
        m = r["slot_cos_S8"]
        off = [m[i][j] for i in range(8) for j in range(8) if i != j]
        collapse.append({"id": r["id"], "min_offdiag": min(off),
                         "mean_offdiag": sum(off) / len(off),
                         "all_offdiag_gt_095": all(x > 0.95 for x in off)})

    rep = {"generated": "2026-11-29 (Asia/Shanghai) P4-Part1",
           "checkpoint": "ckpt_p2b.pt", "kmax": KMAX,
           "sampling": {"seed": 0, "per_step_target": 17,
                        "n_by_step": {str(k): len(v) for k, v in by_step.items()}},
           "summary": summary, "flags": {k: {"count": len(v), "ids": v} for k, v in flags.items()},
           "slot_collapse_S8": {
               "n_all_offdiag_gt_095": sum(1 for c in collapse if c["all_offdiag_gt_095"]),
               "mean_min_offdiag": round(sum(c["min_offdiag"] for c in collapse) / len(collapse), 6),
               "mean_mean_offdiag": round(sum(c["mean_offdiag"] for c in collapse) / len(collapse), 6),
           },
           "rows": rows}
    json.dump(rep, open(os.path.join(RUNS, "p4_diagnosis.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps({"summary": summary, "flags": rep["flags"],
                      "slot_collapse": rep["slot_collapse_S8"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
