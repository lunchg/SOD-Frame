"""Addendum: cross-sample state similarity for Part 1 (input dependence of S_k)."""
import json
import os
import sys

import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402
from p4_diagnose import sea_states  # noqa: E402  (same replication, no model change)

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")


def main():
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", local_files_only=True)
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
    S = {k: [] for k in (0, 1, 2, 4, 8)}
    for it in sel:
        msgs = [{"role": "user", "content": it["prompt"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok.encode(text, add_special_tokens=False)
        ids = torch.tensor([ids], device="cuda")
        sq.disable_sea(); sq.capture_hidden = True
        with torch.no_grad():
            sq.forward(ids, attention_mask=torch.ones_like(ids))
            H = sq.captured_H
        sq.capture_hidden = False; sq.captured_H = None
        states, _ = sea_states(sq.sea, H)
        for k in S:
            S[k].append(states[k][0].reshape(-1).float().cpu())
    out = {}
    for k, lst in S.items():
        M = torch.stack(lst)
        M = M / (M.norm(dim=-1, keepdim=True) + 1e-12)
        C = M @ M.transpose(0, 1)
        n = C.shape[0]
        off = [float(C[i, j]) for i in range(n) for j in range(i + 1, n)]
        out["S%d" % k] = {"mean_pairwise_cos_cross_sample": round(sum(off) / len(off), 6),
                          "min_pairwise_cos": round(min(off), 6),
                          "max_pairwise_cos": round(max(off), 6),
                          "norm_mean": round(float(torch.stack(lst).norm(dim=-1).mean()), 4)}
    path = os.path.join(RUNS, "p4_diagnosis.json")
    d = json.load(open(path, encoding="utf-8"))
    d["cross_sample"] = out
    json.dump(d, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
