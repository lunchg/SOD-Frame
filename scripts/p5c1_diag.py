"""P5c1 diagnostics: S8 slot cosine, cross-sample cosine, H(E), and slot-QKV parameter cosines."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
KMAX = 8


def slot_cos(S):
    v = S[0].float()
    v = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
    C = v @ v.T
    n = C.shape[0]
    off = [float(C[i, j]) for i in range(n) for j in range(i + 1, n)]
    return sum(off) / len(off)


def cross_cos(mats):
    M = torch.stack([m.reshape(-1) for m in mats]).float()
    M = M / (M.norm(dim=-1, keepdim=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    off = [float(C[i, j]) for i in range(n) for j in range(i + 1, n)]
    return sum(off) / len(off)


def param_cos(w):
    M = w.detach().float().reshape(w.shape[0], -1)
    M = M / (M.norm(dim=-1, keepdim=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    off = [C[i, j] for i in range(n) for j in range(i + 1, n)]
    return float(torch.stack(off).mean()), C.cpu().numpy()


def main():
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=KMAX, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5c1.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode=cfg.get("write_mode", "token_soft"),
                  update_mode=cfg.get("update_mode", "p5c1"),
                  use_rmsnorm=cfg.get("use_rmsnorm", True))
    sq.set_rot(False)
    sq.sea.eval()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    items = [json.loads(x) for x in open(os.path.join(DATA, "test.jsonl"), encoding="utf-8")]
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(items), generator=g).tolist()
    sel, seen = [], {2: 0, 3: 0, 4: 0}
    for i in perm:
        it = items[i]
        cap = 16 if it["steps"] == 4 else 17
        if seen[it["steps"]] < cap:
            seen[it["steps"]] += 1
            sel.append(it)

    slot8, cross8, slot_by_k, cross_by_k, H_by_k = [], [], {k: [] for k in range(1, 9)}, {k: [] for k in range(0, 9)}, {k: [] for k in range(1, 9)}
    states_all = {k: [] for k in range(0, KMAX + 1)}
    with torch.no_grad():
        for it in sel:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device="cuda")
            sq.disable_sea(); sq.capture_hidden = True
            sq.forward(ids, attention_mask=torch.ones_like(ids))
            H = sq.captured_H
            sq.capture_hidden = False; sq.captured_H = None
            mask = torch.ones(H.shape[:2], dtype=torch.bool, device=H.device)
            S0 = sq.sea.write_state(H.float(), mask)
            S8, Es, states = sq.sea._recur(S0, collect_states=True)
            for k in range(0, KMAX + 1):
                states_all[k].append(states[k][0].float().cpu())
            for k in range(1, KMAX + 1):
                slot_by_k[k].append(slot_cos(states[k]))
                p = Es[k - 1][0].double()
                H_by_k[k].append(float((-(p.clamp_min(1e-30).log() * p).sum(-1)).mean()))
    for k in range(0, KMAX + 1):
        cross_by_k[k] = cross_cos(states_all[k])

    wq_mean, wq_mat = param_cos(sq.sea.wq_slot)
    wk_mean, wk_mat = param_cos(sq.sea.wk_slot)
    wv_mean, wv_mat = param_cos(sq.sea.wv_slot)
    np.save(os.path.join(RUNS, "p5c1_wq_cos_matrix.npy"), wq_mat)
    np.save(os.path.join(RUNS, "p5c1_wk_cos_matrix.npy"), wk_mat)
    np.save(os.path.join(RUNS, "p5c1_wv_cos_matrix.npy"), wv_mat)

    rep = {
        "generated": "2026-11-29 (Asia/Shanghai) P5c1",
        "n": len(sel), "kmax": KMAX,
        "slot_cos_by_k": {str(k): round(sum(slot_by_k[k]) / len(slot_by_k[k]), 6) for k in slot_by_k},
        "cross_cos_by_k": {str(k): round(cross_by_k[k], 6) for k in range(0, KMAX + 1)},
        "H_E_by_k": {str(k): round(sum(H_by_k[k]) / len(H_by_k[k]), 6) for k in H_by_k},
        "slot_cos_S8": round(sum(slot_by_k[8]) / len(slot_by_k[8]), 6),
        "wq_cos_mean": wq_mean, "wk_cos_mean": wk_mean, "wv_cos_mean": wv_mean,
        "wq_cos_matrix": wq_mat.tolist(),
        "wk_cos_matrix": wk_mat.tolist(),
        "wv_cos_matrix": wv_mat.tolist(),
    }
    json.dump(rep, open(os.path.join(RUNS, "p5c1_diag.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps({k: rep[k] for k in ("slot_cos_S8", "wq_cos_mean", "wk_cos_mean",
                                          "wv_cos_mean", "slot_cos_by_k", "cross_cos_by_k")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
