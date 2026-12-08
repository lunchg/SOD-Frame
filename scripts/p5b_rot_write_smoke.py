"""P5b: token_soft write + 2D rotation (A/B) forward smoke. No training, no accuracy eval.

Trajectory K=1..8 with cross-sample cosine per step (does rotation pull the state back to
the attractor?), slot cosine, H(E); init equivalence at lambda=0; norm preservation.
"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402
from seacot.rot_block import rotate_planes  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
KMAX = 8


def cross_cos_list(mats):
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
    return round(float(torch.exp(-(p * p.log()).sum())), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = ap.parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    torch.manual_seed(0)
    sq = SeaQwen(SNAP, dtype=dtype, device="cuda", insert_layer=12, K=KMAX,
                 local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p2b.pt"), map_location="cuda")
    sq.sea.load_state_dict(ck["sea"], strict=False)
    sq.sea.eval()
    sq.sea.write_mode = "token_soft"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    rep = {"generated": "2026-11-29 (Asia/Shanghai) P5b", "dtype": args.dtype,
           "write_mode": "token_soft", "kmax": KMAX}

    # init equivalence at lambda=0
    base_text = tok.apply_chat_template([{"role": "user", "content": "3 加 4 等于多少？"}],
                                        tokenize=False, add_generation_prompt=True)
    ids = torch.tensor([tok.encode(base_text, add_special_tokens=False)], device="cuda")
    pm = torch.ones_like(ids, dtype=torch.bool)
    sq.set_rot(False)
    sq.enable_sea(pm)
    with torch.no_grad():
        base = sq.forward(ids, attention_mask=torch.ones_like(ids)).logits.clone()
    eq = {}
    for variant in ("A", "B"):
        sq.set_rot(True, variant)
        sq.sea.rot.lambda_rot.data.zero_()
        sq.sea.rot.w_theta.weight.data.zero_()
        with torch.no_grad():
            out = sq.forward(ids, attention_mask=torch.ones_like(ids)).logits.clone()
        eq[variant] = {"max_abs_diff": float((base.float() - out.float()).abs().max()),
                       "exact": bool(torch.equal(base, out))}
    rep["init_equivalence"] = {"lambda_rot": 0.0, **eq,
                                "pass": all(v["max_abs_diff"] == 0.0 for v in eq.values())}

    # norm preservation
    x = torch.randn(8, 128, device="cuda", dtype=torch.float32)
    theta = (torch.rand(8, 64, device="cuda", dtype=torch.float32) - 0.5) * 2.0
    y = rotate_planes(x, theta)
    nx = x.reshape(8, 64, 2); ny = y.reshape(8, 64, 2)
    norm_err = float((((nx ** 2).sum(-1)).sqrt() - ((ny ** 2).sum(-1)).sqrt()).abs().max())
    rep["norm_preservation"] = {"max_err": norm_err, "pass": norm_err < 1e-5}

    # collect H for 50 samples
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
    Hs = []
    for it in sel:
        text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                       tokenize=False, add_generation_prompt=True)
        t = torch.tensor([tok.encode(text, add_special_tokens=False)], device="cuda")
        sq.disable_sea(); sq.capture_hidden = True
        with torch.no_grad():
            sq.forward(t, attention_mask=torch.ones_like(t))
            Hs.append(sq.captured_H)
        sq.capture_hidden = False; sq.captured_H = None

    variants = {"no_rot": None, "variantA": "A", "variantB": "B"}
    out = {}
    with torch.no_grad():
        for name, variant in variants.items():
            if variant is None:
                sq.set_rot(False)
            else:
                sq.set_rot(True, variant)
                sq.sea.rot.lambda_rot.fill_(1.0)
                torch.nn.init.normal_(sq.sea.rot.w_theta.weight, std=0.01)
            S0s = []
            states_all = {k: [] for k in range(0, KMAX + 1)}
            rel = {k: [] for k in range(1, KMAX + 1)}
            slot = {k: [] for k in range(1, KMAX + 1)}
            Hent = {k: [] for k in range(1, KMAX + 1)}
            for H in Hs:
                mask = torch.ones(H.shape[:2], dtype=torch.bool, device=H.device)
                S0 = sq.sea.write_state(H.float(), mask)
                S0s.append(S0[0].float().cpu())
                Sk, Es, states = sq.sea._recur(S0, collect_states=True)
                for k in range(0, KMAX + 1):
                    states_all[k].append(states[k][0].float().cpu())
                for k in range(1, KMAX + 1):
                    prev, cur = states[k - 1], states[k]
                    rel[k].append(float((cur - prev).norm() / (prev.norm() + 1e-8)))
                    slot[k].append(slot_cos(cur))
                    p = Es[k - 1][0].double()
                    Hent[k].append(float((-(p.clamp_min(1e-30).log() * p).sum(-1)).mean()))
            out[name] = {
                "cross_cos_by_k": {str(k): round(cross_cos_list(states_all[k]), 6)
                                   for k in range(0, KMAX + 1)},
                "rel_change": {str(k): round(sum(rel[k]) / len(rel[k]), 6) for k in rel},
                "slot_cos": {str(k): round(sum(slot[k]) / len(slot[k]), 6) for k in slot},
                "H_E": {str(k): round(sum(Hent[k]) / len(Hent[k]), 6) for k in Hent},
                "slot_cos_S8": round(sum(slot[8]) / len(slot[8]), 6),
                "erank_S8": erank(states_all[8]),
            }
            # frozen after K=3? all rel changes k=4..8 < 5%
            out[name]["frozen_after_k3"] = all(out[name]["rel_change"][str(k)] < 0.05
                                               for k in range(4, 9))
            out[name]["pass"] = (not out[name]["frozen_after_k3"]
                                 and out[name]["slot_cos_S8"] < 0.95)
            print(name, out[name]["frozen_after_k3"], out[name]["slot_cos_S8"], flush=True)
    rep["variants"] = out
    json.dump(rep, open(os.path.join(RUNS, "p5b_rot_write_smoke_%s.json" % args.dtype), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: {"frozen": v["frozen_after_k3"], "slot8": v["slot_cos_S8"],
                          "erank8": v["erank_S8"], "cross8": v["cross_cos_by_k"]["8"]}
                      for k, v in out.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
