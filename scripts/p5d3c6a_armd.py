"""P5d3c6a supplementary arm D (beyond the spec): freeze the readout VALUES to the train-set
mean state, keeping S_pool (query) from the true sample.

Motivation: arms A/B/C were all flat (<1pp) while CF2 (shuffling S_K wholesale) costs 3.8pp,
so the state must enter through R_ctx = A_r @ wv_r(S_K) — the only channel none of A/B/C
touches. This arm tests exactly that channel.

Outputs: runs/p5d3c6a_armD.json, runs/p5d3c6a_spool_state_mean.pt, appends a section to
runs/p5d3c6a_diag.md and merges arm D into p5d3c6a_diag.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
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
MAX_NEW = 24


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def norm(s):
    s = re.sub(r"\s+", "", s.strip().lower())
    return s.rstrip("。.!?；;，,")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dev", type=int, default=300)
    ap.add_argument("--n-train", type=int, default=200)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = load_jsonl(os.path.join(DATA, "dev.jsonl"))[:args.n_dev]
    train = load_jsonl(os.path.join(DATA, "train.jsonl"))[:args.n_train]
    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3c5.pt"), map_location="cuda",
                    weights_only=False)
    sq.sea.enable_state_readout(len(tok))
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sea = sq.sea
    sea.qk_norm = True
    sea.use_s0_norm = True
    sea.readout_token = False
    sea.readout_mix = True
    sea.readout_stateq = False
    sea.readout_normR = bool(cfg.get("readout_normR", True))
    sea.r_center = bool(cfg.get("r_center", True))
    sea.use_state_readout = True
    sea.state_inject = True
    sea.ar_temp_learnable = True
    sea.beta_override = None
    sea.spool_override = None
    sea.v_state_override = None
    sea.eval()
    sea.h_calib = 1.0
    sea.h_dropout_p = 0.0

    # train-set mean S_K
    states = []
    with torch.no_grad():
        for it in train:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
            sq.disable_sea()
            sq.capture_hidden = True
            sq.forward(ids, attention_mask=torch.ones_like(ids))
            Hf = sq.captured_H.float()
            sq.captured_H = None
            sq.capture_hidden = False
            pm = torch.ones(Hf.shape[:2], dtype=torch.bool, device=Hf.device)
            S0 = sea.write_state(Hf, pm)
            S, _ = sea._recur(S0)
            states.append(S[0].float().cpu())
    m_state = torch.stack(states).mean(dim=0).unsqueeze(0)          # [1,N,ds]
    torch.save(m_state, os.path.join(RUNS, "p5d3c6a_spool_state_mean.pt"))
    print("mean S_K: ||m||=%.3f (typical %.3f)"
          % (float(m_state.norm()),
             float(np.mean([float(s.norm()) for s in states]))), flush=True)

    items = []
    with torch.no_grad():
        for it in dev:
            text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
            items.append({"it": it, "ids": ids})

    def run(vfreeze: bool):
        sea.v_state_override = m_state.to(sq.device) if vfreeze else None
        ok, rows = 0, []
        for rec in items:
            ids = rec["ids"]
            sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
            gen = sq.generate_greedy(ids, max_new_tokens=MAX_NEW, eos_id=tok.eos_token_id,
                                     use_sea=True)
            sq.disable_sea()
            pred = tok.decode(gen[0], skip_special_tokens=True)
            good = bool(norm(pred) == norm(rec["it"]["answer"]))
            ok += int(good)
            rows.append({"id": rec["it"]["id"], "steps": int(rec["it"]["steps"]), "ok": good})
        by = {}
        for r in rows:
            by.setdefault(r["steps"], [0, 0])
            by[r["steps"]][0] += int(r["ok"])
            by[r["steps"]][1] += 1
        return {"acc": ok / len(items), "correct": ok, "n": len(items),
                "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                             for k, v in sorted(by.items())}, "rows": rows}

    print("arm A (re-check, values live) ...", flush=True)
    a = run(False)
    print("  %.4f" % a["acc"], flush=True)
    print("arm D (values frozen to train mean) ...", flush=True)
    d = run(True)
    print("  %.4f" % d["acc"], flush=True)
    sea.v_state_override = None

    drop = round(100 * (a["acc"] - d["acc"]), 3)
    out = {"n_dev": len(items), "arm_A_acc": a["acc"], "arm_D_acc": d["acc"],
           "drop_pp_D": drop,
           "A_by_steps": a["by_steps"], "D_by_steps": d["by_steps"],
           "mean_state_norm": float(m_state.norm())}
    json.dump(out, open(os.path.join(RUNS, "p5d3c6a_armD.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # merge into the main diag json
    main_p = os.path.join(RUNS, "p5d3c6a_diag.json")
    main = json.load(open(main_p, encoding="utf-8"))
    main["arms"]["D_values_frozen"] = {"acc": d["acc"], "correct": d["correct"],
                                       "n": d["n"], "by_steps": d["by_steps"]}
    main["drops_pp"]["D_values_frozen"] = drop
    main["extra_arm_note"] = ("超出规格的第四档：把读出 VALUES 冻结成训练集均值 S_K，"
                              "query 侧 S_pool 仍用真样本；用于解释 A/B/C 全平但 CF2=3.8pp。")
    json.dump(main, open(main_p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    L = []
    L.append("\n## 补充档 D（超出规格）：冻结读出 VALUES\n")
    L.append("| 档 | dev acc | 2/3/4 步 | 相对正常档 |")
    L.append("|---|---:|---|---:|")
    L.append("| A 正常（重测） | %.2f%% | %s | — |"
             % (100 * a["acc"], "/".join("%.2f" % (100 * a["by_steps"].get(s, {}).get("acc", 0))
                                         for s in ("2", "3", "4"))))
    L.append("| D 冻结 V_r（训练均值 S_K） | %.2f%% | %s | %+.2f pp |"
             % (100 * d["acc"], "/".join("%.2f" % (100 * d["by_steps"].get(s, {}).get("acc", 0))
                                         for s in ("2", "3", "4")), drop))
    L.append("")
    L.append("> 动机：A/B/C 三档都 <1pp，而 CF2（整体换 S_K）掉 3.8pp，说明状态是从 "
             "R_ctx = A_r·wv_r(S_K) 的**值通路**进去的——三档都没碰这条。D 档直接把它冻结："
             "掉 %+.2f pp。\n" % drop)
    open(os.path.join(RUNS, "p5d3c6a_diag.md"), "a", encoding="utf-8").write("\n".join(L))
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
