"""P3b K scan: same ckpt_p2b, only the inference loop count changes (K=2/4/8). Dev only."""
import argparse
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, r"D:\SeaCoT")
from seacot import SeaQwen  # noqa: E402

ROOT = r"D:\SeaCoT"
SNAP = (ROOT + r"\_hf_cache\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots"
        r"\7ae557604adf67be50417f59c2c2f167def9a775")
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")


def norm(s):
    s = s.strip().lower()
    s = re.sub(r"\s+", "", s)
    return s.rstrip("。.!?；;，,")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", default="2,4,8")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--ckpt", default="ckpt_p2b.pt")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    items = [json.loads(x) for x in open(os.path.join(DATA, args.split + ".jsonl"),
                                          encoding="utf-8")]
    out = {}
    for K in [int(x) for x in args.ks.split(",")]:
        sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", insert_layer=12,
                     n_slots=8, d_slot=128, K=K, local_files_only=True)
        sq.install_hook()
        ck = torch.load(os.path.join(RUNS, args.ckpt), map_location="cuda")
        sq.sea.load_state_dict(ck["sea"], strict=False)
        _cfg = ck.get("config", {})
        if _cfg.get("write_mode"):
            sq.set_update(write_mode=_cfg["write_mode"], update_mode=_cfg.get("update_mode"),
                          use_rmsnorm=_cfg.get("use_rmsnorm"))
        sq.sea.K = K
        sq.sea.eval()
        per_step, per_task = {}, {}
        correct = 0
        lat, Hs = [], []
        for it in items:
            msgs = [{"role": "user", "content": it["prompt"]}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            p = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
            sq.enable_sea(torch.ones_like(p, dtype=torch.bool))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen = sq.generate_greedy(p, max_new_tokens=24, eos_id=tok.eos_token_id, use_sea=True)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000)
            if sq.last_E:
                ps = torch.stack(sq.last_E)
                Hs.append(float((-(ps.clamp_min(1e-30).log() * ps).sum(-1)).mean()))
            sq.disable_sea()
            pred = tok.decode(gen[0], skip_special_tokens=True)
            ok = norm(pred) == norm(it["answer"])
            correct += int(ok)
            per_step.setdefault(it["steps"], [0, 0]); per_step[it["steps"]][0] += int(ok); per_step[it["steps"]][1] += 1
            per_task.setdefault(it["task"], [0, 0]); per_task[it["task"]][0] += int(ok); per_task[it["task"]][1] += 1
        out["K%d" % K] = {
            "K": K, "n": len(items), "accuracy": correct / len(items),
            "by_steps": {str(k): {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                         for k, v in sorted(per_step.items())},
            "by_task": {k: {"correct": v[0], "n": v[1], "acc": v[0] / v[1]}
                        for k, v in sorted(per_task.items())},
            "H_E_mean": round(sum(Hs) / len(Hs), 4) if Hs else None,
            "latency_ms_mean": round(sum(lat) / len(lat), 2),
        }
        print("K", K, "acc", out["K%d" % K]["accuracy"], "H", out["K%d" % K]["H_E_mean"])
        del sq
        torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(RUNS, "p3b_kscan_%s.json" % args.split), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
