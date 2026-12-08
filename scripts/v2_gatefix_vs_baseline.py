"""V2.0 · 最高优先级诊断：gate-fix 系列为什么 exact-match 0%，而基线能解题？

纯推理，不训练。同 dev 300、同 greedy 解码（与 diag3 完全一致口径）。

三个 ckpt：
    ckpt_p5d3c10_G4800.pt          基线（8766 服务端加载的）
    ckpt_v2_05oc_lr2e5_4800.pt     0.5OC
    ckpt_v2_10oc_d9600.pt          1.0OC-lite 9600 步

每项报：
    exact-match（dev 300）
    空输出率、退化串率
    平均输出长度
    输出样例各 10 条（含正确答案）

额外：训练集 exact-match（各 100 条）
    训练集也 0% -> 不是过拟合，是脚本 bug
    训练集 >50% 但验证集 0% -> 过拟合

按概率排查差异来源：
    1) gate-fix 脚本改坏输出层（C1/C2 污染 lm_head）
    2) L_state 辅助头让主路径被旁路，输出由辅助头决定，推理时被丢弃
    3) 9600 步过拟合
    4) tokenizer / 解码逻辑不同（EOS、padding）

写 runs/v2_gatefix_vs_baseline.json。
usage: python v2_gatefix_vs_baseline.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

import numpy as np
import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

OUT = os.path.join(RUNS, "v2_gatefix_vs_baseline.json")

CKS = {
    "baseline_G4800": "ckpt_p5d3c10_G4800.pt",
    "05oc_lr2e5_4800": "v2_05oc_lr2e5_4800_last.pt",
    "10oc_d9600": "v2_10oc_d9600_last.pt",
}

N_DEV = 300
N_TRAIN = 100
MAX_NEW = 16          # 比 diag3 的 8 更宽，避免"答案太长被截断"误判
N_SAMPLES = 10


def greedy_ext(eng, prompt, max_new=MAX_NEW):
    """贪心生成，返回 (文本, token 列表, 是否遇到 EOS)。"""
    ids = eng.encode(prompt) + [eng.eos]
    cur = list(ids)
    gen = []
    hit_eos = False
    with torch.no_grad():
        for _ in range(max_new):
            logits = eng.model(torch.tensor([cur], device="cuda"))
            nxt = int(logits[0, -1].argmax())
            if nxt == eng.eos:
                hit_eos = True
                break
            gen.append(nxt)
            cur.append(nxt)
    return eng.decode(gen), gen, hit_eos


def degenerate_kind(pred):
    if pred == "":
        return "empty"
    body = pred.replace(",", "").replace("-", "")
    if body and len(set(body)) <= 1:
        return "single_char_repeat"
    return None


def norm(s):
    return s.strip()


def run_eval(eng, rows, tag):
    n = len(rows)
    exact = 0
    empty = 0
    degen = Counter()
    lens = []
    eos_hits = 0
    by_t = Counter()
    ok_t = Counter()
    samples = []
    for r in rows:
        pred, toks, hit_eos = greedy_ext(eng, r["prompt"])
        lens.append(len(pred))
        if hit_eos:
            eos_hits += 1
        if pred == "":
            empty += 1
        d = degenerate_kind(pred)
        if d:
            degen[d] += 1
        by_t[r.get("template", "?")] += 1
        if norm(pred) == norm(r["answer"]):
            exact += 1
            ok_t[r.get("template", "?")] += 1
        if len(samples) < N_SAMPLES and tag == "dev":
            samples.append({
                "template": r.get("template"),
                "prompt": r["prompt"],
                "gold": r["answer"],
                "pred": pred,
                "correct": norm(pred) == norm(r["answer"]),
                "stopped_at_eos": hit_eos,
                "n_tok": len(toks),
            })
    return {
        "n": n,
        "exact_match": exact,
        "exact_match_rate": round(exact / n, 4),
        "empty": empty,
        "empty_rate": round(empty / n, 4),
        "degenerate": dict(degen),
        "degenerate_rate": round(sum(degen.values()) / n, 4),
        "avg_out_len": round(float(np.mean(lens)), 2),
        "eos_stop_rate": round(eos_hits / n, 4),
        "by_template": {t: "%d/%d" % (ok_t[t], by_t[t]) for t in sorted(by_t)},
        "samples": samples if tag == "dev" else None,
    }


def layer_probe(eng, dev_rows, n=20):
    """对最后一层 lm_head 前的表示做一次简单检查：logits 的最大/均值、argmax token。

    用来判断「输出层是否被改坏」：若 logits 尺度异常或全是同一个 token，即为污染。
    """
    vals = []
    top_ids = Counter()
    with torch.no_grad():
        for r in dev_rows[:n]:
            ids = torch.tensor([eng.encode(r["prompt"]) + [2]], device="cuda")
            logits = eng.model(ids)
            last = logits[0, -1]
            vals.append({"max": round(float(last.max()), 4),
                         "mean": round(float(last.mean()), 4),
                         "std": round(float(last.std()), 4)})
            top_ids[int(last.argmax())] += 1
    return {
        "logit_stats_mean": {
            "max": round(float(np.mean([v["max"] for v in vals])), 4),
            "mean": round(float(np.mean([v["mean"] for v in vals])), 4),
            "std": round(float(np.mean([v["std"] for v in vals])), 4),
        },
        "argmax_token_distribution": {str(k): int(v) for k, v in top_ids.most_common(10)},
        "argmax_token_diversity": len(top_ids),
        "note": "若 argmax 几乎固定为同一 token、或 logit std 极小 -> 输出层退化",
    }


def aux_head_check(eng, dev_rows, n=10):
    """检查辅助头是否存在、其输出与主 lm_head 输出的差异。

    若推理时主路径 logits 与辅助头 logits 高度一致 -> 说明主路径被旁路。
    """
    from sod_v1_vocab import encode as enc  # noqa: F401
    cells = eng.model.sea_cells
    has_aux = [getattr(c, "w_lm_state", None) is not None for c in cells]
    has_s0 = [getattr(c, "w_lm_s0", None) is not None for c in cells]
    agree, total = 0, 0
    with torch.no_grad():
        for r in dev_rows[:n]:
            ids = torch.tensor([eng.encode(r["prompt"]) + [2]], device="cuda")
            logits = eng.model(ids)
            main_tok = int(logits[0, -1].argmax())
            c = cells[0]
            rs = c._saved.get("S")
            if rs is None:
                continue
            rs = rs.mean(dim=1)
            if getattr(c, "w_lm_state", None) is not None:
                aux_tok = int(c.w_lm_state(rs)[0].argmax())
                total += 1
                agree += int(aux_tok == main_tok)
    return {
        "aux_state_head_present": has_aux,
        "aux_s0_head_present": has_s0,
        "aux_vs_main_argmax_agreement": (round(agree / total, 4) if total else None),
        "n_compared": total,
        "note": ("一致性高不代表 bug（辅助头本就用同一 vocab 的 CE 训练）；"
                 "关键是推理时辅助头被丢弃，若主路径已依赖它就会出现你说的情况"),
    }


def main():
    dev = D.load(os.path.join(RUNS, "simple_dev.jsonl"))[:N_DEV]
    train_all = D.load(os.path.join(RUNS, "simple_train.jsonl"))
    train = train_all[:N_TRAIN]

    out = {
        "experiment": "V2.0 · gate-fix 系列 vs 基线：exact-match 对比（纯推理）",
        "question": "为什么 gate-fix 系列 exact-match 0%，而基线 ckpt_p5d3c10_G4800 能解题",
        "protocol": {
            "dev": len(dev), "train": len(train), "max_new": MAX_NEW,
            "decoder": "greedy，与 v2_capability_diag3.Engine.greedy 同实现（延长 max_new 到 16）",
            "metric": "exact-match = 归一化(去首尾空格)后与 answer 完全相等",
        },
        "cks": {},
    }

    for tag, name in CKS.items():
        path = os.path.join(RUNS, name)
        if not os.path.exists(path):
            print("SKIP missing", path)
            continue
        print("==", tag, flush=True)
        eng = D.Engine(path)
        dev_res = run_eval(eng, dev, "dev")
        tr_res = run_eval(eng, train, "train")
        lp = layer_probe(eng, dev)
        ah = aux_head_check(eng, dev)

        cfg = eng.cfg
        out["cks"][tag] = {
            "ckpt": name, "step": eng.step,
            "cfg": {"d_model": cfg.d_model, "n_layers": cfg.n_layers,
                    "d_state": cfg.d_state, "slots": cfg.slots, "K": cfg.K,
                    "vocab_size": cfg.vocab_size,
                    "aux_state": bool(getattr(cfg, "aux_state", False)),
                    "aux_s0": bool(getattr(cfg, "aux_s0", False)),
                    "wv_slot_write": bool(getattr(cfg, "wv_slot_write", False)),
                    "alpha_r_init": getattr(cfg, "alpha_r_init", None)},
            "dev": dev_res,
            "train": {k: v for k, v in tr_res.items() if k != "samples"},
            "output_layer_probe": lp,
            "aux_head_check": ah,
        }
        print("   dev   exact %d/%d = %.1f%% | empty %.1f%% | degen %.1f%% | len %.1f"
              % (dev_res["exact_match"], dev_res["n"], 100 * dev_res["exact_match_rate"],
                 100 * dev_res["empty_rate"], 100 * dev_res["degenerate_rate"],
                 dev_res["avg_out_len"]), flush=True)
        print("   train exact %d/%d = %.1f%% | empty %.1f%%"
              % (tr_res["exact_match"], tr_res["n"], 100 * tr_res["exact_match_rate"],
                 100 * tr_res["empty_rate"]), flush=True)
        print("   argmax diversity %d | aux agreement %s"
              % (lp["argmax_token_diversity"], ah["aux_vs_main_argmax_agreement"]),
              flush=True)

    # ---- 排查结论
    b = out["cks"].get("baseline_G4800", {})
    g5 = out["cks"].get("05oc_lr2e5_4800", {})
    g10 = out["cks"].get("10oc_d9600", {})

    diag = {}
    if b:
        b_dev = b["dev"]["exact_match_rate"]
        b_tr = b["train"]["exact_match_rate"]
        diag["baseline_works"] = bool(b_dev > 0.05)
        diag["baseline_dev_exact"] = b_dev
        diag["baseline_train_exact"] = b_tr
    if g10:
        diag["gatefix_train_exact"] = g10["train"]["exact_match_rate"]
        diag["gatefix_dev_exact"] = g10["dev"]["exact_match_rate"]
        if g10["train"]["exact_match_rate"] < 0.05:
            diag["root_cause_hint"] = ("训练集也 0% -> 不是过拟合，是脚本/训练流程 bug"
                                       "（输出层污染或主路径被旁路）")
        elif g10["train"]["exact_match_rate"] > 0.5:
            diag["root_cause_hint"] = "训练集高但验证集 0% -> 过拟合"
        else:
            diag["root_cause_hint"] = "训练集与验证集都低 -> 训练本身没学到任务"

    out["diagnosis"] = diag

    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("DIAGNOSIS:", json.dumps(diag, ensure_ascii=False, indent=2))
    print("written", OUT)


if __name__ == "__main__":
    main()
