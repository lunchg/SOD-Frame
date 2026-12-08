"""P5d3c8 · five-arm comparison on the new simple-task dev 300 (no training).

All five arms share ONE model instance and ONE decoding routine (single-sequence greedy,
no padding, sea on/off only), so the comparison is protocol-clean:
  cot_weak    prompt + P3a CoT suffix
  cot_strong  same with 3 in-family exemplars prepended
  direct      prompt as-is
  sea         ckpt_p5d3c6_clean.pt with the sea block enabled
  no_sea      same checkpoint, sea disabled

Metrics: acc, per-step / per-template acc, bootstrap CI, format compliance (strict shape,
CoT arms also need the "答案：" marker), mean generated tokens, sea-vs-CoT gap.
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
DATA = os.environ.get("SEACOT_DATA") or os.path.join(ROOT, "data")
COT_SUFFIX = " 请用不超过三句话写出关键推理，最后一行只写：答案："
MAX_NEW_DIRECT = 24
MAX_NEW_COT = 96

SHOTS = {
    "add": [("计算 12 + 9。只输出数字。", "12 加 9 等于 21。\n答案：21"),
            ("计算 34 + 8。只输出数字。", "34 加 8 等于 42。\n答案：42"),
            ("计算 7 + 15。只输出数字。", "7 加 15 等于 22。\n答案：22")],
    "sub": [("计算 12 - 9。减法结果可能为负，负数带负号。只输出数字。", "12 减 9 等于 3。\n答案：3"),
            ("计算 8 - 21。减法结果可能为负，负数带负号。只输出数字。", "8 减 21 等于 -13。\n答案：-13"),
            ("计算 30 - 4。减法结果可能为负，负数带负号。只输出数字。", "30 减 4 等于 26。\n答案：26")],
    "state": [("两个计数器 A 和 B 的初始值分别是 10 和 20。执行以下两步操作：第一步，A 加 2；"
               "第二步，B 减 3。最后 A 和 B 分别是多少？只输出两个数字，用逗号分隔（A,B）。",
               "A 变成 12，B 变成 17。\n答案：12,17"),
              ("两个计数器 A 和 B 的初始值分别是 5 和 8。执行以下两步操作：第一步，A 减 3；"
               "第二步，B 加 1。最后 A 和 B 分别是多少？只输出两个数字，用逗号分隔（A,B）。",
               "A 变成 2，B 变成 9。\n答案：2,9"),
              ("两个计数器 A 和 B 的初始值分别是 40 和 30。执行以下两步操作：第一步，A 加 1；"
               "第二步，B 减 2。最后 A 和 B 分别是多少？只输出两个数字，用逗号分隔（A,B）。",
               "A 变成 41，B 变成 28。\n答案：41,28")],
    "list": [("列表初始为 [3,7,1]。在第 2 个元素之后插入 5。输出操作后的完整列表，元素用逗号分隔，"
              "例如 3,7,1 或 3,7,1,5。", "插入后为 3,7,5,1。\n答案：3,7,5,1"),
             ("列表初始为 [4,9,2]。删除第 2 个元素。输出操作后的完整列表，元素用逗号分隔，"
              "例如 3,7,1 或 3,7,1,5。", "删除后为 4,2。\n答案：4,2"),
             ("列表初始为 [6,1,8]。在第 1 个元素之后插入 3。输出操作后的完整列表，元素用逗号分隔，"
              "例如 3,7,1 或 3,7,1,5。", "插入后为 6,3,1,8。\n答案：6,3,1,8")],
}


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def extract_strict(text):
    cands = re.findall(r"答案[:：]\s*([^\n]+)", text)
    return cands[-1] if cands else None


def parse(text, template):
    s = extract_strict(text) or text
    if template in ("add", "sub"):
        nums = re.findall(r"-?\d+", s)
        return int(nums[-1]) if nums else None
    if template == "state":
        nums = re.findall(r"-?\d+", s)
        return (int(nums[-2]), int(nums[-1])) if len(nums) >= 2 else None
    body = s.strip()
    m = re.search(r"\[([^\]]*)\]", body)
    if m:
        body = m.group(1)
    parts = [p for p in re.split(r"[,，]", body) if p.strip() != ""]
    vals = []
    for p in parts:
        mm = re.fullmatch(r"\s*(-?\d+)\s*", p)
        if not mm:
            return None
        vals.append(int(mm.group(1)))
    return tuple(vals) if vals else None


CLEAN = {"add": re.compile(r"-?\d+"),
         "sub": re.compile(r"-?\d+"),
         "state": re.compile(r"-?\d+\s*[,，]\s*-?\d+"),
         "list": re.compile(r"\[?\s*-?\d+(?:\s*[,，]\s*-?\d+)*\s*\]?")}


def is_clean(text, template, cot):
    core = extract_strict(text) if cot else text.strip()
    if core is None:
        return False
    core = core.strip().rstrip("。.!?；;，,")
    return bool(CLEAN[template].fullmatch(core))


def bootstrap_ci(ok, n_boot=10000, seed=0):
    a = np.asarray(ok, float)
    rng = np.random.RandomState(seed)
    bs = np.array([a[rng.randint(0, len(a), len(a))].mean() for _ in range(n_boot)])
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def bootstrap_paired(ok_a, ok_b, n_boot=10000, seed=0):
    d = np.asarray(ok_a, float) - np.asarray(ok_b, float)
    rng = np.random.RandomState(seed)
    bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"diff": float(d.mean()),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out-tag", default="p5d3c8")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = load_jsonl(os.path.join(DATA, "simple_dev.jsonl"))[:args.n]
    golds = [parse(it["answer"], it["template"]) for it in dev]

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3c6_clean.pt"), map_location="cuda",
                    weights_only=False)
    sq.sea.load_state_dict(ck["sea"], strict=False)
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sea = sq.sea
    sea.qk_norm = True
    sea.use_s0_norm = True
    sea.readout_token = False
    sea.readout_mix = True
    sea.readout_stateq = False
    sea.readout_normR = True
    sea.r_center = True
    sea.use_state_readout = False
    sea.state_inject = False
    sea.ar_temp_learnable = True
    sea.eval()
    sea.h_calib = 1.0
    sea.h_dropout_p = 0.0
    print("model ready; dev %d" % len(dev), flush=True)

    def content_for(mode, it):
        if mode == "cot_weak":
            return it["prompt"] + COT_SUFFIX
        if mode == "cot_strong":
            prefix = ""
            for q, a in SHOTS[it["template"]]:
                prefix += "用户：" + q + COT_SUFFIX + "\n助手：" + a + "\n\n"
            return prefix + "用户：" + it["prompt"] + COT_SUFFIX + "\n助手："
        return it["prompt"]

    def run(mode, use_sea, max_new):
        preds, ntok = [], []
        for it in dev:
            text = tok.apply_chat_template([{"role": "user", "content": content_for(mode, it)}],
                                           tokenize=False, add_generation_prompt=True)
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device=sq.device)
            if use_sea:
                sq.enable_sea(torch.ones_like(ids, dtype=torch.bool))
            else:
                sq.disable_sea()
            gen = sq.generate_greedy(ids, max_new_tokens=max_new, eos_id=tok.eos_token_id,
                                     use_sea=use_sea)
            sq.disable_sea()
            ntok.append(int(gen.shape[1]))
            preds.append(tok.decode(gen[0], skip_special_tokens=True))
        return preds, ntok

    def score(name, preds, ntok, cot):
        ok, clean = [], []
        for it, g, p in zip(dev, golds, preds):
            pr = parse(p, it["template"])
            ok.append(int(pr is not None and pr == g))
            clean.append(int(is_clean(p, it["template"], cot)))
        by, by_t = {}, {}
        for it, o in zip(dev, ok):
            by.setdefault(it["steps"], [0, 0]); by[it["steps"]][0] += o; by[it["steps"]][1] += 1
            by_t.setdefault(it["template"], [0, 0])
            by_t[it["template"]][0] += o; by_t[it["template"]][1] += 1
        rec = {"n": len(dev), "acc": float(np.mean(ok)), "correct": int(np.sum(ok)),
               "ci95": bootstrap_ci(ok), "ok": ok, "clean": clean,
               "by_steps": {str(k): v[0] / v[1] for k, v in sorted(by.items())},
               "by_template": {k: v[0] / v[1] for k, v in sorted(by_t.items())},
               "fmt_rate": float(np.mean(clean)),
               "mean_new_tokens": float(np.mean(ntok))}
        print("%-11s acc %.4f ci[%.3f,%.3f] fmt %.3f tok %.1f"
              % (name, rec["acc"], rec["ci95"][0], rec["ci95"][1], rec["fmt_rate"],
                 rec["mean_new_tokens"]), flush=True)
        return rec

    results = {}
    for mode, use_sea, max_new in (("cot_weak", False, MAX_NEW_COT),
                                   ("cot_strong", False, MAX_NEW_COT),
                                   ("direct", False, MAX_NEW_DIRECT)):
        print("running", mode, "...", flush=True)
        p, n = run(mode, use_sea, max_new)
        results[mode] = score(mode, p, n, cot=mode.startswith("cot"))
    print("running sea ...", flush=True)
    p, n = run("direct", True, MAX_NEW_DIRECT)
    results["sea"] = score("sea", p, n, cot=False)
    print("running no_sea ...", flush=True)
    p, n = run("direct", False, MAX_NEW_DIRECT)
    results["no_sea"] = score("no_sea", p, n, cot=False)

    sea_acc, cot_acc = results["sea"]["acc"], results["cot_weak"]["acc"]
    comp = {"gap_abs_pp": round(100 * (sea_acc - cot_acc), 3),
            "ratio_sea_over_cot": round(sea_acc / cot_acc, 4) if cot_acc else None,
            "paired_sea_vs_cot_weak": bootstrap_paired(results["sea"]["ok"],
                                                      results["cot_weak"]["ok"]),
            "paired_sea_vs_no_sea": bootstrap_paired(results["sea"]["ok"],
                                                     results["no_sea"]["ok"]),
            "paired_cot_vs_no_sea": bootstrap_paired(results["cot_weak"]["ok"],
                                                     results["no_sea"]["ok"])}
    sat = bool(cot_acc >= 0.85)
    dec = {"saturation": sat, "cot_weak_acc": cot_acc, "sea_acc": sea_acc,
           "no_sea_acc": results["no_sea"]["acc"], "direct_acc": results["direct"]["acc"]}
    if sat:
        dec.update({"path_choice": "saturated",
                    "note": "token CoT 弱格式 ≥85%，任务饱和；换稍难任务或换基座后再测"})
    else:
        gap = abs(sea_acc - cot_acc)
        ratio = sea_acc / cot_acc if cot_acc else 0.0
        path = "A" if (gap < 0.08 and ratio >= 0.95) else (
            "C" if (gap > 0.15 or ratio < 0.85) else "middle")
        path_s = "A" if (gap < 0.10 and ratio >= 0.90) else (
            "C" if (gap > 0.15 or ratio < 0.85) else "middle")
        dec.update({"gap_abs_pp": round(100 * gap, 3), "gap_rel": round(ratio, 4),
                    "path_choice": path,
                    "sensitivity": {"thresholds": "[10pp, 0.90]", "path_choice": path_s,
                                    "changed": bool(path_s != path)}})
    out = {"n": len(dev), "protocol": "single-sequence greedy, one model instance, sea on/off only",
           "max_new": {"cot": MAX_NEW_COT, "direct": MAX_NEW_DIRECT},
           "arms": {k: {kk: vv for kk, vv in v.items() if kk not in ("ok", "clean")}
                    for k, v in results.items()},
           "comparison": comp, "decision": dec,
           "samples": {k: {"ok": v["ok"], "clean": v["clean"]} for k, v in results.items()}}
    json.dump(out, open(os.path.join(RUNS, "%s_eval.json" % args.out_tag), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(dec, open(os.path.join(RUNS, "%s_decision.json" % args.out_tag), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

    L = []
    L.append("# P5d3c8 · 换任务分布诊断（dev %d，不训练）\n" % len(dev))
    L.append("> 2026-11-30｜ckpt_p5d3c6_clean.pt｜新简单任务集（单步算术 / 2 步状态跟踪 / 短列表）"
             "｜五档同一模型、同一条逐条贪心解码（无 padding）｜直接档 24 token、CoT 档 96 token\n")
    L.append("## ① 五列对照\n")
    L.append("| 档 | acc | 95% CI | 1 步 / 2 步 | 格式遵循 | 平均生成 token |")
    L.append("|---|---:|---|---:|---:|---:|")
    for k in ("cot_weak", "cot_strong", "direct", "sea", "no_sea"):
        r = results[k]
        L.append("| %s | **%.2f%%** | [%.2f, %.2f] | %s | %.1f%% | %.1f |"
                 % (k, 100 * r["acc"], 100 * r["ci95"][0], 100 * r["ci95"][1],
                    "/".join("%.2f" % (100 * r["by_steps"].get(s, 0)) for s in ("1", "2")),
                    100 * r["fmt_rate"], r["mean_new_tokens"]))
    L.append("")
    L.append("- **sea vs CoT 弱格式**：绝对差 **%+.2f pp**，相对增益比 **sea/CoT = %.3f**。"
             % (comp["gap_abs_pp"], comp["ratio_sea_over_cot"]))
    L.append("- 配对 bootstrap（sea − CoT 弱）：%+.2f pp，CI [%.2f, %.2f]。"
             % (100 * comp["paired_sea_vs_cot_weak"]["diff"],
                100 * comp["paired_sea_vs_cot_weak"]["ci95"][0],
                100 * comp["paired_sea_vs_cot_weak"]["ci95"][1]))
    L.append("- 配对 bootstrap（sea − no-sea）：%+.2f pp，CI [%.2f, %.2f]。"
             % (100 * comp["paired_sea_vs_no_sea"]["diff"],
                100 * comp["paired_sea_vs_no_sea"]["ci95"][0],
                100 * comp["paired_sea_vs_no_sea"]["ci95"][1]))
    L.append("- 配对 bootstrap（CoT 弱 − no-sea）：%+.2f pp，CI [%.2f, %.2f]。\n"
             % (100 * comp["paired_cot_vs_no_sea"]["diff"],
                100 * comp["paired_cot_vs_no_sea"]["ci95"][0],
                100 * comp["paired_cot_vs_no_sea"]["ci95"][1]))
    L.append("## ② 分模板 acc\n")
    L.append("| 档 | add | sub | state | list |")
    L.append("|---|---:|---:|---:|---:|")
    for k in ("cot_weak", "cot_strong", "direct", "sea", "no_sea"):
        r = results[k]
        L.append("| %s | %s |" % (k, " | ".join("%.2f%%" % (100 * r["by_template"].get(t, 0))
                                                for t in ("add", "sub", "state", "list"))))
    L.append("")
    L.append("## ③ 判定\n")
    if dec["saturation"]:
        L.append("**任务饱和（CoT 弱 %.2f%% ≥ 85%%）**：无法区分架构有效性。\n" % (100 * cot_acc))
    else:
        L.append("- 绝对差 **%.2f pp**、相对比 **%.3f** → **路径 %s**。"
                 % (dec["gap_abs_pp"], dec["gap_rel"], dec["path_choice"]))
        L.append("- 敏感性（阈值 [10pp, 0.90]）：路径 %s（%s）。\n"
                 % (dec["sensitivity"]["path_choice"],
                    "有变化" if dec["sensitivity"]["changed"] else "无变化"))
    open(os.path.join(RUNS, "%s_eval.md" % args.out_tag), "w", encoding="utf-8").write("\n".join(L))
    print(json.dumps(dec, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
