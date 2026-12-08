"""P5d3c9 evaluation on simple_dev 300 (5 arms, unified single-sequence greedy).

Adds the two health baselines for stage 3:
  p5d3c9_kl_baseline.json     per-template KL(sea || no-sea) over the generated token
                              positions (teacher-forced on the no-sea output)
  p5d3c9_state_step_dist.json first-arrival step for the 2-step state task
                              (step1 = only the first operation applied, step2 = correct,
                               never = anything else)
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

CLEAN = {"add": re.compile(r"-?\d+"), "sub": re.compile(r"-?\d+"),
         "state": re.compile(r"-?\d+\s*[,，]\s*-?\d+"),
         "list": re.compile(r"\[?\s*-?\d+(?:\s*[,，]\s*-?\d+)*\s*\]?")}

HOLDOUT = {"add": 0.90, "sub": 0.60, "list": 0.15}


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def extract_strict(text):
    c = re.findall(r"答案[:：]\s*([^\n]+)", text)
    return c[-1] if c else None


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


def is_clean(text, template, cot):
    core = extract_strict(text) if cot else text.strip()
    if core is None:
        return False
    return bool(CLEAN[template].fullmatch(core.strip().rstrip("。.!?；;，,")))


def bootstrap_ci(ok, n_boot=10000, seed=0):
    a = np.asarray(ok, float)
    rng = np.random.RandomState(seed)
    bs = np.array([a[rng.randint(0, len(a), len(a))].mean() for _ in range(n_boot)])
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def bootstrap_paired(a, b, n_boot=10000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.RandomState(seed)
    bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"diff": float(d.mean()),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def state_steps(prompt):
    m = re.search(r"初始值分别是 (\d+) 和 (\d+)。.*?A (加|减) (\d+)；第二步，B (加|减) (\d+)", prompt)
    if not m:
        return None
    a, b, s1, d1, s2, d2 = m.groups()
    a, b, d1, d2 = int(a), int(b), int(d1), int(d2)
    a2 = a + (d1 if s1 == "加" else -d1)
    b2 = b + (d2 if s2 == "加" else -d2)
    return (a2, b), (a2, b2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dev = load_jsonl(os.path.join(DATA, "simple_dev.jsonl"))[:args.n]
    golds = [parse(it["answer"], it["template"]) for it in dev]

    sq = SeaQwen(SNAP, dtype=torch.bfloat16, device="cuda", K=4, local_files_only=True)
    sq.install_hook()
    ck = torch.load(os.path.join(RUNS, "ckpt_p5d3c9.pt"), map_location="cuda",
                    weights_only=False)
    sq.sea.load_state_dict(ck["sea"], strict=False)
    cfg = ck.get("config", {})
    sq.set_update(write_mode="token_soft", update_mode="p5c1", use_rmsnorm=True)
    sea = sq.sea
    sea.qk_norm = True
    sea.use_s0_norm = True
    sea.readout_token = False
    sea.readout_mix = True
    sea.readout_stateq = False
    sea.readout_normR = True
    sea.r_center = True
    sea.use_state_readout = False      # aux head dropped at inference
    sea.state_inject = False
    sea.ar_temp_learnable = True
    sea.eval()
    sea.h_calib = 1.0
    sea.h_dropout_p = 0.0
    print("ckpt loaded (state_inject=%s)" % sea.state_inject, flush=True)

    def content_for(mode, it):
        if mode == "cot_weak":
            return it["prompt"] + COT_SUFFIX
        if mode == "cot_strong":
            pre = ""
            for q, a in SHOTS[it["template"]]:
                pre += "用户：" + q + COT_SUFFIX + "\n助手：" + a + "\n\n"
            return pre + "用户：" + it["prompt"] + COT_SUFFIX + "\n助手："
        return it["prompt"]

    def run(mode, use_sea, max_new, keep_ids=False):
        preds, ntok, ids_list, gen_list = [], [], [], []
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
            if keep_ids:
                ids_list.append(ids)
                gen_list.append(gen)
        return preds, ntok, ids_list, gen_list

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
               "fmt_rate": float(np.mean(clean)), "mean_new_tokens": float(np.mean(ntok)),
               "preds": preds}
        print("%-11s acc %.4f ci[%.3f,%.3f] fmt %.3f tok %.1f"
              % (name, rec["acc"], rec["ci95"][0], rec["ci95"][1], rec["fmt_rate"],
                 rec["mean_new_tokens"]), flush=True)
        return rec

    res = {}
    for mode, mx in (("cot_weak", MAX_NEW_COT), ("cot_strong", MAX_NEW_COT),
                     ("direct", MAX_NEW_DIRECT)):
        print("running", mode, flush=True)
        p, n, _, _ = run(mode, False, mx)
        res[mode] = score(mode, p, n, cot=mode.startswith("cot"))
    print("running sea", flush=True)
    p, n, sea_ids, sea_gen = run("direct", True, MAX_NEW_DIRECT, keep_ids=True)
    res["sea"] = score("sea", p, n, cot=False)
    print("running no_sea", flush=True)
    p, n, ns_ids, ns_gen = run("direct", False, MAX_NEW_DIRECT, keep_ids=True)
    res["no_sea"] = score("no_sea", p, n, cot=False)

    # ---------- KL baseline (sea || no-sea) over generated positions ----------
    kl_by_task = {}
    with torch.no_grad():
        for i, it in enumerate(dev):
            prompt_ids = ns_ids[i]
            gen_ids = ns_gen[i]
            full = torch.cat([prompt_ids, gen_ids], dim=1)
            if full.shape[1] > 384:
                continue
            Lp = prompt_ids.shape[1]
            lg = {}
            for tag, use_sea in (("sea", True), ("nosea", False)):
                if use_sea:
                    sq.enable_sea(torch.ones_like(full, dtype=torch.bool))
                else:
                    sq.disable_sea()
                out = sq.forward(full)
                sq.disable_sea()
                lg[tag] = out.logits[0, Lp - 1:Lp - 1 + gen_ids.shape[1]].float()
                del out
            lp_s = torch.log_softmax(lg["sea"], dim=-1)
            p_s = lp_s.exp()
            lp_n = torch.log_softmax(lg["nosea"], dim=-1)
            kl = (p_s * (lp_s - lp_n)).sum(-1)          # per position
            kl_by_task.setdefault(it["template"], []).append(
                {"kl": float(kl.mean()), "n": int(kl.numel())})
            del lg
    kl_out = {}
    for t, rows in kl_by_task.items():
        vals = [r["kl"] for r in rows]
        kl_out[t] = {"kl_mean": float(np.mean(vals)), "kl_std": float(np.std(vals)),
                     "n_tokens": int(sum(r["n"] for r in rows))}
    json.dump(kl_out, open(os.path.join(RUNS, "p5d3c9_kl_baseline.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)
    print("KL baseline:", json.dumps(kl_out, ensure_ascii=False), flush=True)

    # ---------- state step distribution ----------
    sea_preds = res["sea"]["preds"]
    dist = {"step1": 0, "step2": 0, "never": 0}
    for i, it in enumerate(dev):
        if it["template"] != "state":
            continue
        st = state_steps(it["prompt"])
        if st is None:
            dist["never"] += 1
            continue
        s1, s2 = st
        pr = parse(sea_preds[i], it["template"])
        if pr == s1:
            dist["step1"] += 1
        elif pr == s2:
            dist["step2"] += 1
        else:
            dist["never"] += 1
    json.dump(dist, open(os.path.join(RUNS, "p5d3c9_state_step_dist.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=2)
    print("state step dist:", dist, flush=True)

    # ---------- train/dev prompt overlap (caveat for the dev number) ----------
    tset = set(it["prompt"] for it in load_jsonl(os.path.join(DATA, "simple_train.jsonl")))
    overlap = {"n_dev": len(dev),
               "n_overlap": int(sum(1 for it in dev if it["prompt"] in tset)),
               "rate": round(float(np.mean([it["prompt"] in tset for it in dev])), 4),
               "by_template": {}}
    for t in ("add", "sub", "state", "list"):
        sub = [it for it in dev if it["template"] == t]
        overlap["by_template"][t] = round(float(np.mean([it["prompt"] in tset for it in sub])), 4)
    print("train/dev prompt overlap:", json.dumps(overlap, ensure_ascii=False), flush=True)

    # ---------- thresholds & decision ----------
    arm = res["sea"]["by_template"]
    state_acc = arm.get("state", 0.0)
    hold = {t: {"threshold": HOLDOUT[t], "value": arm.get(t, 0.0),
                "pass": bool(arm.get(t, 0.0) >= HOLDOUT[t])} for t in HOLDOUT}
    if state_acc >= 0.30:
        tier, path = ">=30%", "artifact"
        note = "零样本伪影：单池化够用，边界写「必须与训练分布同族」；不写 P5d3c9b"
    elif state_acc >= 0.15:
        tier, path = "15-30%", "partial"
        note = "部分恢复 → P5d3c9b 考虑轻量双变量写入口"
    else:
        tier, path = "<15%", "architectural"
        note = "架构缺陷 → P5d3c9b 必须做双池化"
    hold_ok = all(h["pass"] for h in hold.values())
    dec = {"state_recovery": {"state_acc": state_acc, "tier": tier, "path": path, "note": note},
           "single_step_preserved": {"holdouts": hold, "all_pass": hold_ok,
                                     "else": None if hold_ok else "P5d3c9c 混合训练（simple_train + 原 arith_train 1:1，4800 步）"},
           "path_choice": path,
           "next_step": ("P5d3c9c 混合训练" if not hold_ok else
                         ("P5d3c9b " + ("轻量双变量写入口" if path == "partial" else
                                        "双池化" if path == "architectural" else "无（收束）"))),
           "sea_vs_no_sea_pp": round(100 * (res["sea"]["acc"] - res["no_sea"]["acc"]), 3),
           "sea_vs_cot_weak_pp": round(100 * (res["sea"]["acc"] - res["cot_weak"]["acc"]), 3)}
    json.dump(dec, open(os.path.join(RUNS, "p5d3c9_decision.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    out = {"n": len(dev), "protocol": "single-sequence greedy, one model instance",
           "arms": {k: {kk: vv for kk, vv in v.items() if kk not in ("ok", "clean", "preds")}
                    for k, v in res.items()},
           "kl_baseline": kl_out, "state_step_dist": dist, "decision": dec,
           "train_dev_prompt_overlap": overlap}
    json.dump(out, open(os.path.join(RUNS, "p5d3c9_eval.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    L = []
    L.append("# P5d3c9 · 同族训练后的评测（simple_dev %d）\n" % len(dev))
    L.append("> 2026-11-30｜ckpt_p5d3c9.pt（simple_train 4800 步）｜五档同一模型、逐条贪心解码｜"
             "直接档 24 token、CoT 档 96 token\n")
    L.append("## ① 五列对照\n")
    L.append("| 档 | acc | 95% CI | 1 步 / 2 步 | 格式遵循 | 平均 token |")
    L.append("|---|---:|---|---:|---:|---:|")
    for k in ("cot_weak", "cot_strong", "direct", "sea", "no_sea"):
        r = res[k]
        L.append("| %s | **%.2f%%** | [%.2f, %.2f] | %s | %.1f%% | %.1f |"
                 % (k, 100 * r["acc"], 100 * r["ci95"][0], 100 * r["ci95"][1],
                    "/".join("%.2f" % (100 * r["by_steps"].get(s, 0)) for s in ("1", "2")),
                    100 * r["fmt_rate"], r["mean_new_tokens"]))
    L.append("")
    L.append("## ② 分模板 acc\n")
    L.append("| 档 | add | sub | state（2 步） | list |")
    L.append("|---|---:|---:|---:|---:|")
    for k in ("cot_weak", "cot_strong", "direct", "sea", "no_sea"):
        r = res[k]
        L.append("| %s | %s |" % (k, " | ".join("%.2f%%" % (100 * r["by_template"].get(t, 0))
                                                for t in ("add", "sub", "state", "list"))))
    L.append("")
    L.append("## ③ 守住项（阈值 vs 实测）\n")
    L.append("| 项 | 阈值 | 实测（sea） | 判定 |")
    L.append("|---|---:|---:|---|")
    for t in ("add", "sub", "list"):
        h = hold[t]
        L.append("| %s | ≥%.0f%% | **%.2f%%** | %s |"
                 % (t, 100 * h["threshold"], 100 * h["value"], "过" if h["pass"] else "不过"))
    L.append("")
    L.append("## ④ 健康基线（阶段 3 对照用）\n")
    L.append("| 模板 | KL(sea‖no-sea) 均值 | 标准差 | token 数 |")
    L.append("|---|---:|---:|---:|")
    for t in ("add", "sub", "state", "list"):
        if t in kl_out:
            k = kl_out[t]
            L.append("| %s | %.4f | %.4f | %d |" % (t, k["kl_mean"], k["kl_std"], k["n_tokens"]))
    L.append("")
    L.append("- 2 步 state 首次到达步数：step1 **%d** / step2 **%d** / never **%d**。" %
             (dist["step1"], dist["step2"], dist["never"]))
    L.append("")
    L.append("## ⑤ 判定\n")
    L.append("- 2 步 state 恢复：**%.2f%%** → 档位 %s（%s）。" % (100 * state_acc, tier, note))
    L.append("- 守住项：%s。" % ("全部满足" if hold_ok else "**未全过** → 转 P5d3c9c 混合训练"))
    L.append("- 总判定：path=%s；next=%s。\n" % (path, dec["next_step"]))
    open(os.path.join(RUNS, "p5d3c9_eval.md"), "w", encoding="utf-8").write("\n".join(L))
    print(json.dumps(dec, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
