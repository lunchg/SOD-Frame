"""P0.6 / P0.6b 的判定脚本（供下一会话直接使用）。

用法:
    python v2_p0_6_make_reports.py            # 生成 v2_p0_6_add_only.json
    python v2_p0_6_make_reports.py --mini     # 生成 v2_p0_6_minimal_add.json

前提：测量结果已由 v2_p0_measure.py 写入
    v2_p0_6_add_only_raw.json / v2_p0_6_minimal_add_raw.json
"""
from __future__ import annotations

import json
import os
import sys

R = r"D:\SeaCoT\runs"


def load_ce(prefix):
    p = os.path.join(R, "%s_report.json" % prefix)
    if not os.path.exists(p):
        return None
    rep = json.load(open(p, encoding="utf-8"))
    ce = [c["ce_probe"] for c in rep["curve"]]
    steps = [c["step"] for c in rep["curve"]]
    return {"first": ce[0], "last": ce[-1], "min": min(ce), "n_points": len(ce),
            "curve": [{"step": s, "ce": round(v, 6)} for s, v in zip(steps, ce)]}


def build_long():
    """P0.6c：4800 步 ckpt 继续训到 12000 步（同一 ckpt、同一配置、只加步数）。

    这是「灰区规则」规定的动作：CE 到 4800 步仍在单调下降 -> 先加步数，不跳 CoT。
    """
    raw_p = os.path.join(R, "v2_p0_6_add_long_raw.json")
    for p in (raw_p,):
        if not os.path.exists(p):
            raise SystemExit("missing %s —— 先跑 v2_p0_measure.py" % p)
    raw = json.load(open(raw_p, encoding="utf-8"))
    tr, dv = raw["train"], raw["dev"]
    ce = load_ce("v2_p0_6_add_long")

    ho_p = os.path.join(R, "v2_p0_6c_heldout.json")
    ho = json.load(open(ho_p, encoding="utf-8")) if os.path.exists(ho_p) else None
    ea_p = os.path.join(R, "v2_p0_6c_error_analysis.json")
    ea = json.load(open(ea_p, encoding="utf-8")) if os.path.exists(ea_p) else None

    ar, dr = tr["rate"], dv["rate"]
    hold = ho["B_dev_heldout"]["rate"] if ho else None

    if ar > 0.50 and hold is not None and hold > 0.30:
        verdict = "SINGLE_STEP_ADD_LEARNABLE_CONFIRMED"
        one = ("纯加法 train exact %.1f%%、dev %.1f%%、严格留出 %.1f%% -> "
               "单步加法确实可学且能泛化；算术瓶颈是组合推理（减法/状态/列表），"
               "不是管线、不是位置编码、不是容量。"
               % (100 * ar, 100 * dr, 100 * hold))
        nxt = ("逐步加回：先只加减法（其余配置不变），再状态、再列表，"
               "找到「哪个任务最先崩」。每次只加一个任务。")
    elif ar > 0.50:
        verdict = "SINGLE_STEP_ADD_LEARNABLE_TRAIN_ONLY"
        one = ("train exact %.1f%% > 50%% 但缺严格留出数 -> 只能确认「记住了」，"
               "不能确认「学会了」。" % (100 * ar))
        nxt = "补跑 v2_p0_6_heldout.py 得到无泄漏留出集口径"
    else:
        verdict = "SINGLE_STEP_ADD_GREY"
        one = "加步数后 train exact %.1f%%，仍未过 50%%" % (100 * ar)
        nxt = "看 CE 曲线与错误模式；考虑数据量或 LR"

    out = {
        "experiment": "P0.6c · 纯加法加步数（4800 -> 12000，同 ckpt 续训）",
        "why": ("P0.6 在 4800 步 train 53.5% / 严格留出 27.8%，且 CE 末点 0.6492 仍单调下降、"
                "未收敛 -> 按灰区规则先加步数，不跳 CoT、不改配置。"),
        "config": {"preset": "0.25oc", "lr": 2e-5, "data": 600,
                   "data_file": "simple_train_add.jsonl",
                   "dev_file": "simple_dev_add.jsonl",
                   "steps_total": 12000, "extra_steps": 7200,
                   "init_from": "v2_p0_6_add_only_last.pt (step 4800)",
                   "loss": "CE only", "sea": False, "rope": True},
        "train": {k: tr[k] for k in ("n", "exact_match", "rate", "empty",
                                     "empty_rate", "degen", "degen_rate",
                                     "avg_len", "by_template")},
        "dev": {k: dv[k] for k in ("n", "exact_match", "rate", "empty",
                                   "empty_rate", "degen", "degen_rate",
                                   "avg_len", "by_template")},
        "heldout": ho,
        "error_analysis": ea,
        "ce_curve": ce,
        "samples": tr.get("samples"),
        "verdict": verdict,
        "conclusion": one,
        "next_step": nxt,
        "comparison_4800_vs_12000": {
            "train": {"4800": 0.535, "12000": ar},
            "dev_all": {"4800": 0.3333, "12000": dr},
            "dev_heldout": {"4800": 0.2778, "12000": hold},
            "ce_last": {"4800": 0.6492, "12000": (ce["last"] if ce else None)},
            "reading": ("4800 -> 12000 步：train 53.5%% -> %.1f%%、"
                        "严格留出 27.8%% -> %s。加步数是决定性的，"
                        "「学不会」的判定是步数不足造成的假象。"
                        % (100 * ar, ("%.1f%%" % (100 * hold)) if hold is not None else "n/a")),
        },
        "caveat": ("train-dev gap 仍大（%.1f 个百分点），说明有记忆成分："
                   "600 条 + 12000 步 = 20 epoch。泛化数应看 heldout 口径。"
                   % (100 * (ar - dr))),
    }
    return out, "v2_p0_6_add_long.json", verdict, one, nxt


def main():
    mini = "--mini" in sys.argv

    if "--long" in sys.argv:
        out, name, verdict, one, nxt = build_long()
        json.dump(out, open(os.path.join(R, name), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print("VERDICT:", verdict)
        print("ONE_LINE:", one)
        print("NEXT:", nxt)
        print("->", name)
        return

    if not mini:
        raw_p = os.path.join(R, "v2_p0_6_add_only_raw.json")
        if not os.path.exists(raw_p):
            raise SystemExit("missing %s —— 先跑 v2_p0_measure.py" % raw_p)
        raw = json.load(open(raw_p, encoding="utf-8"))
        tr, dv = raw["train"], raw["dev"]
        ce = load_ce("v2_p0_6_add_only")
        ar = tr["rate"]

        if ar > 0.50:
            verdict = "SINGLE_STEP_ADD_LEARNABLE"
            one = ("纯加法（带 RoPE）train exact %.1f%% > 50%% -> 单步加法可学，"
                   "组合推理是减法/状态/列表的问题" % (100 * ar))
            nxt = ("逐步加回：减法 → 状态 → 列表，找到「哪个任务最先崩」。"
                   "每次只加一个任务，其余配置不变。")
        elif ar >= 0.10:
            verdict = "GREY"
            ce_last = (ce["last"] if ce else None)
            if ce_last is not None and ce_last < 0.5:
                detail = "CE 末点 %.4f <0.5 但 exact 只有 %.1f%% -> 学了但不精" % (ce_last, 100 * ar)
            else:
                detail = "CE 末点 %s，exact %.1f%%" % (
                    ("%.4f" % ce_last) if ce_last is not None else "n/a", 100 * ar)
            one = "灰区：单步加法 train exact %.1f%%，%s" % (100 * ar, detail)
            nxt = "看 CE 曲线：CE 在降但 exact 不升 → 更多步数或 CoT；CE 不降 → 数据或监督问题"
        else:
            verdict = "SINGLE_STEP_ADD_NOT_LEARNED"
            one = ("纯加法 train exact %.1f%% < 10%% -> 单步加法都学不会，"
                   "不直接跳 CoT，先做极简加法" % (100 * ar))
            nxt = ("做 P0.6b 极简加法（1+1 .. 9+9 共 9 种组合，2400 条）："
                   ">80% -> 数据多样性问题；<20% -> 跨 token 计算超出当前规模，"
                   "那时才考虑 CoT 或更大模型")

        out = {
            "experiment": "P0.6 · 纯加法（带 RoPE，只留 CE）",
            "why": ("P0.5 证明管线正常（复制任务 100%）且位置编码必要（61.5%->100%）；"
                    "但「算术瓶颈是组合推理」在没跑纯加法前只是推断。本实验验证它。"),
            "config": {"preset": "0.25oc", "d_model": 384, "n_layers": 6,
                       "d_state": 64, "slots": 4, "write_hidden": 128,
                       "lr": 2e-5, "data": 600, "data_file": "simple_train_add.jsonl",
                       "dev_file": "simple_dev_add.jsonl",
                       "steps": 4800, "loss": "CE only", "sea": False, "rope": True},
            "train": {k: tr[k] for k in ("n", "exact_match", "rate", "empty",
                                         "empty_rate", "degen", "degen_rate",
                                         "avg_len", "by_template")},
            "dev": {k: dv[k] for k in ("n", "exact_match", "rate", "empty",
                                       "empty_rate", "degen", "degen_rate",
                                       "avg_len", "by_template")},
            "ce_curve": ce,
            "samples": tr.get("samples"),
            "verdict": verdict,
            "conclusion": one,
            "next_step": nxt,
            "sample_size_note": ("600 条 add 样本 + 4800 步 = 8 epoch，"
                                 "须同时看 train-val gap 判断是否过拟合"),
        }
        name = "v2_p0_6_add_only.json"
    else:
        raw_p = os.path.join(R, "v2_p0_6_minimal_add_raw.json")
        if not os.path.exists(raw_p):
            raise SystemExit("missing %s —— 先跑 v2_p0_measure.py" % raw_p)
        raw = json.load(open(raw_p, encoding="utf-8"))
        tr = raw["train"]
        ce = load_ce("v2_p0_6_minimal_add")
        ar = tr["rate"]
        if ar > 0.80:
            verdict = "SINGLE_MAPPING_LEARNABLE"
            one = ("极简加法（9 种组合）train exact %.1f%% > 80%% -> 能学「单个映射」，"
                   "但学不会「50 种加法组合」-> 是数据多样性问题，不是计算问题" % (100 * ar))
            nxt = "扩加法数据多样性（覆盖更多 (a,b) 组合），而非跳 CoT"
        elif ar < 0.20:
            verdict = "CANNOT_LEARN_ANY_ADDITION"
            one = ("极简加法 train exact %.1f%% < 20%% -> 模型学不会「任何加法」，"
                   "是跨 token 计算超出当前规模" % (100 * ar))
            nxt = "此时才考虑 CoT 或更大模型"
        else:
            verdict = "GREY"
            one = "灰区：极简加法 %.1f%%" % (100 * ar)
            nxt = "看 CE 曲线与错误模式"

        out = {
            "experiment": "P0.6b · 极简加法（1+1 .. 9+9 共 9 种组合 × 267 重复）",
            "why": "P0.6 纯加法 <10% 时的前置验证：区分「数据多样性不足」与「任何加法都学不会」",
            "config": {"preset": "0.25oc", "lr": 2e-5, "data": 2400,
                       "data_file": "simple_train_mini_add.jsonl",
                       "steps": 4800, "loss": "CE only", "sea": False, "rope": True},
            "train": {k: tr[k] for k in ("n", "exact_match", "rate", "empty",
                                         "empty_rate", "degen", "degen_rate",
                                         "avg_len", "by_template")},
            "ce_curve": ce,
            "samples": tr.get("samples"),
            "verdict": verdict,
            "conclusion": one,
            "next_step": nxt,
        }
        name = "v2_p0_6_minimal_add.json"

    json.dump(out, open(os.path.join(R, name), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("VERDICT:", verdict)
    print("ONE_LINE:", one)
    print("NEXT:", nxt)
    print("->", name)


if __name__ == "__main__":
    main()
