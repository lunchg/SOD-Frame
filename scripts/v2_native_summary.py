"""V3.0 原生框架预研：三个组件的测量与汇总

组件①：无 FFN 主干（每层插海流块）      runs/v2_native_1_no_ffn.json
组件②：OC→OC 直连（64->64，跳过 H）     runs/v2_native_2_oc_direct.json
组件③：VQ 隐空间编码（不训练）           runs/v2_native_3_vq_latent.json（另脚本产出）
汇总：runs/v2_native_summary.json

判据（用户 2026-12-01 定）：
  ① exact-match 掉 <10pp（vs P0.12 的 89.6% -> >79.6%）
  ② exact-match 掉 <5pp（>84.6%）且显存峰值降 >50%
  ③ 码本利用率 >70%，语法错误率 <5%

★ 必须同时报「配对基线」★
  P0.12 的 89.6% 是「65600 行 / 100000 步 / 四任务」训出来的；
  本轮三组件是「20300 行 / 4000 步 / 单任务」，预算差 25 倍。
  直接拿 89.6% 当基准会把「训练不足」误判成「架构退化」。
  因此额外跑同预算（4000 步、同数据）的纯 Transformer 基线做**配对对照**，
  以「配对差值」为主要判据，同时如实给出「vs 89.6%」的原始差值。
"""
from __future__ import annotations

import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

TMPL = "计算 %d + %d。只输出数字。"
N_EVAL = 200
P012_ADD = 0.896          # P0.12 加法 7 模板均值

RUNS_DEF = [
    ("base_10k", "v2_native_0_base", "纯 Transformer 基线（10000 步）"),
    ("base_4k", "v2_native0b_base4k", "纯 Transformer 基线（4000 步，配对基线）"),
    ("no_ffn_4k", "v2_native1b_noffn4k", "组件① 无 FFN + 每层海流（4000 步）"),
    ("oc_direct_4k", "v2_native2b_direct4k", "组件② OC→OC 直连（4000 步）"),
]


def load_engine(ckpt_path, tokenizer_ckpt):
    """按 ckpt 自带的 cfg 重建模型（支持 no_ffn / sea_all / state_direct），
    tokenizer 借用任意一个基础 ckpt 的 encode/decode。"""
    from types import SimpleNamespace
    import sod_layer as SL
    blob = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    cfg = SimpleNamespace(**blob["cfg"])
    model = SL.SODModel(cfg).cuda()
    missing, unexpected = model.load_state_dict(blob["model"], strict=False)
    if unexpected:
        print("    [warn] unexpected keys:", len(unexpected))
    model.eval()
    eng = D.Engine(tokenizer_ckpt)      # 只为拿 vocab/eos 的 encode/decode
    eng.model = model
    return eng


def gen(eng, prompt, max_new=16):
    with torch.no_grad():
        cur = list(eng.encode(prompt) + [eng.eos])
        out = []
        for _ in range(max_new):
            lg = eng.model(torch.tensor([cur], device="cuda"))
            nx = int(lg[0, -1].argmax())
            if nx == eng.eos:
                break
            out.append(nx)
            cur.append(nx)
    return eng.decode(out).strip()


def eval_add(ckpt, pairs, tokenizer_ckpt):
    eng = load_engine(ckpt, tokenizer_ckpt)
    hit = 0
    for (a, b) in pairs:
        if gen(eng, TMPL % (a, b)) == str(a + b):
            hit += 1
    return {"n": len(pairs), "exact": hit, "rate": round(hit / len(pairs), 4)}


def report_of(prefix):
    p = os.path.join(RUNS, "%s_report.json" % prefix)
    if not os.path.exists(p):
        return {}
    return json.load(open(p, encoding="utf-8"))


def main():
    all_pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    rng = random.Random(20261206)
    pairs = rng.sample(all_pairs, N_EVAL)

    # tokenizer 借一个能正常加载的基础 ckpt（纯 Transformer）
    tok_ckpt = os.path.join(RUNS, "v2_native0b_base4k_last.pt")
    if not os.path.exists(tok_ckpt):
        tok_ckpt = os.path.join(RUNS, "v2_p0_12_list_minimal_last.pt")
    results = {}
    for key, prefix, desc in RUNS_DEF:
        ck = os.path.join(RUNS, "%s_last.pt" % prefix)
        if not os.path.exists(ck):
            print("%-14s 缺 ckpt，跳过" % key)
            continue
        r = eval_add(ck, pairs, tok_ckpt)
        rep = report_of(prefix)
        cfg = rep.get("cfg", {})
        results[key] = {
            "desc": desc, "ckpt": os.path.basename(ck),
            "steps": rep.get("steps"), "exact_match_rate": r["rate"],
            "exact_match": r["exact"], "n": r["n"],
            "ce_last": round(rep["curve"][-1]["ce_probe"], 4) if rep.get("curve") else None,
            "peak_mem_GB": rep.get("peak_mem_GB"),
            "params_M": rep.get("params_M"),
            "flags": {"no_ffn": cfg.get("no_ffn"), "sea_all": cfg.get("sea_all"),
                      "state_direct": cfg.get("state_direct"),
                      "no_sea": cfg.get("no_sea")},
        }
        print("%-14s exact %.1f%%  CE %s  显存 %sGB  参数 %sM"
              % (key, 100 * r["rate"], results[key]["ce_last"],
                 results[key]["peak_mem_GB"], results[key]["params_M"]))

    base4k = results.get("base_4k", {}).get("exact_match_rate")
    base10k = results.get("base_10k", {}).get("exact_match_rate")
    nf = results.get("no_ffn_4k", {}).get("exact_match_rate")
    od = results.get("oc_direct_4k", {}).get("exact_match_rate")

    def mk(comp_key, drop_criterion, mem_criterion=None):
        r = results.get(comp_key)
        if not r:
            return None
        out = {
            "experiment": r["desc"], "config": r["flags"],
            "exact_match_rate": r["exact_match_rate"],
            "ce_last": r["ce_last"], "peak_mem_GB": r["peak_mem_GB"],
            "params_M": r["params_M"], "steps": r["steps"],
            "vs_P0_12_raw": {
                "baseline": P012_ADD,
                "drop_pp": round(100 * (P012_ADD - r["exact_match_rate"]), 1),
                "note": ("P0.12 是 65600 行/100000 步/四任务；本轮 20300 行/4000 步/单任务，"
                         "预算差 25 倍，直接比较会把「训练不足」误判成「架构退化」"),
            },
            "paired_baseline": None,
        }
        if base4k is not None:
            out["paired_baseline"] = {
                "baseline_exact": base4k,
                "delta_pp": round(100 * (r["exact_match_rate"] - base4k), 1),
                "note": "同数据同步数（4000 步）的纯 Transformer 基线，这才是可比对照",
            }
        b10 = results.get("base_10k", {})
        if b10 and r["peak_mem_GB"] and b10.get("peak_mem_GB"):
            out["memory_vs_10k_baseline"] = {
                "base_gb": b10["peak_mem_GB"], "this_gb": r["peak_mem_GB"],
                "drop_pct": round(100 * (1 - r["peak_mem_GB"] / b10["peak_mem_GB"]), 1),
                "note": ("B=1 + 小模型时显存峰值主要被 CUDA context 占住（基线已只有 0.23GB），"
                         "这个数不是激活显存的可靠度量"),
            }
        out["criterion"] = drop_criterion
        return out

    o1 = mk("no_ffn_4k", {"raw": "exact-match >79.6%（对比 P0.12 89.6% 掉<10pp）",
                          "paired": "相对 4000 步基线掉 <10pp"})
    o2 = mk("oc_direct_4k", {"raw": "exact-match >84.6%（掉<5pp）且显存峰值降>50%",
                             "paired": "相对 4000 步基线掉 <5pp"})

    # 判据判定
    # ★ 地板效应保护：若配对基线的 exact-match 本身低于 30%，比较就无从谈起
    #   （两者都在地板附近，「掉 <10pp」会被 trivial 满足，产生假阳性）
    FLOOR = 0.30
    floor_hit = base4k is not None and base4k < FLOOR

    if o1:
        o1["passed_raw"] = o1["exact_match_rate"] > 0.796
        o1["passed_paired"] = (base4k is not None and
                               (base4k - o1["exact_match_rate"]) * 100 < 10)
        if floor_hit:
            o1["verdict"] = "INCONCLUSIVE_FLOOR"
            o1["floor_note"] = (
                "配对基线只有 %.1f%%（<30%%），两者都在地板附近；"
                "「掉<10pp」被 trivial 满足，不能据此判定架构可用。"
                % (100 * base4k))
        else:
            o1["verdict"] = ("WORTH_V3" if o1["passed_paired"] else "NOT_WORTH_V3")
    if o2:
        o2["passed_raw"] = o2["exact_match_rate"] > 0.846
        mem = o2.get("memory_vs_10k_baseline", {}).get("drop_pct")
        o2["passed_mem"] = (mem is not None and mem > 50)
        o2["passed_paired"] = (base4k is not None and
                               (base4k - o2["exact_match_rate"]) * 100 < 5)
        if floor_hit:
            o2["verdict"] = "INCONCLUSIVE_FLOOR"
            o2["floor_note"] = ("配对基线只有 %.1f%%（<30%%），无法判定；"
                                "且显存降幅 %s%% 未达 >50%%。" % (100 * base4k, mem))
        else:
            o2["verdict"] = ("WORTH_V3" if (o2["passed_paired"] and o2["passed_mem"])
                             else "NEEDS_MORE_EVIDENCE")

    vq = None
    p3 = os.path.join(RUNS, "v2_native_3_vq_latent.json")
    if os.path.exists(p3):
        vq = json.load(open(p3, encoding="utf-8"))
        vq["caveats"] = [
            ("码本利用率 100%% 是构造使然：latent 数 %d > 码本数 %d，"
             "每个码本平均只承载 %.1f 个 latent，谈不上压缩。"
             % (vq["config"]["latents"], vq["config"]["actual_codebook"],
                vq["config"]["latents"] / vq["config"]["actual_codebook"])),
            "语法错误率 0% 只说明解码串形如 数字,数字，不说明语义正确；需另测解码准确率。",
            "投影矩阵是固定随机正交，码本由 k-means 从数据拟合 —— 属「编码」，但需注意与「训练」的边界。",
        ]
        vq["verdict"] = "VQ_LATENT_OK_BUT_TRIVIAL"

    summary = {
        "experiment": "V3.0 原生框架预研汇总（三组件，小规模验证）",
        "scope": ("三个组件都是「小规模验证」，不是完整训练；"
                  "P0.14 暂停中，数据集与 ckpt 保留，回来继续 L6/L7"),
        "budget_deviation": {
            "planned": "每个组件 10000 步，预计 10-15 分钟",
            "actual": ("海流块每步开销约为纯 Transformer 的 3-6 倍（组件①6 层海流），"
                       "10000 步实测需 50-60 分钟，超出预算；"
                       "改为 4000 步配对对照，并保留已完成的 10000 步纯基线作参考"),
        },
        "results": results,
        "component1_no_ffn": o1,
        "component2_oc_direct": o2,
        "component3_vq": vq,
        "verdict": None,
    }

    # 一句话结论
    worth = []
    if o1 and o1.get("verdict") == "WORTH_V3":
        worth.append("①无 FFN+每层海流（配对不掉分）")
    if o2 and o2.get("verdict") == "WORTH_V3":
        worth.append("②OC→OC 直连（配对不掉分且省显存）")
    if vq and vq.get("passed", {}).get("utilization") and vq.get("passed", {}).get("syntax"):
        worth.append("③VQ 隐空间编码（利用率与语法均达标）")
    summary["verdict"] = {
        "worth_v3": worth,
        "floor_effect": floor_hit,
        "one_line": ("值得进 V3.0：" + "、".join(worth)) if worth
                    else ("本轮无法判定：训练预算不足导致地板效应"
                          "（配对基线 exact-match 仅 %.1f%%），"
                          "海流块每步开销是纯 Transformer 的 3-6 倍，"
                          "10-15 分钟跑不完 10000 步。建议先解决速度问题再重判。"
                          % (100 * base4k) if floor_hit else
                          "三个组件都没有足够证据进 V3.0"),
    }

    json.dump(summary, open(os.path.join(RUNS, "v2_native_summary.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
    if o1:
        json.dump(o1, open(os.path.join(RUNS, "v2_native_1_no_ffn.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)
    if o2:
        json.dump(o2, open(os.path.join(RUNS, "v2_native_2_oc_direct.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    if o1:
        print("① 无 FFN：exact %.1f%% | 配对基线 %.1f%% | 配对差 %+.1fpp | 判定 %s"
              % (100 * o1["exact_match_rate"], 100 * base4k,
                 o1["paired_baseline"]["delta_pp"], o1["verdict"]))
    if o2:
        print("② OC直连：exact %.1f%% | 配对差 %+.1fpp | 显存降 %s%% | 判定 %s"
              % (100 * o2["exact_match_rate"],
                 o2["paired_baseline"]["delta_pp"],
                 o2.get("memory_vs_10k_baseline", {}).get("drop_pct"),
                 o2["verdict"]))
    if vq:
        print("③ VQ：利用率 %.1f%% | 语法错误 %.1f%%"
              % (100 * vq["results"]["codebook_utilization"],
                 100 * vq["results"]["syntax_error_rate"]))
    print("结论:", summary["verdict"]["one_line"])
    print("-> v2_native_1_no_ffn.json / v2_native_2_oc_direct.json / v2_native_summary.json")


if __name__ == "__main__":
    main()
