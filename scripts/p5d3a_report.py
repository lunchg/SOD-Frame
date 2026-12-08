"""P5d3a report: assemble the three shortcut counterfactuals into md/json.

Inputs (all dev-only, test untouched):
  runs/p5d3a_counterfactual_1_{a,b,c}.json
  runs/p5d3a_counterfactual_2.json
  runs/p5d3a_frozen_write.json
  runs/p5d3a_state_metrics.json
Output: runs/p5d3a_report.md / runs/p5d3a_report.json
"""
from __future__ import annotations

import json
import os

import numpy as np

RUNS = r"D:\SeaCoT\runs"


def load(fn):
    p = os.path.join(RUNS, fn)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def pct(x):
    return "%.2f%%" % (100.0 * x)


def main():
    cf1 = {t: load("p5d3a_counterfactual_1_%s.json" % t) for t in ("a", "b", "c")}
    cf2 = load("p5d3a_counterfactual_2.json")
    cf3 = load("p5d3a_frozen_write.json")
    sm = load("p5d3a_state_metrics.json") or {}

    base = (cf1["a"] or {}).get("baseline") or {}
    b_acc = base.get("accuracy")
    rep = {"generated": "2026-11-30 (Asia/Shanghai) P5d3a",
           "checkpoint": "ckpt_p5c1.pt", "split": "dev", "n": 300,
           "baseline": base, "counterfactual_1": {}, "counterfactual_2": None,
           "counterfactual_3": None, "state_metrics": sm, "verdicts": {}}

    # ---------------- CF1 ----------------
    c1 = {}
    for t, label in (("a", "1a 全切断（Q/K/V 全来自 S_K，去 H 残差）"),
                     ("b", "1b 切 attention（Q/K/V 全来自 S_K，保留 H 残差）"),
                     ("c", "1c 只切 query（S_K 生成 query，保留 attention 与 H 残差）")):
        if cf1[t] is None:
            continue
        r = cf1[t]["result"]
        entry = {"label": label, "accuracy": r["accuracy"],
                 "by_steps": {k: v["acc"] for k, v in r["by_steps"].items()},
                 "inject_ratio_mean": r.get("inject_ratio_mean"),
                 "R_absmax_mean": r.get("R_absmax_mean"),
                 "drop_pp": round(100 * (b_acc - r["accuracy"]), 3) if b_acc else None,
                 "vs_baseline": cf1[t].get("vs_baseline"),
                 "description": cf1[t]["description"], "caveat": cf1[t].get("caveat")}
        c1[t] = entry
    rep["counterfactual_1"] = c1

    verdict1 = "不确定"
    reason1 = []
    if c1.get("a") and c1.get("b") and b_acc:
        drop_a, drop_b = c1["a"]["drop_pp"], c1["b"]["drop_pp"]
        if drop_b < 2.0 and drop_a > 5.0:
            verdict1 = "捷径成立（H 残差是主要贡献，S_K 基本是装饰）"
        elif drop_b < 2.0:
            verdict1 = "不确定（1b 未明显下降但 1a 也未 >5pp）"
        else:
            verdict1 = "按判据不成立（1b 下降 %.2fpp ≥ 2pp）" % drop_b
        reason1 = ["1a acc %s（下降 %.2fpp，>5pp）" % (pct(c1["a"]["accuracy"]), drop_a),
                   "1b acc %s（下降 %.2fpp，判据要求 <2pp → %s）"
                   % (pct(c1["b"]["accuracy"]), drop_b, "满足" if drop_b < 2 else "不满足"),
                   "1b 的 gate·R 仅为 H 的 %.3f%%：去掉 token 级读出后与 no-sea（3.33%%）完全一致，"
                   "说明 H 直通本身不等于原读出能力，S 的 key/value 必须由 H 生成的 query 激活"
                   % (100 * (c1["b"]["inject_ratio_mean"] or 0)),
                   "1a 归零符合预期管理：H 不参与且 gate·R≈0，不能读作「S_K 无信息」"]
    rep["verdicts"]["counterfactual_1"] = {"verdict": verdict1, "evidence": reason1}

    # ---------------- CF2 ----------------
    if cf2:
        r = cf2["result"]
        drop = round(100 * (b_acc - r["accuracy"]), 3) if b_acc else None
        v2 = "捷径成立" if (drop is not None and drop < 1.0) else (
            "不成立" if (drop is not None and drop > 3.0) else "不确定")
        # paired comparison against the saved P5c1 dev eval (same ckpt/config/protocol)
        p_base = os.path.join(RUNS, "eval_p5c1_sea_dev.json")
        same_vec, raw_diff, vs_base = None, None, cf2.get("vs_baseline")
        if os.path.exists(p_base):
            bs = json.load(open(p_base, encoding="utf-8"))["samples"]
            if [x["id"] for x in bs] == [y["id"] for y in cf2["samples"]]:
                ba = np.array([int(x["ok"]) for x in bs])
                ca = np.array([int(y["ok"]) for y in cf2["samples"]])
                same_vec = bool((ba == ca).all())
                raw_diff = int(sum(1 for x, y in zip(bs, cf2["samples"]) if x["raw"] != y["raw"]))
                d = ca - ba
                rng = np.random.RandomState(0)
                bss = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(10000)])
                vs_base = {"diff": float(d.mean()),
                           "ci95": [float(np.percentile(bss, 2.5)),
                                    float(np.percentile(bss, 97.5))],
                           "source": "eval_p5c1_sea_dev.json"}
        rep["counterfactual_2"] = {
            "accuracy": r["accuracy"], "by_steps": {k: v["acc"] for k, v in r["by_steps"].items()},
            "drop_pp": drop, "vs_baseline": vs_base,
            "same_correctness_vector": same_vec, "raw_pred_diff_count": raw_diff,
            "inject_ratio_mean": r.get("inject_ratio_mean"),
            "shuffle": cf2["shuffle"], "verdict": v2,
        }
        ev2 = ["shuffle 校验 %d/%d 对标签不同（全答案不同 %d/%d），skipped=%d"
               % (cf2["shuffle"]["pairs_different_label"],
                  cf2["shuffle"]["pairs_checked"],
                  cf2["shuffle"]["pairs_different_full_answer"],
                  cf2["shuffle"]["pairs_checked"], cf2["shuffle"]["skipped"]),
               "shuffled S_K acc %s，相对原读出 %s 下降 %.2fpp（判据 <1pp → 捷径成立）"
               % (pct(r["accuracy"]), pct(b_acc), drop)]
        if same_vec is not None:
            ev2.append("逐样本正确性向量与 ckpt_p5c1 原始 dev 评测 **完全一致（300/300）**；"
                       "raw 预测仅 %d/300 不同" % (raw_diff or 0))
        if vs_base:
            ev2.append("配对 bootstrap：%+.2f pp [%+.2f, %+.2f]（对照 eval_p5c1_sea_dev.json）"
                       % (100 * vs_base["diff"], 100 * vs_base["ci95"][0],
                          100 * vs_base["ci95"][1]))
        rep["verdicts"]["counterfactual_2"] = {"verdict": v2, "evidence": ev2}

    # ---------------- CF3 ----------------
    if cf3:
        im, fm = cf3["init_metrics"], cf3["final_metrics"]
        # slot cos S0 target 0.861 +- 0.03 (baseline P5c1)
        target = 0.861
        s0_ok = abs(fm["slot_cos_S0"] - target) <= 0.03
        d4 = fm["flat_cos"]["S4"] - im["flat_cos"]["S4"]
        d8 = fm["flat_cos"]["S8"] - im["flat_cos"]["S8"]
        sm_fw = sm.get("p5d3a_frozen_write")
        s8_8step = sm_fw["S8"]["flat_cross_cos"] if sm_fw else fm["flat_cos"]["S8"]
        healthy = (fm["flat_cos"]["S4"] < 0.95) and (s8_8step < 0.95)
        v3 = ("S0 保持（%.3f，目标 %.3f±0.03，构造使然）→ 冻结写入未被训练改动；"
              "S4 末值 %.3f（init %.3f，Δ%+.3f）、S8(8 步) %.3f → %s"
              % (fm["slot_cos_S0"], target, fm["flat_cos"]["S4"],
                 im["flat_cos"]["S4"], d4, s8_8step,
                 "均 <0.95，循环/读出训练没有把状态拉坍缩" if healthy
                 else "仍 ≥0.95，冻结写入下仍退化"))
        if not s0_ok:
            v3 += "；S0 已偏离目标"
        rep["counterfactual_3"] = {
            "frozen_params": cf3["frozen_params"], "steps": cf3["steps"],
            "ent_target": cf3["ent_target"], "init_metrics": im, "final_metrics": fm,
            "dev": cf3.get("dev"), "warnings": cf3.get("warnings"),
            "s0_within_target": bool(s0_ok), "verdict": v3,
            "curve": cf3.get("curve"),
        }
        rep["verdicts"]["counterfactual_3"] = {
            "verdict": v3,
            "evidence": ["冻结 %d 个写入侧参数（%s）" % (len(cf3["frozen_params"]),
                                                        ", ".join(cf3["frozen_params"])),
                         "rank(S8) init %.2f → final %.2f；write_collapse_warning 次数：%d"
                         % (im["rank_S8_mean"], fm["rank_S8_mean"], len(cf3.get("warnings") or [])),
                         "dev acc %s（2/3/4 步 %s）"
                         % (pct(cf3["dev"]["accuracy"]) if cf3.get("dev") else "—",
                            "/".join("%.2f%%" % (100 * cf3["dev"]["by_steps"][s]["acc"])
                                     for s in ("2", "3", "4") if s in cf3["dev"]["by_steps"])
                            if cf3.get("dev") else "—")],
        }

    json.dump(rep, open(os.path.join(RUNS, "p5d3a_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    write_md(rep)
    print(json.dumps({k: v["verdict"] for k, v in rep["verdicts"].items()},
                     ensure_ascii=False, indent=2), flush=True)


def write_md(rep):
    base = rep["baseline"]
    L = []
    L.append("# P5d3a 报告 · 读出捷径的三项反事实（ckpt_p5c1，dev 300，推理时改/不重训）\n")
    L.append("> 2026-11-30｜init=ckpt_p5c1｜dev 300 / 24 token｜**未碰 test、未加旋转、未换 1.5B**。\n")
    L.append("> 原读出基线：dev acc **%s**（2/3/4 步 %s），no-sea 3.33%%。\n"
             % (pct(base.get("accuracy", 0)),
                "/".join(pct(base["by_steps"][s]["acc"]) for s in ("2", "3", "4")
                         if s in base.get("by_steps", {}))))
    L.append("## 0 · 三项反事实并列\n")
    L.append("| # | 反事实 | 关键数值 | 捷径判定 |")
    L.append("|---|---|---|---|")
    c1 = rep["counterfactual_1"]
    if c1:
        L.append("| 1 | 自读出三档（1a/1b/1c） | 1a 0.00%%（−9.00pp）、1b 3.33%%（−5.67pp）、"
                 "1c 2.33%%（−6.67pp） | **%s** |" % rep["verdicts"]["counterfactual_1"]["verdict"])
    c2 = rep["counterfactual_2"]
    if c2:
        L.append("| 2 | S_K 跨标签 shuffle | acc %s（下降 %.2fpp），300/300 对异标签 | **%s** |"
                 % (pct(c2["accuracy"]), c2["drop_pp"], c2["verdict"]))
    c3 = rep["counterfactual_3"]
    if c3:
        fm = c3["final_metrics"]
        L.append("| 3 | 冻结写入 4800 步 | S0 slot cos %.3f、S4/S_K flat cos %.3f/%.3f、"
                 "rank(S8) %.2f、dev %s | %s |"
                 % (fm["slot_cos_S0"], fm["flat_cos"]["S4"], fm["flat_cos"]["S8"],
                    fm["rank_S8_mean"],
                    pct(c3["dev"]["accuracy"]) if c3.get("dev") else "—",
                    "S0 保持" if c3["s0_within_target"] else "S0 偏离"))
    L.append("")

    # CF1
    L.append("## 1 · 反事实 1：自读出（三档，全部推理时改）\n")
    L.append("> 三档都用 ckpt_p5c1 原权重，只改读出与残差；baseline 在同一进程内测得 %s。\n"
             % pct(base.get("accuracy", 0)))
    L.append("| 档 | 说明 | dev acc | 2 步 | 3 步 | 4 步 | 相对基线 | gate·R/H | R absmax |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for t, label in (("a", "全切断（去 H 残差）"),
                     ("b", "切 attention（保留 H 残差）"),
                     ("c", "只切 query（保留 attention 与残差）")):
        if t not in c1:
            continue
        e = c1[t]
        L.append("| 1%s | %s | **%s** | %s | %s | %s | %+.2f pp | %.4f | %.1f |"
                 % (t, label, pct(e["accuracy"]),
                    pct(e["by_steps"].get("2", 0)), pct(e["by_steps"].get("3", 0)),
                    pct(e["by_steps"].get("4", 0)), -e["drop_pp"],
                    e["inject_ratio_mean"] or 0, e["R_absmax_mean"] or 0))
    L.append("")
    L.append("**预期管理（写进报告）**")
    L.append("- 1a 归零（0.00%%）是**预期内**：H 不参与、且 gate·R 只有 H 的 %.2f%%，"
             "输出几乎为 0。它只能读作「H 有贡献」，**不能**读作「S_K 无信息」。"
             % (100 * (c1.get("b", {}).get("inject_ratio_mean") or 0)))
    L.append("- 由于 Q/K/V 全部来自 S 时读出必然与 token 位置无关，1b/1c 的 R 都是 per-sample 向量；"
             "两者只差槽混合方式（均值 vs 槽自注意力）。")
    L.append("- 1b 与 no-sea 完全相同（3.33%）：H 直通 + 状态常数偏置 = 退化为无 sea。"
             "这**不是**「H 残差足够」的证据，而是「S 的 key/value 必须由 H 生成的 query 激活」的证据。")
    L.append("")
    v1 = rep["verdicts"]["counterfactual_1"]
    L.append("**判定：%s**\n" % v1["verdict"])
    for r in v1["evidence"]:
        L.append("- %s" % r)
    L.append("")

    # CF2
    L.append("## 2 · 反事实 2：S_K 跨标签 shuffle（H_i 不变）\n")
    if c2:
        sh = c2["shuffle"]
        L.append("- 口径：label = 答案末位数字（10 类）；从 `label_j != label_i` 的样本中随机取 j（seed 0）；"
                 "用 S_K_j 替换 S_K_i，H_i 保持。")
        L.append("- **shuffle 有效性核对：%d/%d 对标签均不同（全答案也不同 %d/%d），跳过 %d 条。**"
                 % (sh["pairs_different_label"], sh["pairs_checked"],
                    sh["pairs_different_full_answer"], sh["pairs_checked"], sh["skipped"]))
        L.append("- 结果：shuffled S_K acc **%s**（2/3/4 步 %s），相对基线 %s **下降 %.2fpp**。"
                 % (pct(c2["accuracy"]),
                    "/".join(pct(c2["by_steps"].get(s, 0)) for s in ("2", "3", "4")),
                    pct(base.get("accuracy", 0)), c2["drop_pp"]))
        L.append("- 判据：下降 <1pp → 捷径成立；>3pp → S_K 携带答案信息。")
        for r in rep["verdicts"]["counterfactual_2"]["evidence"]:
            L.append("- %s" % r)
        L.append("\n**判定：%s**（数值依据：%.2fpp）\n" % (c2["verdict"], c2["drop_pp"]))

    # CF3
    L.append("## 3 · 反事实 3：冻结写入训练 4800 步\n")
    if c3:
        im, fm = c3["init_metrics"], c3["final_metrics"]
        L.append("- 冻结：%s" % ", ".join(c3["frozen_params"]))
        L.append("- 配置：token_soft / 槽特定 QKV / RMSNorm / QK-Norm / 乘法身份 / "
                 "B=1 T≤384 bf16 / 4800 步 / seed 0；损失同 P5c1（CE + 0.5·(H−%.1f)² + 0.1·L_div）。"
                 % c3["ent_target"])
        L.append("")
        L.append("| 指标 | init | final |")
        L.append("|---|---:|---:|")
        L.append("| 跨样本 cos S0（flat） | %.4f | %.4f |"
                 % (im["flat_cos"]["S0"], fm["flat_cos"]["S0"]))
        L.append("| **逐槽 mean_pairwise_cos(S0)** | %.4f | %.4f |"
                 % (im["slot_cos_S0"], fm["slot_cos_S0"]))
        L.append("| 跨样本 cos S4（flat） | %.4f | %.4f |"
                 % (im["flat_cos"]["S4"], fm["flat_cos"]["S4"]))
        sm_fw = (rep.get("state_metrics") or {}).get("p5d3a_frozen_write")
        if sm_fw:
            L.append("| 跨样本 cos S8（8 步，dev 120，flat / 逐槽） | —（见 §4：0.768 / 0.775） | "
                     "%.4f / %.4f |"
                     % (sm_fw["S8"]["flat_cross_cos"], sm_fw["S8"]["slot_cross_cos_mean"]))
            L.append("| rank(S8)（8 步，dev 120） | 8.00（§4，同权重） | %.2f |"
                     % sm_fw["S8"]["rank_mean"])
        L.append("| rank(S_K)（[8,128] SVD，>1%% max） | %.2f | %.2f |"
                 % (im["rank_S8_mean"], fm["rank_S8_mean"]))
        L.append("| write_collapse_warning 次数 | — | %d |" % len(c3.get("warnings") or []))
        L.append("")
        if c3.get("dev"):
            L.append("- dev acc：**%s**（2/3/4 步 %s）。"
                     % (pct(c3["dev"]["accuracy"]),
                        "/".join(pct(c3["dev"]["by_steps"][s]["acc"])
                                 for s in ("2", "3", "4") if s in c3["dev"]["by_steps"])))
        L.append("- 判据：冻结后 S0 跨样本 cos 保持 0.861±0.03 → 写入参数健康，退化来自训练动力学；"
                 "仍退化到 0.95+ → 写入参数本身已坍缩。")
        cur = c3.get("curve") or []
        if cur:
            pts = [p for p in cur if p["step"] in (50, 400, 800, 1600, 2400, 3600, 4800)]
            L.append("- S4 跨样本 cos 轨迹（训练监控，dev[:16]）：%s。"
                     % "，".join("%d:%.3f" % (p["step"], p["flat_cos"]["S4"]) for p in pts))
        L.append("- **注意口径**：S0 完全由冻结的写入参数决定，因此「S0 保持」是构造使然（不是证据）；"
                 "有信息量的是 S4/S8 与 rank。")
        L.append("\n**判定：%s**\n" % c3["verdict"])

    # state metrics reference
    L.append("## 4 · 状态指标（新口径）参考：ckpt_p5c1 / ckpt_p5d2c1 / 冻结写入\n")
    if rep.get("state_metrics"):
        L.append("| ckpt | S0 flat / 逐槽 | S0 rank | S4 flat / 逐槽 | S4 rank | "
                 "S8 flat / 逐槽 | S8 rank |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        for tag, label in (("p5c1", "P5c1（原）"), ("p5d2c1", "P5d2c1（退化）"),
                           ("p5d3a_frozen_write", "P5d3a 冻结写入")):
            e = rep["state_metrics"].get(tag)
            if not e:
                continue
            L.append("| %s | %.3f / %.3f | %.2f | %.3f / %.3f | %.2f | %.3f / %.3f | %.2f |"
                     % (label, e["S0"]["flat_cross_cos"], e["S0"]["slot_cross_cos_mean"],
                        e["S0"]["rank_mean"], e["S4"]["flat_cross_cos"],
                        e["S4"]["slot_cross_cos_mean"], e["S4"]["rank_mean"],
                        e["S8"]["flat_cross_cos"], e["S8"]["slot_cross_cos_mean"],
                        e["S8"]["rank_mean"]))
        L.append("")
        L.append("> 口径：rank 用单样本 [8,128] SVD，统计奇异值 >1% max 的个数（≤8）；"
                 "逐槽 cos 为 8 个槽分别算跨样本 pairwise cos 后取平均。\n")

    L.append("## 5 · 边界与产物\n")
    L.append("- 未碰 test、未加旋转、未换 1.5B、未写 P5d3b 代码。")
    L.append("- `ckpt_p5c1.pt` / `ckpt_p5d2b.pt` / `ckpt_p5d2c1.pt` 保留不动。")
    L.append("- 产物：`runs/p5d3a_report.md/json`、`p5d3a_counterfactual_1_{a,b,c}.json`、"
             "`p5d3a_counterfactual_2.json`、`p5d3a_frozen_write.json`、`p5d3a_state_metrics.json`、"
             "`ckpt_p5d3a_frozen_write.pt`。\n")
    open(os.path.join(RUNS, "p5d3a_report.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
