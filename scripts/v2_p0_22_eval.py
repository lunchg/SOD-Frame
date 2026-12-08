"""P0.22 评估：T6 拆层 / 长锚点 / 跨 chunk，只训读出 vs 全参对照，阈值判定。

输入 ckpt（四条训练臂 + pre）：
  pre        = v2_p0_21_arm1_last.pt
  t6_ro      = v2_p0_22_t6_ro_last.pt        （list 数据，只训 wo_r）
  t6_full    = v2_p0_22_t6_full_last.pt      （list 数据，全参）
  cc_ro      = v2_p0_22_cc_ro_last.pt        （跨 chunk 数据，只训 wo_r）
  cc_full    = v2_p0_22_cc_full_last.pt      （跨 chunk 数据，全参）

产物：v2_p0_22_{readout_extension,t6_decompose,long_anchor,cross_chunk}.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import statistics
import sys

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_20_eval as W   # noqa: E402
V = W.V

_s = importlib.util.spec_from_file_location("E15", os.path.join(
    r"D:\SeaCoT\scripts", "v2_p0_15_eval.py"))
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)

SEED = 20261226
INS_PREFIX2 = E.INS_PREFIX % 2


def boot_ci(a, b, n=1000, seed=SEED):
    m = min(len(a), len(b))
    a, b = a[:m], b[:m]
    rng = random.Random(seed)
    d = sorted(sum(b[i] - a[i] for i in rng.choices(range(m), k=m)) / m
               for _ in range(n))
    return [round(d[int(0.025 * n)], 4), round(d[int(0.975 * n)], 4)]


def t6_decompose(m):
    """T6 插入问句式：操作识别 vs 列表取值。"""
    eng = V.Eng(m)
    rng = random.Random(SEED)
    pairs = rng.sample([(a, b) for a in range(1, 51) for b in range(1, 51)], 60)
    op_hit = val_hit = seq_hit = 0
    elem_ok = elem_n = 0
    rows = []
    for (a, b) in pairs:
        x, y, z, w = E.legal(a, b)
        gold, gold_list = E.list_answer("ins", 2, x, y, z, w)
        pred = E.gen(eng, E.list_prompt("ins", 2, E.HELDOUT_TAILS["T6"], x, y, z, w))
        op = int(INS_PREFIX2 in pred)
        part = E.split_list_part(pred, "ins")
        val = int(part == gold_list)
        seq = int(pred == gold)
        g_e = [t for t in gold_list.split(",") if t]
        p_e = [t for t in part.split(",") if t]
        elem_ok += sum(1 for i, t in enumerate(g_e) if i < len(p_e) and p_e[i] == t)
        elem_n += len(g_e)
        op_hit += op
        val_hit += val
        seq_hit += seq
        if len(rows) < 8:
            rows.append({"gold": gold, "pred": pred, "op": op, "value": val})
    n = len(pairs)
    return {"n": n,
            "op_recognition_rate": round(op_hit / n, 4),
            "list_value_rate": round(val_hit / n, 4),
            "seq_exact_rate": round(seq_hit / n, 4),
            "element_accuracy": round(elem_ok / max(1, elem_n), 4),
            "samples": rows}


def long_anchor(m):
    r16, _ = V.load_anchors()
    out = {}
    for tier, name in ((8, "166"), (16, "299"), (28, "499")):
        sub = [x for x in r16 if x["tier"] == tier][:30]
        preds = [V.gen_state(m, x["prompt"]) for x in sub]
        hits = [int(p == x["gold"]) for p, x in zip(preds, sub)]
        rec = [int(x["recency_gold"] is not None and p == x["recency_gold"])
               for p, x in zip(preds, sub)]
        out[name] = {"n": len(sub), "rate": round(sum(hits) / len(hits), 4),
                     "recency_rate": round(sum(rec) / len(rec), 4),
                     "vectors": hits}
    rates = [out[k]["rate"] for k in ("166", "299", "499")]
    out["mean"] = round(statistics.mean(rates), 4)
    return out


def cross_chunk(m):
    rows = json.load(open(os.path.join(RUNS, "v2_p0_22_crosschunk_battery.json"),
                          encoding="utf-8"))["samples"]
    out = {}
    for tier in (2, 4, 8):
        for kind in ("firststep", "repeat"):
            sub = [x for x in rows if x["tier"] == tier and x["kind"] == kind][:30]
            hits = [int(V.gen_state(m, x["prompt"]) == x["gold"]) for x in sub]
            n_chars = round(sum(x["n_chars"] for x in sub) / len(sub), 1)
            # gen_state 在 prompt 后追加 <EOS>，故 token 数 = n_chars + 1
            ch = [math.ceil((x["n_chars"] + 1) / V.CHUNK) for x in sub]
            out["%d_%s" % (tier, kind)] = {
                "n": len(sub), "rate": round(sum(hits) / len(hits), 4),
                "n_chars": n_chars, "chunks": round(sum(ch) / len(ch), 2),
                "vectors": hits}
    out["note"] = "每 chunk 的 S 传给下一个 chunk；答案在末 chunk，锚点只在 chunk1"
    return out


def _last_ce(arm):
    """各臂训练日志末条 probe 的 ce_probe（= 该臂自己训练文件前 8 条的 TF CE）。"""
    p = os.path.join(RUNS, "v2_p0_22_%s.log" % arm)
    if not os.path.exists(p):
        return None
    last = None
    for line in open(p, encoding="utf-8", errors="replace"):
        if '"ce_probe"' in line:
            last = line
    if not last:
        return None
    try:
        return json.loads(last).get("ce_probe")
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", default=os.path.join(RUNS, "v2_p0_21_arm1_last.pt"))
    ap.add_argument("--t6-ro", default=os.path.join(RUNS, "v2_p0_22_t6_ro_last.pt"))
    ap.add_argument("--t6-full", default=os.path.join(RUNS, "v2_p0_22_t6_full_last.pt"))
    ap.add_argument("--cc-ro", default=os.path.join(RUNS, "v2_p0_22_cc_ro_last.pt"))
    ap.add_argument("--cc-full", default=os.path.join(RUNS, "v2_p0_22_cc_full_last.pt"))
    args = ap.parse_args()

    def run(path, arm):
        if not os.path.exists(path):
            return {"status": "MISSING", "ckpt": os.path.basename(path)}
        m, cfg, step, _, _ = V.build(path)
        return {"status": "OK", "ckpt": os.path.basename(path), "step": step,
                "ce_probe": _last_ce(arm) if arm else None,
                "t6": t6_decompose(m), "long_anchor": long_anchor(m),
                "cross_chunk": cross_chunk(m)}

    res = {"pre": run(args.pre, None), "t6_ro": run(args.t6_ro, "t6_ro"),
           "t6_full": run(args.t6_full, "t6_full"), "cc_ro": run(args.cc_ro, "cc_ro"),
           "cc_full": run(args.cc_full, "cc_full")}
    ok = {k: v for k, v in res.items() if v.get("status") == "OK"}

    # 训练是否拟合了自己那份数据：ce_probe = 该臂训练文件前 8 条的 TF CE
    conv = {}
    for k in ("t6_ro", "t6_full", "cc_ro", "cc_full"):
        ce = ok.get(k, {}).get("ce_probe")
        conv[k] = {"ce_probe": ce,
                   "fitted": None if ce is None else bool(ce < 1.0)}

    def all_zero_floor(rates):
        return max(rates) <= 0.05

    matrix = {}
    # ① T6：用「读得出」的比较对象应是同数据臂（t6_ro/t6_full）
    if "t6_ro" in ok:
        ro = ok["t6_ro"]["t6"]
        full = ok.get("t6_full", {}).get("t6")
        if ro["seq_exact_rate"] > 0.30:
            verdict = "READABLE_EXTENDED"
        elif ro["op_recognition_rate"] > 0.70 and ro["list_value_rate"] < 0.30:
            verdict = "LIST_VALUE_TARGET"
        elif (full and full["seq_exact_rate"] > 0.50 and ro["seq_exact_rate"] < 0.10):
            verdict = "SECOND_LAYER"
        else:
            seqs = [v2["t6"]["seq_exact_rate"] for v2 in res.values()
                    if v2.get("status") == "OK" and v2.get("t6")]
            # 全臂（含起点）都贴地板 -> 按饱和标，不强行判死
            verdict = "INCONCLUSIVE_FLOOR" if all_zero_floor(seqs) else "INCONCLUSIVE"
        matrix["T6"] = {"ro": ro, "full": full, "threshold": 0.30,
                        "verdict": verdict}
    # ② 长锚点
    if "cc_ro" in ok:
        ro = ok["cc_ro"]["long_anchor"]
        full = ok.get("cc_full", {}).get("long_anchor")
        if ro["mean"] > 0.50:
            verdict = "READABLE_EXTENDED_C1_BASIS"
        elif (full and full["mean"] > 0.50 and ro["mean"] < 0.10):
            verdict = "SECOND_LAYER"
        else:
            means = [v2["long_anchor"]["mean"] for v2 in res.values()
                     if v2.get("status") == "OK" and v2.get("long_anchor")]
            verdict = "INCONCLUSIVE_FLOOR" if all_zero_floor(means) else "INCONCLUSIVE"
        matrix["long_anchor"] = {"ro": {k: v for k, v in ro.items() if k != "vectors"},
                                 "full": ({k: v for k, v in full.items() if k != "vectors"}
                                          if full else None),
                                 "threshold": 0.50, "verdict": verdict}
    # ③ 跨 chunk
    if "cc_ro" in ok:
        ro = ok["cc_ro"]["cross_chunk"]
        full = ok.get("cc_full", {}).get("cross_chunk")
        ro_mean = statistics.mean([ro[k]["rate"] for k in ro if k[0].isdigit()])
        full_mean = (statistics.mean([full[k]["rate"] for k in full if k[0].isdigit()])
                     if full else None)
        all_mean = max([ro_mean] + ([full_mean] if full_mean is not None else []))
        if ro_mean > 0.30:
            verdict = "READABLE_EXTENDED"
        elif full_mean is not None and full_mean > 0.30 and ro_mean < 0.10:
            verdict = "SECOND_LAYER"
        elif all_mean <= 0.05:
            # 读出臂与全参对照臂同为 0：地板饱和，不是「第二层」证据
            verdict = "INCONCLUSIVE_FLOOR"
        else:
            verdict = "INCONCLUSIVE"
        matrix["cross_chunk"] = {"ro_mean": round(ro_mean, 4),
                                 "full_mean": (round(full_mean, 4)
                                               if full_mean is not None else None),
                                 "threshold": 0.30, "verdict": verdict,
                                 "ro": ro, "full": full}

    obj = {"experiment": "P0.22 可读出子集扩展（T6 / 长锚点 / 跨 chunk）",
           "start_ckpt": "v2_p0_21_arm1_last.pt",
           "protocol": {"readout_arm": "冻结全部权重，只训 wo_r（0.4285%）",
                        "control_arm": "全参对照",
                        "decode": "prompt-only state（causal_write），禁止 TF 作证据",
                        "chunk": 50},
           "runs": res, "matrix": matrix,
           "train_convergence": conv,
           "convergence_note": "ce_probe = 该臂自己训练文件前 8 条的 teacher-forced CE"
                               "（各臂数据不同，只作「是否拟合自身数据」用，跨臂不可比）",
           "boundaries": ["不改 causal_write（LEAK_FIXED 硬结论）",
                          "不改 P0.15 七层判据",
                          "不碰 test",
                          "不同时翻 a/τ_eff（a 的读数留 P0.23）",
                          "不放大 100k；每点 20k 步、单 seed"]}
    json.dump(obj, open(os.path.join(RUNS, "v2_p0_22_readout_extension.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"experiment": "P0.22 T6 拆层",
               "results": {k: v.get("t6") for k, v in res.items()},
               "matrix": matrix.get("T6")},
              open(os.path.join(RUNS, "v2_p0_22_t6_decompose.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"experiment": "P0.22 长锚点 166/299/499",
               "results": {k: v.get("long_anchor") for k, v in res.items()},
               "matrix": matrix.get("long_anchor")},
              open(os.path.join(RUNS, "v2_p0_22_long_anchor.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"experiment": "P0.22 跨 chunk 电池",
               "results": {k: v.get("cross_chunk") for k, v in res.items()},
               "matrix": matrix.get("cross_chunk")},
              open(os.path.join(RUNS, "v2_p0_22_cross_chunk.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"matrix": {k: v["verdict"] for k, v in matrix.items()},
                      "train_convergence": conv,
                      "t6_ro": ok.get("t6_ro", {}).get("t6"),
                      "long_ro": ok.get("cc_ro", {}).get("long_anchor", {}).get("mean"),
                      "cc_ro_mean": matrix.get("cross_chunk", {}).get("ro_mean")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
