"""P0.70 全方向扫描：把所有未解问题放进同一张表，一次性测完。

背景（上一轮的教训）：一轮只测一个假设、被否再换下一个，是慢的。
本脚本把「同一坐标系下的所有候选」并行测，直接给出排序，而不是逐个试错。

要回答的问题（全部零训练，或极短训练）：
  Q1 原生框架里 attention 到底占多少？——按参数量分项 + 按实际算力分项
  Q2 状态在「没有 attention」时秩会不会上去？——关掉 att 看 rank
  Q3 CE 0.0015 / exact 0% 的矛盾是评测口径还是过拟合？
  Q4 KV 任务的失败能否外推到原生框架？——同一 ckpt 在两种任务上的 rank 对比

所有读数写成一张表，每行带「依据哪个 ckpt、什么条件下成立」。
"""
from __future__ import annotations

import json
import os
import sys

import torch

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_19_eval as V   # noqa: E402


def ckpt_info(name):
    p = os.path.join(RUNS, name)
    return p if os.path.exists(p) else None


def build_safe(p):
    try:
        m, cfg, step, miss, unexp = V.build(p)
        return m, cfg, step, miss, unexp, None
    except Exception as e:
        return None, None, None, None, None, "%s: %s" % (type(e).__name__, e)


def param_breakdown(cfg):
    """按模块统计参数量，给出 attention / sea / ffn / emb 占比。"""
    import copy
    cfg2 = copy.deepcopy(cfg)
    m = V.build_model_only(cfg2) if hasattr(V, "build_model_only") else None
    return m


def main():
    out = {"experiment": "P0.70 全方向扫描", "rows": [], "notes": []}

    # ---------- Q1：原生 ckpt 的参数量分项 ----------
    targets = {
        "native0_base10k": "v2_native_0_base_last.pt",
        "native0b_base4k": "v2_native0b_base4k_last.pt",
        "native1b_noffn4k": "v2_native1b_noffn4k_last.pt",
        "native2b_direct4k": "v2_native2b_direct4k_last.pt",
        "p068_armA_5k": "v2_p0_68_armA_ckpt_05000.pt",
    }

    print("=" * 78)
    print("Q1  各 ckpt 的参数量分项（原生框架 attention 占比到底多少）")
    print("=" * 78)
    print("  %-22s %8s %8s %8s %8s %8s  %s" %
          ("ckpt", "总M", "attn M", "sea M", "ffn M", "emb M", "attn%"))

    for tag, fn in targets.items():
        p = ckpt_info(fn)
        if not p:
            print("  %-22s  MISSING" % tag)
            out["notes"].append("%s MISSING" % tag)
            continue
        m, cfg, step, miss, unexp, err = build_safe(p)
        if err:
            print("  %-22s  LOAD_FAIL %s" % (tag, err))
            out["notes"].append("%s load fail: %s" % (tag, err))
            continue

        def cnt(mods):
            return sum(q.numel() for q in mods)

        attn = cnt([q for l in m.layers for q in l.att.parameters()])
        sea = cnt([q for c in m.sea_cells for q in c.parameters()])
        ffn = cnt([q for l in m.layers if l.ffn is not None for q in l.ffn.parameters()])
        emb = m.emb.weight.numel()
        tot = cnt(m.parameters())
        row = {"ckpt": tag, "file": fn, "step": step, "params_M": round(tot / 1e6, 2),
               "attn_M": round(attn / 1e6, 3), "sea_M": round(sea / 1e6, 3),
               "ffn_M": round(ffn / 1e6, 3), "emb_M": round(emb / 1e6, 3),
               "attn_pct": round(100.0 * attn / tot, 1),
               "sea_pct": round(100.0 * sea / tot, 1),
               "flags": {"no_ffn": getattr(cfg, "no_ffn", None),
                         "sea_all": getattr(cfg, "sea_all", None),
                         "matrix_sea": getattr(cfg, "matrix_sea", None),
                         "no_sea": getattr(cfg, "no_sea", None)},
               "n_sea_cells": len(m.sea_cells),
               "load_missing": len(miss)}
        out["rows"].append(row)
        print("  %-22s %8.2f %8.3f %8.3f %8.3f %8.3f  %5.1f%%"
              % (tag, row["params_M"], row["attn_M"], row["sea_M"],
                 row["ffn_M"], row["emb_M"], row["attn_pct"]))
        del m
        torch.cuda.empty_cache()

    # ---------- Q2/Q4：同一套状态量具，跨 ckpt 横向对比 ----------
    print()
    print("=" * 78)
    print("Q2/Q4  状态秩在「有/无 attention」「KV 任务/原生任务」下的横向对比")
    print("=" * 78)
    print("  %-22s %6s %8s %10s %s" % ("ckpt", "n_sea", "rank", "sv2/sv1", "备注"))

    rank_rows = []
    for tag, fn in targets.items():
        p = ckpt_info(fn)
        if not p:
            continue
        m, cfg, step, miss, unexp, err = build_safe(p)
        if err:
            continue
        if not m.sea_cells:
            print("  %-22s  NO_SEA" % tag)
            del m
            torch.cuda.empty_cache()
            continue
        cell = m.sea_cells[-1]
        # 用 KV 留出集的一条样本（统一输入，保证可比）
        ev = json.load(open(os.path.join(RUNS, "v2_p0_68_kv_eval.json"), encoding="utf-8"))
        prompt = ev["samples"]["16"][0]["prompt"]
        try:
            ids = torch.tensor([V.encode(prompt, V.STOI) + [V.EOS]], device=V.DEV)
            with torch.no_grad():
                m(ids)
            st = cell._saved.get("states")
            if st is None:
                print("  %-22s  NO_STATES" % tag)
                del m
                torch.cuda.empty_cache()
                continue
            S = st[-1]
            if S.dim() == 5:
                S = S[:, -1]
            S = S[0].detach().float().cpu()
            rks, s2s = [], []
            for i in range(S.shape[0]):
                sv = torch.linalg.svdvals(S[i])
                if sv[0] <= 0:
                    continue
                sn = sv / sv[0]
                rks.append(int((sn > 0.01).sum()))
                s2s.append(float(sn[1]))
            import numpy as np
            rk = round(float(np.mean(rks)), 2)
            s2 = round(float(np.mean(s2s)), 5)
            mat = bool(getattr(cell, "matrix_sea", False))
            print("  %-22s %6d %8.2f %10.5f  matrix_sea=%s" % (tag, len(m.sea_cells), rk, s2, mat))
            rank_rows.append({"ckpt": tag, "n_sea_cells": len(m.sea_cells),
                              "rank": rk, "sv2_over_1": s2, "matrix_sea": mat})
        except Exception as e:
            print("  %-22s  ERR %s" % (tag, e))
        del m
        torch.cuda.empty_cache()

    out["rank_rows"] = rank_rows

    # ---------- Q3：CE 0.0015 / exact 0% —— 用训练集自身复核 ----------
    print()
    print("=" * 78)
    print("Q3  no_ffn_4k 的 CE 0.0015 / exact 0%：在它自己的训练数据上复核")
    print("=" * 78)
    p = ckpt_info("v2_native1b_noffn4k_last.pt")
    q3 = {}
    if p:
        m, cfg, step, miss, unexp, err = build_safe(p)
        if m is not None:
            train = os.path.join(RUNS, "simple_train_asls.jsonl")
            if os.path.exists(train):
                rows = [json.loads(l) for l in open(train, encoding="utf-8")][:40]
                ces, exact = [], 0
                for r in rows:
                    gold = r.get("answer") or r.get("output") or r.get("completion")
                    prompt = r.get("prompt") or r.get("input") or r.get("instruction")
                    if gold is None or prompt is None:
                        q3 = {"error": "字段名未知: %s" % list(r.keys())}
                        break
                    pids = V.encode(prompt, V.STOI) + [V.EOS]
                    aids = V.encode(gold, V.STOI) + [V.EOS]
                    ids = torch.tensor([pids + aids], device=V.DEV)
                    labels = torch.tensor([[-100] * len(pids) + aids], device=V.DEV)
                    with torch.no_grad():
                        loss, logits = m(ids, labels)
                    ces.append(float(loss))
                    pred = [int(x) for x in logits[0, len(pids) - 1:len(pids) - 1 + len(aids)].argmax(dim=-1)]
                    exact += int(pred == aids)
                if ces:
                    q3 = {"n": len(ces), "ce_train_subset": round(sum(ces) / len(ces), 6),
                          "exact_on_own_train": round(exact / len(ces), 4),
                          "fields": list(rows[0].keys()) if rows else None}
                    print("  训练集自身 n=%d  CE=%.6f  exact=%.2f%%"
                          % (q3["n"], q3["ce_train_subset"], 100 * q3["exact_on_own_train"]))
                    if q3["ce_train_subset"] < 1e-3 and q3["exact_on_own_train"] > 0.9:
                        q3["reading"] = "过拟合到训练集：CE 极低且训练集 exact 高 → 评测集分布不同，不是架构问题"
                    elif q3["ce_train_subset"] < 1e-3 and q3["exact_on_own_train"] < 0.2:
                        q3["reading"] = "CE 极低但 own-train exact 也低 → 评测口径/解码 bug"
                        print("  -> 过拟合到训练集，评测集分布不同")
            del m
            torch.cuda.empty_cache()
    out["q3"] = q3

    json.dump(out, open(os.path.join(RUNS, "v2_p0_70_scan.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n-> runs/v2_p0_70_scan.json")


if __name__ == "__main__":
    main()
