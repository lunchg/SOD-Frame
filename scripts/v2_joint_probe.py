"""联合态只读观测（插队任务）：四格/三格配对 + 归档核对

★ 只读：不训练、不写回任何主 ckpt、不改 CONFIG_BASELINE 主表。

本仓库映射（先核对，再测量）：
  思考侧开关 = cfg.no_sea（False = 插海流块；True = 纯 Transformer）
  参数侧开关 = cfg.state_direct（True = 海流块之间 OC→OC 直连，带 oc_proj 参数）
  结构性事实：OC 状态只存在于海流块之间，所以「参数侧开 x 思考侧关」是**空单元**，
  不是实现缺失。

归档（老版联合态）：
  A = v2_native0b_base4k_last.pt      no_sea=True,  state_direct=False  (纯基线)
  D = v2_native2b_direct4k_last.pt    no_sea=False, state_direct=True   (联合态)
  → A 与 D 在**同一训练窗口**（4000 步 / simple_train_asls / 同 seed）同时翻了两个开关，
    即老版「联合态 vs 基线」的比值是**两个变量一起变**的混合效果。

可测三格（同一 ckpt 家族内做推理期开关）：
  A 纯基线          = base4k，no_sea=True，state_direct=False
  D 联合态          = direct4k，no_sea=False，state_direct=True
  B 只开海流(脏)    = direct4k，no_sea=False，state_direct=False
                      ★ 脏点：state_direct 训练时第 2 个海流块的 write() 分支不参与前向，
                        其 wq_t/wk_t/wv_t/w_bias 从未收到梯度（未训练参数）。
  C 只换 OC 参数    = **结构上不存在**（没有海流块就没有 OC 状态）→ 不构造第 4 格。

判据：
  - 主判据 Δ_int = acc_D − acc_B − acc_A + acc_C 需要 C，本仓库 C 为空 → **不可识别**，
    报 null 并给原因；只报 A/B/D 的配对 bootstrap CI。
  - 测点避开天花板/地板：用状态、列表(删2/插2)、留出措辞(删)；
    同时报每格绝对准确率——若三格都在 <30% 地板，按 §0.5 判 INCONCLUSIVE_FLOOR。

输出：
  runs/v2_joint_probe_snapshot.json
  runs/v2_joint_probe_cells.json
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import sod_layer as SL                   # noqa: E402
import v2_capability_diag3 as D          # noqa: E402

CKPT_A = os.path.join(RUNS, "v2_native0b_base4k_last.pt")
CKPT_D = os.path.join(RUNS, "v2_native2b_direct4k_last.pt")
OUT_SNAP = os.path.join(RUNS, "v2_joint_probe_snapshot.json")
OUT_CELLS = os.path.join(RUNS, "v2_joint_probe_cells.json")

MAX_NEW = 24                 # 沿用 24 token 口径（不回退到 8）
N_PROBE = 100
BOOT = 1000
SEED = 20261206
BENCH_MS_STEPS = 50
MEM_B, MEM_T = 4, 1024

TAILS = {
    "T1": "输出完整列表，用逗号分隔。",
    "T2": "输出操作后的完整列表，元素用逗号分隔。",
    "T3": "输出完整列表。",
    "T4": "元素用逗号分隔。",
}
T5 = "输出操作后的列表，用逗号分隔。"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def legal(a, b):
    return a, b, (a * b) % 50 + 1, (a + b) % 50 + 1


def deltas(a0, b0):
    return (a0 + b0) % (a0 + 1), (a0 * b0) % 6


def count_elems(t):
    return len([p for p in t.strip().split(",") if p.strip() != ""])


def build(ckpt, no_sea, state_direct):
    from sod_v1_config import SODConfig
    blob = torch.load(ckpt, map_location="cuda", weights_only=False)
    allowed = set(SODConfig.__dataclass_fields__)
    cfg = SODConfig(**{k: v for k, v in blob["cfg"].items() if k in allowed})
    cfg.no_sea = bool(no_sea)
    cfg.state_direct = bool(state_direct)
    cfg.state_direct_mode = "full"
    m = SL.SODModel(cfg).cuda()
    missing, unexpected = m.load_state_dict(blob["model"], strict=False)
    m.eval()
    return m, cfg, blob.get("step"), missing, unexpected


_TOK_CACHE = {}


def gen(model, stoi, eos, prompt, max_new=MAX_NEW):
    if "toks" not in _TOK_CACHE:
        _TOK_CACHE["toks"] = json.load(
            open(os.path.join(RUNS, "sod_v1_vocab.json"), encoding="utf-8"))["tokens"]
    toks = _TOK_CACHE["toks"]
    with torch.no_grad():
        cur = list(stoi.get(c, 3) for c in prompt) + [eos]
        out = []
        for _ in range(max_new):
            lg = model(torch.tensor([cur], device="cuda"))
            nx = int(lg[0, -1].argmax())
            if nx == eos:
                break
            out.append(nx)
            cur.append(nx)
    return "".join(toks[i] for i in out if i > 2).strip()


def probes(pairs):
    """返回 [(name, prompt, gold)] —— 中间难度、避开天花板/地板。"""
    ps = []
    for a, b in pairs:
        ps.append(("state_V0",
                   "两个计数器 A 和 B 的初始值分别是 %d 和 %d。执行以下两步操作："
                   "第一步，A 减 %d；第二步，B 加 %d。最后 A 和 B 分别是多少？"
                   "只输出两个数字，用逗号分隔（A,B）。" % (a, b, *deltas(a, b)),
                   "%d,%d" % (a - deltas(a, b)[0], b + deltas(a, b)[1])))
        x, y, z, w = legal(a, b)
        ps.append(("list_del_p2_T2",
                   "列表初始为 [%d,%d,%d]。删除第 2 个元素。%s" % (x, y, z, TAILS["T2"]),
                   "%d,%d" % (x, z)))
        ps.append(("list_ins_p2_T2",
                   "列表初始为 [%d,%d,%d]。插入 %d 作为第 2 个元素。%s"
                   % (x, y, z, w, TAILS["T2"]),
                   "插入第 2 个，%d,%d,%d,%d" % (x, w, y, z)))
        ps.append(("list_del_p2_T5",
                   "列表初始为 [%d,%d,%d]。删除第 2 个元素。%s" % (x, y, z, T5),
                   "%d,%d" % (x, z)))
    return ps


def boot_ci(a, b, n=BOOT, seed=SEED):
    """配对 bootstrap：mean(b) - mean(a) 的 95% CI。"""
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(len(a)) for _ in range(len(a))]
        diffs.append(sum(b[i] - a[i] for i in idx) / len(idx))
    diffs.sort()
    return [round(diffs[int(0.025 * n)], 4), round(diffs[int(0.975 * n)], 4)]


def main():
    torch.manual_seed(SEED)
    toks = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"),
                          encoding="utf-8"))["tokens"]
    stoi = {t: i for i, t in enumerate(toks)}
    eos = stoi["<EOS>"]

    rng = random.Random(SEED)
    all_pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    pairs = rng.sample(all_pairs, N_PROBE)
    ps = probes(pairs)

    cells = {
        "A_pure_both_off": dict(ckpt=CKPT_A, no_sea=True, state_direct=False,
                                label="纯基线（思考关/参数关）", clean=True),
        "D_joint_both_on": dict(ckpt=CKPT_D, no_sea=False, state_direct=True,
                                label="联合态（思考开/参数开）= 老版联合态", clean=True),
        "B_sea_only_dirty": dict(ckpt=CKPT_D, no_sea=False, state_direct=False,
                                 label="只开海流（思考开/参数关）", clean=False),
    }
    res = {}
    for key, c in cells.items():
        m, cfg, step, missing, unexpected = build(c["ckpt"], c["no_sea"],
                                                  c["state_direct"])
        n_sea = len(m.sea_cells)
        vecs = {}
        for name, prompt, gold in ps:
            acc = []
            for _ in range(1):                      # 确定性 greedy：1 次即可
                acc.append(1 if gen(m, stoi, eos, prompt) == gold else 0)
            vecs.setdefault(name, []).append(acc[0])
        # 逐测点向量（同一 prompt 顺序），供配对 bootstrap
        per = {}
        for name in vecs:
            idx = [i for i, p in enumerate(ps) if p[0] == name]
            per[name] = [vecs[name][j] for j in range(len(idx))]
        # ms/步
        m.train()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-5)
        ids = torch.randint(0, 100, (1, 64), device="cuda")
        for _ in range(5):
            loss, _ = m(ids, ids)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(BENCH_MS_STEPS):
            loss, _ = m(ids, ids)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / BENCH_MS_STEPS * 1000
        # 显存峰值（B=4, T=1024）
        del opt, ids, loss
        torch.cuda.empty_cache()
        m2, _, _, _, _ = build(c["ckpt"], c["no_sea"], c["state_direct"])
        m2.train()
        torch.cuda.reset_peak_memory_stats()
        ids2 = torch.randint(0, 100, (MEM_B, MEM_T), device="cuda")
        loss2, _ = m2(ids2, ids2)
        loss2.backward()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1e9
        del m2, ids2, loss2
        torch.cuda.empty_cache()

        res[key] = {
            "label": c["label"], "ckpt": os.path.basename(c["ckpt"]),
            "no_sea": c["no_sea"], "state_direct": c["state_direct"],
            "sea_cells": n_sea, "clean": c["clean"],
            "ckpt_step": step, "missing_keys": list(missing)[:6],
            "unexpected_keys": list(unexpected)[:6],
            "acc": {k: round(sum(v) / len(v), 4) for k, v in per.items()},
            "acc_counts": {k: "%d/%d" % (sum(v), len(v)) for k, v in per.items()},
            "vectors": per,
            "ms_per_step": round(ms, 2),
            "peak_mem_GB": round(peak, 3),
        }
        print("  %-16s acc=%s  %.2f ms  %.3f GB"
              % (key, res[key]["acc"], ms, peak), flush=True)
        del m

    # 配对 bootstrap / Δ_int
    def pair(k1, k2, name):
        d = boot_ci(res[k1]["vectors"][name], res[k2]["vectors"][name])
        return {"acc_%s" % k1: res[k1]["acc"][name],
                "acc_%s" % k2: res[k2]["acc"][name],
                "diff": round(res[k2]["acc"][name] - res[k1]["acc"][name], 4),
                "ci95": d}
    contrasts = {name: {"D_minus_A": pair("A_pure_both_off", "D_joint_both_on", name),
                        "D_minus_B": pair("B_sea_only_dirty", "D_joint_both_on", name),
                        "B_minus_A": pair("A_pure_both_off", "B_sea_only_dirty", name)}
                 for name in res["A_pure_both_off"]["acc"]}

    all_accs = [v for k in res for v in res[k]["acc"].values()]
    floor = max(all_accs) < 0.30
    out = {
        "experiment": "联合态只读观测（插队）：三格 + 归档核对",
        "status": "DEGRADED_TO_3CELL",
        "why_degraded": [
            "参数侧开 x 思考侧关 是结构空单元：state_direct 定义在两块海流之间，"
            "没有海流块就没有 OC 状态",
            "没有干净的「只开海流」配对 ckpt：direct4k 关掉 state_direct 时，"
            "第 2 个海流块的 write() 权重在训练中从未收到梯度",
            "当前正在训练的 P0.15 是 --no-sea 纯 Transformer（思考侧关），"
            "不能充当『当前联合态』",
        ],
        "old_joint_window": {
            "ckpt": "v2_native2b_direct4k_last.pt", "steps": 4000,
            "data": "simple_train_asls.jsonl (20300 行)",
            "exact_match": 0.005, "ce_last": 0.0116,
            "paired_baseline": {"ckpt": "v2_native0b_base4k_last.pt",
                                "exact_match": 0.06, "steps": 4000},
            "confound": "A 与 D 同时翻转 no_sea(True→False) 与 state_direct(False→True)，"
                        "老版比值 = 两个变量一起变的混合效果，不是联合态交互项",
        },
        "cells": res,
        "contrasts": contrasts,
        "delta_int": {
            "value": None,
            "formula": "acc_D - acc_B - acc_A + acc_C",
            "identifiable": False,
            "reason": "C（参数侧开/思考侧关）结构上不存在，四格不可识别；"
                      "本报告只给 A/B/D 的配对 bootstrap CI",
        },
        "probes": {
            "names": sorted(res["A_pure_both_off"]["acc"]),
            "why": "状态 / 列表删2 / 列表插2 / 留出措辞删——避开 100% 天花板与 0% 地板",
            "n_per_probe": N_PROBE,
        },
        "floor_effect": {"max_acc_across_cells": round(max(all_accs), 4),
                         "triggered": floor,
                         "rule": "所有格子 <30% -> INCONCLUSIVE_FLOOR，差异不可采信"},
        "verdict": ("INCONCLUSIVE_FLOOR_AND_CONFOUNDED" if floor
                    else "MEASURED_DEGRADED"),
        "benchmarks": {"ms_per_step": "B=1 T=64, 50 步 forward+backward+AdamW",
                       "peak_mem_GB": "B=4 T=1024, forward+backward, 单次",
                       "gpu_state": "测量期间主训练进程被挂起（NtSuspendProcess），"
                                    "GPU 上只有本次观测进程"},
    }
    json.dump(out, open(OUT_CELLS, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    snap = {
        "experiment": "联合态观测 · 暂停快照元数据",
        "paused_task": "P0.15 插入位置显式监督（100000 步，纯 Transformer）",
        "paused_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pause_method": "NtSuspendProcess（进程挂起，不重启、不重载；进程内存中的 "
                        "optimizer/RNG/dataloader 游标原样保留）",
        "running_state": {
            "recent_checkpoints": sorted(os.path.basename(f) for f in
                                         __import__("glob").glob(
                                             os.path.join(RUNS, "v2_p0_15_insert_sup_ckpt_*.pt")))[-3:],
            "latest_last_pt": os.path.basename(
                os.path.join(RUNS, "v2_p0_15_insert_sup_last.pt")),
            "data_cursor_rule": "step % len(train)（训练循环 data[step % len(data)]，"
                                "train 65300 行）",
            "train_file": "simple_train_p15.jsonl",
            "train_rows": 65300,
        },
        "ckpt_hashes": {
            "base4k": {"path": os.path.basename(CKPT_A), "sha256": sha256(CKPT_A)},
            "direct4k": {"path": os.path.basename(CKPT_D), "sha256": sha256(CKPT_D)},
        },
        "not_serialized_by_trainer": ["optimizer state", "python/numpy/cuda RNG state",
                                      "per-step loss curve"],
        "why_not_serialized": "p5d3c10_run.py 只保存 model/cfg/step；运行中进程无法热加载新代码，"
                              "因此本次用『挂起』而非『保存/恢复』——挂起不丢任何内存态。",
    }
    json.dump(snap, open(OUT_SNAP, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    print("三格 acc:", {k: res[k]["acc"] for k in res})
    print("Δ_int 可识别:", out["delta_int"]["identifiable"], "| 地板:", floor)
    print("VERDICT:", out["verdict"])
    print("->", os.path.basename(OUT_CELLS), "/", os.path.basename(OUT_SNAP))


if __name__ == "__main__":
    main()
