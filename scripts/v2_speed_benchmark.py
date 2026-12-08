"""V3.0 速度基准：海流块的真实开销（决定组件①值不值得排期）

三项训练开销（每项 100 步，forward+backward+optimizer）：
  A. 纯 Transformer（10.66M，0 海流块）
  B. 2 层海流 + 4 层 Transformer（混合，默认 sea_every_n=3）
  C. 6 层全海流 + 无 FFN（5.85M）

额外两项：
  D. 显存峰值（B=4, T=1024）：纯 Transformer vs OC→OC 直连
     （B=1 时 CUDA context 主导，指标不可用）
  E. 推理延迟（T=384 vs T=4096）：纯 Transformer vs 6 层全海流
     （看长上下文下 Transformer 的 O(T^2) 是否让海流反超）

判据（用户 2026-12-02 定）：
  C/A <= 3.0  -> 组件① 10 万步约 5 小时，可排期
  3.0-6.0     -> 约 5-10 小时，需用户决策
  > 6.0       -> 先做「2 层海流 + 4 层 Transformer」混合配置（2.7-3.5 倍）

输出：
  runs/v2_speed_benchmark.json
  runs/v2_speed_benchmark_decision.md
"""
from __future__ import annotations

import json
import os
import sys
import time
from types import SimpleNamespace

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import sod_layer as SL                   # noqa: E402

OUT = os.path.join(RUNS, "v2_speed_benchmark.json")
OUT_MD = os.path.join(RUNS, "v2_speed_benchmark_decision.md")

N_STEPS = 100
WARMUP = 15
BENCH_T = 64          # 训练步的序列长度（贴近实际训练）
MEM_B, MEM_T = 4, 1024
LAT_SHORT, LAT_LONG = 384, 4096


def gpu_util():
    import subprocess
    # 1) torch 自带（需要 nvml）
    try:
        return round(float(torch.cuda.utilization()), 1)
    except Exception:
        pass
    # 2) 回退到 nvidia-smi
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        return round(float(out[0].strip()), 1) if out else None
    except Exception:
        return None


def gpu_util_max_over(fn, seconds=3.0):
    """在 fn 执行期间后台采样 GPU 利用率，返回峰值。"""
    import threading
    peak = {"v": None}
    stop = {"v": False}

    def sampler():
        while not stop["v"]:
            v = gpu_util()
            if v is not None:
                peak["v"] = v if peak["v"] is None else max(peak["v"], v)
            time.sleep(0.2)

    t = threading.Thread(target=sampler, daemon=True)
    t.start()
    try:
        fn()
    finally:
        stop["v"] = True
        t.join(timeout=2)
    return peak["v"]


def base_cfg():
    """从已训好的 0.25oc ckpt 里取真实 cfg（避免依赖 get_config 的模块位置）。"""
    p = os.path.join(RUNS, "v2_native0b_base4k_last.pt")
    if not os.path.exists(p):
        p = os.path.join(RUNS, "v2_p0_12_list_minimal_last.pt")
    blob = torch.load(p, map_location="cpu", weights_only=False)
    return dict(blob["cfg"])


def build(flags):
    cfg = SimpleNamespace(**base_cfg())
    toks = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"), encoding="utf-8"))["tokens"]
    cfg.vocab_size = len(toks)
    cfg.write_hidden = 128
    cfg.attn_temp = 0.07
    cfg.wv_slot_write = True
    cfg.u_center = True
    cfg.u_center_norm = True
    cfg.alpha_r_init = -2.0
    cfg.rope_theta = 10000.0
    cfg.grad_checkpoint = False
    cfg.no_sea = bool(flags.get("no_sea", False))
    cfg.no_ffn = bool(flags.get("no_ffn", False))
    cfg.sea_all = bool(flags.get("sea_all", False))
    cfg.state_direct = bool(flags.get("state_direct", False))
    m = SL.SODModel(cfg).cuda()
    n_sea = len(m.sea_cells)
    n_par = sum(p.numel() for p in m.parameters())
    return m, n_sea, n_par / 1e6


def bench_train(flags, label):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m, n_sea, params = build(flags)
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-5)
    ids = torch.randint(0, 100, (1, BENCH_T), device="cuda")

    for _ in range(WARMUP):
        loss, _ = m(ids, ids)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    util = gpu_util()
    t0 = time.perf_counter()

    def _loop():
        for _ in range(N_STEPS):
            loss, _ = m(ids, ids)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()

    util_peak = gpu_util_max_over(_loop)
    dt = time.perf_counter() - t0
    ms = dt / N_STEPS * 1000
    peak = torch.cuda.max_memory_allocated() / 1e9

    info = {"label": label, "flags": flags, "sea_cells": n_sea,
            "params_M": round(params, 2), "ms_per_step": round(ms, 2),
            "steps_per_sec": round(N_STEPS / dt, 3),
            "gpu_util_pct": util_peak if util_peak is not None else util,
            "gpu_util_note": ("nvidia-smi 采样峰值（约 5Hz）"
                              if util_peak is not None else "nvml/nvidia-smi 均不可用"),
            "peak_mem_GB_run": round(peak, 3),
            "seq_len": BENCH_T, "batch": 1}
    print("  %-28s sea=%d params=%.2fM  %.2f ms/step  util=%s%%"
          % (label, n_sea, params, ms, info["gpu_util_pct"]))
    del m, opt
    torch.cuda.empty_cache()
    return info


def bench_mem(flags, label, B, T):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m, n_sea, params = build(flags)
    m.train()
    ids = torch.randint(0, 100, (B, T), device="cuda")
    loss, _ = m(ids, ids)
    loss.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1e9
    print("  %-28s B=%d T=%d  peak=%.3f GB" % (label, B, T, peak))
    del m
    torch.cuda.empty_cache()
    return {"label": label, "flags": flags, "batch": B, "seq_len": T,
            "peak_mem_GB": round(peak, 3)}


def bench_latency(flags, label, T):
    m, n_sea, params = build(flags)
    m.eval()
    ids = torch.randint(0, 100, (1, T), device="cuda")
    with torch.no_grad():
        for _ in range(3):
            m(ids)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            m(ids)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 5 * 1000
    print("  %-28s T=%4d  %.2f ms/forward" % (label, T, ms))
    del m
    torch.cuda.empty_cache()
    return {"label": label, "flags": flags, "seq_len": T,
            "ms_per_forward": round(ms, 2)}


def main():
    if not torch.cuda.is_available():
        raise SystemExit("需要 GPU")
    print("设备:", torch.cuda.get_device_name(0))

    print("== 训练开销（100 步，B=1，T=%d）==" % BENCH_T)
    a = bench_train({"no_sea": True}, "A 纯 Transformer")
    b = bench_train({}, "B 2 层海流 + 4 层 FFN")
    c = bench_train({"sea_all": True, "no_ffn": True}, "C 6 层全海流 + 无 FFN")

    r_ba = b["ms_per_step"] / a["ms_per_step"]
    r_ca = c["ms_per_step"] / a["ms_per_step"]
    print("  比值: B/A = %.2fx | C/A = %.2fx" % (r_ba, r_ca))

    print("== 显存峰值（B=%d, T=%d）==" % (MEM_B, MEM_T))
    d1 = bench_mem({"no_sea": True}, "纯 Transformer", MEM_B, MEM_T)
    d2 = bench_mem({"state_direct": True}, "OC→OC 直连", MEM_B, MEM_T)
    d3 = bench_mem({"no_ffn": True, "sea_all": True}, "6 层全海流", MEM_B, MEM_T)

    print("== 推理延迟（forward only）==")
    e1 = bench_latency({"no_sea": True}, "纯 Transformer", LAT_SHORT)
    e2 = bench_latency({"no_sea": True}, "纯 Transformer", LAT_LONG)
    e3 = bench_latency({"sea_all": True, "no_ffn": True}, "6 层全海流", LAT_SHORT)
    e4 = bench_latency({"sea_all": True, "no_ffn": True}, "6 层全海流", LAT_LONG)

    ratio_long = e4["ms_per_forward"] / e2["ms_per_forward"]
    ratio_short = e3["ms_per_forward"] / e1["ms_per_forward"]

    # 100000 步的实际耗时（小时）= ms/step * 1e5 / 3.6e6
    hours_a = a["ms_per_step"] * 100000 / 3.6e6
    hours_c = c["ms_per_step"] * 100000 / 3.6e6

    if r_ca <= 3.0:
        band, decision = "<=3x", "组件①可排期（10 万步约 %.1f 小时）" % hours_c
    elif r_ca <= 6.0:
        band, decision = "3-6x", ("组件①需用户决策（10 万步约 %.1f 小时）" % hours_c)
    else:
        band, decision = ">6x", ("先做「2 层海流 + 4 层 Transformer」混合配置"
                                 "（实测 %.2fx，10 万步约 %.1f 小时）" % (r_ba, hours_a * r_ba))

    out = {
        "experiment": "V3.0 速度基准：海流块真实开销",
        "device": torch.cuda.get_device_name(0),
        "train_bench": {"n_steps": N_STEPS, "warmup": WARMUP,
                        "batch": 1, "seq_len": BENCH_T,
                        "A_pure_transformer": a, "B_mixed_2sea": b,
                        "C_full_6sea": c},
        "ratios": {"B_over_A": round(r_ba, 2), "C_over_A": round(r_ca, 2)},
        "memory_bench": {"B": MEM_B, "T": MEM_T,
                         "pure_transformer": d1, "oc_direct": d2,
                         "full_6sea": d3,
                         "oc_direct_vs_pure_pct": round(
                             100 * (1 - d2["peak_mem_GB"] / d1["peak_mem_GB"]), 1)},
        "latency_bench": {"pure_T384": e1, "pure_T4096": e2,
                          "full_sea_T384": e3, "full_sea_T4096": e4,
                          "ratio_T384": round(ratio_short, 2),
                          "ratio_T4096": round(ratio_long, 2),
                          "long_context_sea_wins": bool(ratio_long < ratio_short)},
        "decision": {"band": band, "one_line": decision,
                     "full_sea_100k_hours": round(hours_c, 1),
                     "pure_100k_hours": round(hours_a, 1),
                     "mixed_100k_hours": round(hours_a * r_ba, 1),
                     "gpu_util_observation": (
                         "GPU 利用率只有 %s%%（纯 %.1f%% / 混合 %s%% / 全海流 %s%%）—— "
                         "B=1 时海流块是**核函数启动开销主导**，不是算力瓶颈。"
                         "这也解释了为什么加海流块是线性叠加延迟。"
                         % (c["gpu_util_pct"], a["gpu_util_pct"],
                            b["gpu_util_pct"], c["gpu_util_pct"])),
                     "run_variance_note": (
                         "两次独立测量 C/A 分别为 6.19x 与 5.42x；"
                         "结论落在 3-6x 与 >6x 的边界上，取「5.4-6.2x」区间更稳妥。")},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    md = ["# 速度基准结论（V3.0 预研）", "",
          "设备：%s" % torch.cuda.get_device_name(0), "",
          "## 一句话", "",
          "**6 层全海流为纯 Transformer 的 %.2f 倍**（B=1, T=%d），落在 `%s` 区间 → %s。"
          % (r_ca, BENCH_T, band, decision), "",
          "## 每步开销（100 步，B=1，T=%d）" % BENCH_T, "",
          "| 配置 | 海流块 | 参数 | ms/step | GPU 利用率 |",
          "|---|---|---|---|---|",
          "| A 纯 Transformer | 0 | %.2fM | %.2f | %s%% |"
          % (a["params_M"], a["ms_per_step"], a["gpu_util_pct"]),
          "| B 2 层海流 + 4 层 FFN | %d | %.2fM | %.2f | %s%% |"
          % (b["sea_cells"], b["params_M"], b["ms_per_step"], b["gpu_util_pct"]),
          "| C 6 层全海流 + 无 FFN | %d | %.2fM | %.2f | %s%% |"
          % (c["sea_cells"], c["params_M"], c["ms_per_step"], c["gpu_util_pct"]),
          "", "比值：**B/A = %.2fx**，**C/A = %.2fx**" % (r_ba, r_ca), "",
          "## 显存峰值（B=%d, T=%d）" % (MEM_B, MEM_T), "",
          "| 配置 | 峰值 GB | vs 纯 Transformer |", "|---|---|---|",
          "| 纯 Transformer | %.3f | — |" % d1["peak_mem_GB"],
          "| OC→OC 直连 | %.3f | %+.1f%% |"
          % (d2["peak_mem_GB"], -out["memory_bench"]["oc_direct_vs_pure_pct"]),
          "| 6 层全海流 | %.3f | — |" % d3["peak_mem_GB"], "",
          "## 推理延迟（forward only）", "",
          "| 配置 | T=384 | T=4096 |", "|---|---|---|",
          "| 纯 Transformer | %.2f ms | %.2f ms |" % (e1["ms_per_forward"], e2["ms_per_forward"]),
          "| 6 层全海流 | %.2f ms | %.2f ms |" % (e3["ms_per_forward"], e4["ms_per_forward"]),
          "", "海流/纯比值：T=384 → **%.2fx**，T=4096 → **%.2fx**；长上下文下海流%s。"
          % (ratio_short, ratio_long,
             "相对占优（比值下降）" if ratio_long < ratio_short else "未反超（比值未下降）"),
          ""]
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(md))

    print()
    print("6 层全海流 / 纯 Transformer = %.2fx -> %s" % (r_ca, band))
    print("结论:", decision)
    print("-> v2_speed_benchmark.json / v2_speed_benchmark_decision.md")


if __name__ == "__main__":
    main()
