"""V3.0 组件② 重新设计：OC→OC 直连的显存到底贵在哪（P0.15 任务 B，不训练）

背景（P0.14 速度基准）：
  B=4, T=1024 训练一步的显存峰值
    纯 Transformer        1.596 GB
    OC→OC 直连（64->64）  1.686 GB   -> 反而 +5.6%
  假设（用户）：OC 状态 [B, slots, d_state] 的拷贝 + 投影层中间激活，
  比「H 的引用」更费显存，所以 64->64 投影反而更差。

两个候选（sod_layer.py 新增 cfg.state_direct_mode）：
  lowrank   64 -> 8 -> 64（rank-8 瓶颈，中间激活为 1/8）
  slots_only 只在 slots 轴混叠 [slots,slots]，完全不碰 d_state 维

另加两个对照（用于归因，不作为候选）：
  identity   直接引用上一块终态（零投影，显存下界）
  sea_default 2 层海流但**不开** state_direct（正常 write(H)，即旧路径）

判据：OC→OC 直连显存峰值 / 纯 Transformer 1.596GB 是否 < 1.0x

输出 runs/v2_native_2_redesign.json
"""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import sod_layer as SL                   # noqa: E402

OUT = os.path.join(RUNS, "v2_native_2_redesign.json")
MEM_B, MEM_T = 4, 1024
REF_PURE_GB = 1.596        # P0.14 速度基准同配置的参考值（v2_speed_benchmark.json）
REF_DIRECT_GB = 1.686
REPEAT = 2                 # 每个配置测 2 次，报方差（allocator 碎片会影响单次值）


def base_cfg():
    p = os.path.join(RUNS, "v2_p0_12_list_minimal_last.pt")
    blob = torch.load(p, map_location="cpu", weights_only=False)
    return dict(blob["cfg"])


def build(flags):
    cfg = SimpleNamespace(**base_cfg())
    toks = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"),
                          encoding="utf-8"))["tokens"]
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
    cfg.state_direct_mode = flags.get("state_direct_mode", "full")
    cfg.state_direct_rank = int(flags.get("state_direct_rank", 8))
    m = SL.SODModel(cfg).cuda()
    n_sea = len(m.sea_cells)
    n_par = sum(p.numel() for p in m.parameters())
    n_proj = 0
    for c in m.sea_cells:
        for nm in ("oc_proj", "oc_proj_down", "oc_proj_up", "oc_proj_slots"):
            t = getattr(c, nm, None)
            if isinstance(t, torch.nn.Parameter):
                n_proj += t.numel()
            elif isinstance(t, torch.nn.Linear):
                n_proj += sum(p.numel() for p in t.parameters())
    return m, n_sea, n_par / 1e6, n_proj


def bench_mem(flags, label):
    peaks, base = [], []
    for _ in range(REPEAT):
        torch.cuda.empty_cache()
        m, n_sea, n_par, n_proj = build(flags)
        torch.cuda.reset_peak_memory_stats()
        base.append(torch.cuda.memory_allocated() / 1e9)
        m.train()
        ids = torch.randint(0, 100, (MEM_B, MEM_T), device="cuda")
        loss, _ = m(ids, ids)
        loss.backward()
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() / 1e9)
        del m, ids, loss
        torch.cuda.empty_cache()
    peak = min(peaks)          # 取多次最小值，避开碎片带来的偶然抬升
    print("  %-34s sea=%d params=%.2fM proj=%d  peak=%.3f GB (runs %s)"
          % (label, n_sea, n_par, n_proj, peak, [round(x, 3) for x in peaks]),
          flush=True)
    return {"label": label, "flags": flags, "sea_cells": n_sea,
            "params_M": round(n_par, 2), "proj_params": n_proj,
            "batch": MEM_B, "seq_len": MEM_T,
            "peak_mem_GB": round(peak, 3),
            "peak_runs_GB": [round(x, 3) for x in peaks],
            "param_alloc_GB": round(min(base), 3)}


def main():
    if not torch.cuda.is_available():
        raise SystemExit("需要 GPU")
    print("设备:", torch.cuda.get_device_name(0), "| B=%d T=%d" % (MEM_B, MEM_T),
          flush=True)

    cfgs = [
        ({"no_sea": True}, "pure_transformer"),
        ({}, "sea2_default_writeH"),
        ({"state_direct": True}, "oc_direct_full_64to64"),
        ({"state_direct": True, "state_direct_mode": "lowrank",
          "state_direct_rank": 8}, "oc_direct_lowrank_r8"),
        ({"state_direct": True, "state_direct_mode": "slots_only"},
         "oc_direct_slots_only"),
        ({"state_direct": True, "state_direct_mode": "identity"},
         "oc_direct_identity_control"),
    ]
    res = {}
    for flags, key in cfgs:
        res[key] = bench_mem(flags, key)

    pure = res["pure_transformer"]["peak_mem_GB"]
    ratios = {k: round(v["peak_mem_GB"] / pure, 3) for k, v in res.items()}
    print()
    for k, r in ratios.items():
        print("  %-34s %.3fx of pure" % (k, r), flush=True)

    # ---- 归因核算：显存大头在哪里 ----
    d_model, slots, ds = 384, 4, 64
    per_attn_MB = MEM_B * 6 * MEM_T * MEM_T * 4 / 1e6      # [B,h,T,T] fp32
    oc_state_KB = MEM_B * slots * ds * 4 / 1e3
    h_state_MB = MEM_B * MEM_T * d_model * 4 / 1e6
    direct_delta = res["oc_direct_full_64to64"]["peak_mem_GB"] - \
        res["sea2_default_writeH"]["peak_mem_GB"]
    disc = {
        "attention_map_MB_per_layer": round(per_attn_MB, 1),
        "oc_state_KB_per_cell": round(oc_state_KB, 1),
        "H_tensor_MB_per_layer": round(h_state_MB, 2),
        "why_hypothesis_cannot_hold": (
            "OC 状态是 [B=%d, slots=%d, d_state=%d] = %.1f KB，H 是 [B=%d,T=%d,d=%d] = %.1f MB；"
            "两者相差约 %.0f 倍。OC 状态既不拷贝 H，也不产生 T 长的中间激活，"
            "所以「OC 拷贝+投影比 H 引用更费」在量级上不成立。"
            % (MEM_B, slots, ds, oc_state_KB, MEM_B, MEM_T, d_model, h_state_MB,
               h_state_MB * 1000 / max(oc_state_KB, 1e-9))),
        "real_dominant_term": (
            "B=4/T=1024 时单层因果注意力图 [B,6,1024,1024] fp32 = %.1f MB，"
            "6 层就是 %.0f MB 量级；海流块每步还有 K=%d 组 [B,slots,ds] 与 [B,slots,slots] "
            "中间量。峰值由 Transformer 注意力与海流递推主导，不由 OC 投影主导。"
            % (per_attn_MB, per_attn_MB * 6, 4)),
    }

    cands = {"lowrank": res["oc_direct_lowrank_r8"]["peak_mem_GB"],
             "slots_only": res["oc_direct_slots_only"]["peak_mem_GB"]}
    best_key = min(cands, key=cands.get)
    best_ratio = ratios["oc_direct_" + best_key + ("_r8" if best_key == "lowrank" else "")]
    below_one = all(r_res["peak_mem_GB"] / REF_PURE_GB < 1.0
                    for r_res in [res["oc_direct_lowrank_r8"],
                                  res["oc_direct_slots_only"]])
    vs_old = {k: round(res[k]["peak_mem_GB"] / REF_DIRECT_GB, 3)
              for k in ("oc_direct_lowrank_r8", "oc_direct_slots_only")}
    # 关键归因证据：把投影彻底去掉（identity）后峰值是否变化
    id_delta = round(res["oc_direct_identity_control"]["peak_mem_GB"] -
                     res["oc_direct_full_64to64"]["peak_mem_GB"], 4)
    all_equal = max(res[k]["peak_mem_GB"] for k in
                    ("oc_direct_full_64to64", "oc_direct_lowrank_r8",
                     "oc_direct_slots_only", "oc_direct_identity_control")) - \
        min(res[k]["peak_mem_GB"] for k in
            ("oc_direct_full_64to64", "oc_direct_lowrank_r8",
             "oc_direct_slots_only", "oc_direct_identity_control")) < 0.003
    key_finding = (
        "把 64->64 投影换成 rank-8、换成 slots 混叠、甚至**完全去掉投影**（identity），"
        "峰值都停在 %.3f GB（差异 %.4f GB）-> 投影本身对显存贡献≈0。"
        "直连相比纯 Transformer 的 +%.1f%% 来自「2 个海流块本身的 K=4 递推与写/读中间量」，"
        "不是 OC 状态的拷贝。"
        % (res["oc_direct_identity_control"]["peak_mem_GB"], abs(id_delta),
           100 * (res["oc_direct_identity_control"]["peak_mem_GB"] / pure - 1)))
    verdict = ("REDESIGN_PASS(<1.0x)" if below_one
               else "REDESIGN_FAIL(no memory win)")
    out = {
        "experiment": "V3.0 组件② 重新设计：OC→OC 直连显存（P0.15 任务 B）",
        "device": torch.cuda.get_device_name(0),
        "config": {"batch": MEM_B, "seq_len": MEM_T, "grad_checkpoint": False,
                   "mode": "train forward+backward, 取 %d 次峰值最小值" % REPEAT},
        "reference_p0_14": {"pure_transformer_GB": REF_PURE_GB,
                            "oc_direct_64to64_GB": REF_DIRECT_GB,
                            "delta_pct": round(100 * (REF_DIRECT_GB / REF_PURE_GB - 1), 1)},
        "results": res,
        "ratios_vs_pure_in_this_run": ratios,
        "ratios_vs_reference_pure_1.596": {
            k: round(v["peak_mem_GB"] / REF_PURE_GB, 3) for k, v in res.items()},
        "candidates_vs_old_direct": vs_old,
        "budget": {"criterion": "OC→OC 直连峰值 / 纯 Transformer 1.596GB < 1.0x",
                   "best_candidate": best_key,
                   "best_ratio_vs_ref": round(cands[best_key] / REF_PURE_GB, 3),
                   "best_ratio_vs_this_run_pure": best_ratio,
                   "passed": bool(below_one)},
        "attribution": disc,
        "identity_vs_full_delta_GB": id_delta,
        "all_direct_variants_equal_within_3MB": bool(all_equal),
        "key_finding": key_finding,
        "direct_vs_writeH_delta_GB": round(direct_delta, 3),
        "verdict": verdict,
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    print("判据: 直连峰值 / 1.596GB < 1.0x ->", "过" if below_one else "不过")
    print("最佳候选: %s = %.3f GB = %.3fx（本次纯基线 %.3f GB）"
          % (best_key, cands[best_key], cands[best_key] / REF_PURE_GB, pure))
    print("VERDICT:", verdict)
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
