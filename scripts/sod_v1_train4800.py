"""SOD V1.0 0.25OC · 4800-step run with rank monitoring and three checkpoints.

Protections:
  every 500 steps: S0 cross-sample cos, rank(S0) (SVD >1% max), S8 slot cos, K rel change
  1000: S0 cos >0.97 -> lambda_write 0.5 -> 1.0
  2000: S0 cos still >0.97 -> add Gaussian noise (std 0.02) to the token_soft input H
  3500: if S0 cos >0.95 -> stop and report (do not blindly finish)
Final gate: S0 cos <0.85 and rank(S0) >= 2, S8 slot cos <0.70 -> save ckpt_sod_v1_025.pt
"""
from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\SeaCoT\scripts")
from sod_v1_config import get_config                    # noqa: E402
from sod_layer import SODModel                          # noqa: E402
from sod_v1_vocab import encode                       # noqa: E402

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
STEPS = 4800
LR = 3e-4
NOISE_STD = 0.02


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def vec_cos(mats):
    M = np.stack([m.reshape(-1) for m in mats])
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    C = M @ M.T
    n = C.shape[0]
    return float((C.sum() - n) / (n * (n - 1)))


def slot_cos(mats):
    A = np.stack(mats)
    A = A / (np.linalg.norm(A, axis=2, keepdims=True) + 1e-12)
    n = A.shape[0]
    vals = []
    for i in range(A.shape[1]):
        C = A[:, i, :] @ A[:, i, :].T
        vals.append(float((C.sum() - n) / (n * (n - 1))))
    return float(np.mean(vals))


def rank_sv(mat, frac=0.01):
    s = np.linalg.svd(mat, compute_uv=False)
    return int((s > frac * s[0]).sum()) if s[0] > 0 else 0, [round(float(x / s[0]), 4) for x in s[:6]]


def main():
    toks = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"), encoding="utf-8"))["tokens"]
    stoi = {t: i for i, t in enumerate(toks)}
    cfg = copy.deepcopy(get_config("0.25oc"))
    cfg.vocab_size = len(toks)
    items = load_jsonl(os.path.join(RUNS, "simple_train.jsonl"))
    data = []
    for it in items:
        p = encode(it["prompt"], stoi) + [2]
        a = encode(it["answer"], stoi) + [2]
        if len(p) + len(a) <= 384:
            data.append((p, a))
    print("train seqs %d | vocab %d" % (len(data), len(toks)), flush=True)

    torch.manual_seed(0)
    model = SODModel(cfg).cuda()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)
    lam_write = 0.5
    noise_on = False
    ckpts = {}
    curve = []
    t0 = __import__("time").time()
    torch.cuda.reset_peak_memory_stats()
    for step in range(STEPS):
        p, a = data[step % len(data)]
        ids = torch.tensor([p + a], device="cuda")
        labels = torch.tensor([[-100] * len(p) + a], device="cuda")
        loss, _ = model(ids, labels)
        lw, ent, div = model.sea_losses()
        total = loss + lam_write * lw + 0.1 * (ent - cfg.ent_target) ** 2 + 0.1 * div
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 500 == 0:
            model.eval()
            S0, S8, rel, s0m = [], [], [], []
            with torch.no_grad():
                for i in range(12):
                    pp, aa = data[i]
                    model(torch.tensor([pp + aa], device="cuda"))
                    st = model.sea_cells[0]._saved["states"]
                    S0.append(st[0][0].float().cpu().numpy())
                    S8.append(st[-1][0].float().cpu().numpy())
                    s0m.append(st[0][0].float().cpu().numpy())
                    rel.append(float((st[-1][0] - st[0][0]).norm()
                                     / (st[0][0].norm() + 1e-12)))
            model.train()
            rk, sv = rank_sv(np.stack(s0m)[0])        # rank of one sample's [slots, ds]
            rk_cross, _ = rank_sv(np.stack([m.reshape(-1) for m in S0]))
            rec = {"step": step + 1, "ce": round(float(loss.detach()), 4),
                   "S0_cos": round(vec_cos(S0), 4), "S0_rank": rk,
                   "S0_rank_cross": rk_cross, "S8_slot_cos": round(slot_cos(S8), 4),
                   "K_rel": round(float(np.mean(rel)), 4), "l_write": round(float(lw), 4),
                   "lambda_write": lam_write, "noise": noise_on,
                   "sv_top6": sv, "elapsed_s": round(__import__("time").time() - t0, 1)}
            curve.append(rec)
            print(json.dumps({k: rec[k] for k in ("step", "ce", "S0_cos", "S0_rank",
                                                  "S8_slot_cos", "K_rel", "l_write")},
                             ensure_ascii=False), flush=True)
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__,
                        "step": step + 1}, os.path.join(RUNS, "ckpt_sod_v1_%04d.pt" % (step + 1)))
            if step + 1 == 1000 and rec["S0_cos"] > 0.97:
                lam_write = 1.0
                print("  [protect] lambda_write -> 1.0", flush=True)
            if step + 1 == 2000 and rec["S0_cos"] > 0.97:
                for c in model.sea_cells:
                    c.h_noise_std = NOISE_STD
                noise_on = True
                print("  [protect] token_soft input noise std=%.2f ON" % NOISE_STD, flush=True)
            if step + 1 == 3500 and rec["S0_cos"] > 0.95:
                print("  [protect] S0 cos %.4f > 0.95 at 3500 -> stop and report" % rec["S0_cos"],
                      flush=True)
                break

    last = curve[-1]
    final_ok = bool(last["S0_cos"] < 0.85 and last["S0_rank"] >= 2 and last["S8_slot_cos"] < 0.70)
    slow_fork = bool(0.85 <= last["S0_cos"] <= 0.95 and last["S0_rank"] >= 3)
    ckpt_final = None
    if final_ok:
        ckpt_final = os.path.join(RUNS, "ckpt_sod_v1_025.pt")
        torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": last["step"]},
                   ckpt_final)
    out = {"steps": last["step"], "target_steps": STEPS, "vocab": len(toks),
           "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
           "curve": curve, "final": last,
           "gate": {"S0_lt_0.85": bool(last["S0_cos"] < 0.85),
                    "rank_ge_2": bool(last["S0_rank"] >= 2),
                    "S8_lt_0.70": bool(last["S8_slot_cos"] < 0.70)},
           "all_pass": final_ok, "slow_fork_can_expand": slow_fork,
           "ckpt": ckpt_final, "lambda_write_final": lam_write, "noise_final": noise_on}
    json.dump(out, open(os.path.join(RUNS, "sod_v1_train_4800.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump({"final": last, "curve": curve},
              open(os.path.join(RUNS, "sod_v1_s0_rank.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    L = ["# SOD V1.0 0.25OC · 4800 步（rank 监控 + 三级检查点）\n",
         "| step | CE | S0 cos | **rank(S0)** | S8 槽间 | K=4 rel | L_write | λ_write | noise |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|:--|"]
    for r in curve:
        L.append("| %d | %.3f | %.4f | **%d** | %.3f | %.3f | %.3f | %.1f | %s |"
                 % (r["step"], r["ce"], r["S0_cos"], r["S0_rank"], r["S8_slot_cos"],
                    r["K_rel"], r["l_write"], r["lambda_write"], "on" if r["noise"] else "off"))
    L += ["", "## 检查点", "",
          "- 1000 步：S0 cos %.4f → %s" % (curve[1]["S0_cos"],
                                          "λ_write 提到 1.0" if curve[1]["S0_cos"] > 0.97 else "维持 0.5"),
          "- 2000 步：S0 cos %.4f → %s" % (curve[3]["S0_cos"],
                                          "开 token_soft 输入噪声 0.02" if noise_on else "不加噪声"),
          "- 3500 步：S0 cos %.4f、rank %d → %s" % (curve[6]["S0_cos"], curve[6]["S0_rank"],
                                                   "继续" if curve[6]["S0_cos"] <= 0.95 else "按保护停下"),
          "", "## 最终判定（4800 步）", "",
          "| 判据 | 阈值 | 实测 | 判定 |", "|---|---:|---:|:--|",
          "| S0 跨样本 cos | <0.85 | %.4f | %s |" % (last["S0_cos"], "过" if last["S0_cos"] < 0.85 else "不过"),
          "| rank(S0) | ≥2 | %d | %s |" % (last["S0_rank"], "过" if last["S0_rank"] >= 2 else "不过"),
          "| S_K 槽间 cos (K=4，规格记为 S8) | <0.70 | %.4f | %s |" % (last["S8_slot_cos"], "过" if last["S8_slot_cos"] < 0.70 else "不过"),
          "", "**总判定：%s**" % ("全过 → 保存 ckpt_sod_v1_025.pt，可扩 0.5OC"
                                  if final_ok else
                                  ("S0 分叉但慢（0.85–0.95 且 rank≥3）→ 扩 0.5OC 时容量更大，可以扩"
                                   if slow_fork else "不全过 → 不扩 0.5OC，回写入端修 token_soft")),
          "", "- 峰值显存 %.2f GB；参数量 %.2fM" % (torch.cuda.max_memory_allocated() / 1e9,
                                                    out["params_M"]), ""]
    open(os.path.join(RUNS, "sod_v1_train_4800.md"), "w", encoding="utf-8").write("\n".join(L))
    print(json.dumps(out["gate"], ensure_ascii=False), flush=True)
    print("final: cos %.4f rank %d s8 %.4f | pass=%s slow=%s"
          % (last["S0_cos"], last["S0_rank"], last["S8_slot_cos"], final_ok, slow_fork), flush=True)


if __name__ == "__main__":
    main()
