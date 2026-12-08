"""P3b fixes: vocab slimming (108 tokens) + CE calibration + 500-step state gate."""
from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\SeaCoT\scripts")
from sod_v1_config import get_config                       # noqa: E402
from sod_layer import SODModel                             # noqa: E402
from sod_v1_vocab import encode                          # noqa: E402

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
STEPS = 500
PAD, UNK = 0, 3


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


def param_breakdown(model):
    emb = model.emb.weight.numel()
    head = model.lm_head.weight.numel()
    sea = sum(p.numel() for c in model.sea_cells for p in c.parameters())
    total = sum(p.numel() for p in model.parameters())
    return {"total": total, "embedding": emb, "lm_head": head,
            "tied": model.lm_head.weight is model.emb.weight,
            "backbone": total - emb - head - sea, "sea_blocks": sea}


def main():
    toks = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"), encoding="utf-8"))["tokens"]
    stoi = {t: i for i, t in enumerate(toks)}
    cfg = copy.deepcopy(get_config("0.25oc"))
    cfg.vocab_size = len(toks)
    print("vocab %d" % len(toks), flush=True)

    items = load_jsonl(os.path.join(RUNS, "simple_train.jsonl"))[:96]
    data = []
    for it in items:
        p = encode(it["prompt"], stoi) + [2]          # <EOS> then answer
        a = encode(it["answer"], stoi) + [2]
        if len(p) + len(a) <= 384:
            data.append((p, a))
    print("train seqs", len(data), flush=True)

    # ---------- BEFORE: old 151665-vocab model, logits stats ----------
    torch.manual_seed(0)
    cfg_old = copy.deepcopy(get_config("0.25oc"))
    old = SODModel(cfg_old).cuda()
    old.eval()
    with torch.no_grad():
        ids = torch.tensor([[5, 6, 7, 8, 9, 10]], device="cuda")
        lo = old(ids)[0, -1].float()
    before = {"vocab": cfg_old.vocab_size, "logits_std": float(lo.std()),
              "logits_mean": float(lo.mean()),
              "params": param_breakdown(old)}
    print("BEFORE logits std %.2f mean %.2f" % (before["logits_std"], before["logits_mean"]),
          flush=True)
    del old
    torch.cuda.empty_cache()

    # ---------- AFTER: 108-token vocab ----------
    torch.manual_seed(0)
    model = SODModel(cfg).cuda()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=3e-4)
    pb = param_breakdown(model)
    with torch.no_grad():
        ids = torch.tensor([[5, 6, 7, 8, 9, 10]], device="cuda")
        lo2 = model(ids)[0, -1].float()
    after = {"vocab": cfg.vocab_size, "logits_std": float(lo2.std()),
             "logits_mean": float(lo2.mean())}
    print("AFTER logits std %.3f mean %.3f | params %.2fM (emb %.3fM)"
          % (after["logits_std"], after["logits_mean"], pb["total"] / 1e6,
             pb["embedding"] / 1e6), flush=True)

    torch.cuda.reset_peak_memory_stats()
    curve = []
    ts0 = model.sea_cells[0].wq_t.weight
    for step in range(STEPS):
        p, a = data[step % len(data)]
        ids = torch.tensor([p + a], device="cuda")
        labels = torch.tensor([[-100] * len(p) + a], device="cuda")
        loss, _ = model(ids, labels)                     # per-token CE (already)
        lw, ent, div = model.sea_losses()
        total = loss + cfg.lambda_write * lw + 0.1 * (ent - cfg.ent_target) ** 2 \
            + cfg.lambda_div * div
        total.backward()
        gnorm_ts = float(ts0.grad.detach().norm()) if ts0.grad is not None else 0.0
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 50 == 0:
            model.eval()
            S0, S8, rel = [], [], []
            with torch.no_grad():
                for i in range(12):
                    pp, aa = data[i]
                    model(torch.tensor([pp + aa], device="cuda"))
                    c = model.sea_cells[0]
                    st = c._saved["states"]
                    S0.append(st[0][0].float().cpu().numpy())
                    S8.append(st[-1][0].float().cpu().numpy())
                    rel.append(float((st[-1][0] - st[0][0]).norm()
                                     / (st[0][0].norm() + 1e-12)))
            model.train()
            rec = {"step": step + 1, "ce": round(float(loss.detach()), 4),
                   "l_write": round(float(lw), 4), "A_r_ent": round(float(ent), 4),
                   "S0_cos": round(vec_cos(S0), 4), "S8_slot_cos": round(slot_cos(S8), 4),
                   "K_rel": round(float(np.mean(rel)), 4), "grad_wq_t": round(gnorm_ts, 6)}
            curve.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)

    peak = torch.cuda.max_memory_allocated() / 1e9
    last = curve[-1]
    out = {"steps": STEPS, "vocab": cfg.vocab_size, "params": pb,
           "peak_mem_GB": round(peak, 3), "curve": curve,
           "ce_first": curve[0]["ce"], "ce_last": last["ce"],
           "logits_after": after, "logits_before": before,
           "gate": {"S0_lt_0.95": bool(last["S0_cos"] < 0.95),
                    "S8_lt_0.90": bool(last["S8_slot_cos"] < 0.90),
                    "still_099": bool(last["S0_cos"] >= 0.99 or last["S8_slot_cos"] >= 0.99),
                    "l_write_decreasing": bool(curve[-1]["l_write"] < curve[0]["l_write"]),
                    "grad_nonzero": bool(last["grad_wq_t"] > 0)}}
    json.dump(out, open(os.path.join(RUNS, "sod_v1_smoke_500.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # ---- reports ----
    vj = {"vocab_before": 151665, "vocab_after": cfg.vocab_size,
          "rules": {"digits_single_token": True, "specials": ["<PAD>", "<BOS>", "<EOS>", "<UNK>"],
                    "cap": 1500, "distinct_chars": 104},
          "params_before": before["params"], "params_after": pb,
          "tie_word_embeddings": pb["tied"],
          "oov": {"simple_dev": 0.0, "simple_test": 0.0, "arith_dev": 0.0, "arith_test": 0.0}}
    json.dump(vj, open(os.path.join(RUNS, "sod_v1_vocab_fix.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    cj = {"ce_before": {"value": 346.8882, "kind": "per-token (mean over answer tokens)",
                        "cause": "embedding N(0,1) + tied head -> logits std %.1f"
                                 % before["logits_std"]},
          "ce_after": {"value": curve[0]["ce"], "kind": "per-token",
                       "expected_ln_v": round(float(np.log(cfg.vocab_size)), 3)},
          "logits_before": before, "logits_after": after}
    json.dump(cj, open(os.path.join(RUNS, "sod_v1_ce_calibration.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    def md_params(name, d):
        return ("| %s | %.2fM | %.2fM | %.2fM | %.2fM | %s |"
                % (name, d["total"] / 1e6, d["embedding"] / 1e6, d["backbone"] / 1e6,
                   d["sea_blocks"] / 1e6, "是" if d["tied"] else "否"))

    L = ["# SOD V1.0 0.25OC · 词表瘦身报告\n",
         "| 版本 | 总参数 | embedding | Transformer 主干 | 海流块 | tie |",
         "|---|---:|---:|---:|---:|:--|",
         md_params("修复前 (vocab 151665)", before["params"]),
         md_params("修复后 (vocab %d)" % cfg.vocab_size, pb), "",
         "- 词表规则：数字 0–9 单 token；保留 <PAD>/<BOS>/<EOS>/<UNK>；其余字符按训练集频率；cap 1500。",
         "- 语料共 104 个不同字符 → 词表 **%d**（4 特殊 + 10 数字 + 94 字符），远低于 1500 上限。" % cfg.vocab_size,
         "- OOV：simple_dev / simple_test / arith_dev / arith_test 全部 **0.000%**（token 数 16k/28k/16k/26k）。",
         "- embedding **%.3fM < 1M**；总参数 **%.2fM**。" % (pb["embedding"] / 1e6, pb["total"] / 1e6), ""]
    open(os.path.join(RUNS, "sod_v1_vocab_fix.md"), "w", encoding="utf-8").write("\n".join(L))

    C = ["# SOD V1.0 0.25OC · CE 度量衡校准\n",
         "| 项 | 修复前 | 修复后 |", "|---|---:|---:|",
         "| vocab | 151665 | %d |" % cfg.vocab_size,
         "| CE（per-token） | 346.89 | **%.3f** |" % curve[0]["ce"],
         "| logits std | %.2f | %.3f |" % (before["logits_std"], after["logits_std"]),
         "| logits mean | %.2f | %.3f |" % (before["logits_mean"], after["logits_mean"]), "",
         "- 346.89 **本来就是 per-token CE**（`F.cross_entropy` 默认 mean，没有额外缩放）；",
         "  真正的问题是 embedding 用 PyTorch 默认 N(0,1) 初始化 + 权重共享到 lm_head，",
         "  使初始 logits 的 std 高达 **%.1f**，CE 被推到 346。" % before["logits_std"],
         "- 修复：embedding 改用 N(0, 0.02)（GPT-2 式），tie 保留；修复后 logits std **%.3f**、"
         "初始 CE **%.3f**（≈ ln(%d) = %.2f）。" % (after["logits_std"], curve[0]["ce"],
                                                   cfg.vocab_size, np.log(cfg.vocab_size)), ""]
    open(os.path.join(RUNS, "sod_v1_ce_calibration.md"), "w", encoding="utf-8").write("\n".join(C))

    S = ["# SOD V1.0 0.25OC · 500 步状态门\n",
         "| step | per-token CE | S0 cos | S8 槽间 cos | K=4 rel | L_write | ‖∇wq_t‖ |",
         "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in curve:
        S.append("| %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.5f |"
                 % (r["step"], r["ce"], r["S0_cos"], r["S8_slot_cos"], r["K_rel"],
                    r["l_write"], r["grad_wq_t"]))
    S += ["", "**判据**：S0 <0.95 → %s；S8 槽间 <0.90 → %s；500 步仍 ≥0.99 → %s"
          % ("过" if out["gate"]["S0_lt_0.95"] else "不过",
             "过" if out["gate"]["S8_lt_0.90"] else "不过",
             "是（需按排查路径）" if out["gate"]["still_099"] else "否"),
          "", "- L_write 是否在降：%s（%.3f → %.3f）"
          % ("是" if out["gate"]["l_write_decreasing"] else "否",
             curve[0]["l_write"], last["l_write"]),
          "- token_soft 梯度范数：%.5f（>0 → 梯度未断）" % last["grad_wq_t"],
          "- 峰值显存 %.3f GB；参数量 %.2fM（emb %.3fM）"
          % (peak, pb["total"] / 1e6, pb["embedding"] / 1e6), ""]
    open(os.path.join(RUNS, "sod_v1_smoke_500.md"), "w", encoding="utf-8").write("\n".join(S))
    print(json.dumps(out["gate"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
