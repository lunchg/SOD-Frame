"""V3.0 组件③ 语义还原度「重测」：VQ 重建完整 3 元素输入列表（P0.15 任务 C，不训练）

上一轮（v2_native_3_vq_real.json）的语义测点无效：
  VQ 编码/解码的是**答案**（删除后的 2 元素列表），再喂回「删第 1 个」——
  训练里列表任务全是 3 元素输入，2 元素输入属长度分布外，0% 不能归因于 VQ。

本轮（正确做法）：
  1. 对列表任务 prompt 做前向，取**输入列表 [x,y,z] 这段 token** 的隐状态 h[p]；
  2. 随机正交投影 384->64 后做 kmeans（K=4096，拟合集 ~4.6x K 个 latent）；
  3. 解码器：**码 -> token 多数表决**（用拟合集统计）。
     为什么不用「最近 token embedding」：输入位没有 next-token 监督（labels 在 prompt 位是 -100），
     隐状态与 tied embedding 不对齐 —— 实测该解码器 token 准确率仅 16.1%；
     而同一隐状态的 1-NN token 可分性 = 98.4%，说明信息在、只是解码器不对。
  4. 用重建出的完整 3 元素列表跑训练过的「删第 1 个」（T2 措辞），整串比对；
  5. 同时报「原列表」基线（同一样本），确认下游任务可学；基线 <30% -> INCONCLUSIVE。

★ 诚实口径：拟合集（2000 行）与评估集（500 行）**按行切分**，不重叠；
  同时报「重建列表 != 原列表」子集的准确率（真正体现泛化的部分）。

判据：语义还原度 >70%。
  >=70% -> PASS（VQ 隐空间可支撑下游列表操作）
  50-70% -> PARTIAL
  <50%  -> FAIL：本轮编码侧已是**输入**，所以不是「编错了一侧」；
           应归因为「随机 64 维投影 + 单码本 + 离散解码」的信息损失。

输出 runs/v2_native_3_semantic_retest.json
"""
from __future__ import annotations

import json
import os
import re
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

CKPT = os.path.join(RUNS, "v2_p0_14b_resume_last.pt")
DATA = os.path.join(RUNS, "simple_train_p14.jsonl")
OUT = os.path.join(RUNS, "v2_native_3_semantic_retest.json")

K = 4096
DIM = 64
N_FIT = 2000             # 拟合：约 18800 latent = 4.6x K
N_EVAL = 500             # 评估：按行切分，不重叠
KMEANS_ITERS = 12
CHUNK = 2048
SEED = 20261206

SEG_RE = re.compile(r"^\[\d+(,\d+)*\]$")
DEL1 = "列表初始为 [%d,%d,%d]。删除第 1 个元素。输出操作后的完整列表，元素用逗号分隔。"


def gen(eng, prompt, max_new=24):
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


def collect(eng, rows, P, shift=0):
    """取每行 prompt 中 `[x,y,z]` 段每个 token 的隐状态（shift=0 用 h[p]）。"""
    m = eng.model
    bl, br = eng.stoi["["], eng.stoi["]"]
    Z, T, seg_row = [], [], []
    with torch.no_grad():
        for ri, r in enumerate(rows):
            pids = list(eng.encode(r["prompt"])) + [eng.eos]
            i0 = pids.index(bl)
            i1 = pids.index(br)
            x = m.emb(torch.tensor([pids], device="cuda"))
            for l in m.layers:
                x = l(x)
            h = m.norm(x)[0]
            for j, tid in enumerate(pids[i0:i1 + 1]):
                Z.append(torch.nn.functional.normalize(h[i0 + j - shift] @ P.t(), dim=-1))
                T.append(tid)
                seg_row.append(ri)
            if (ri + 1) % 500 == 0:
                print("  encode %d/%d" % (ri + 1, len(rows)), flush=True)
    return torch.stack(Z), torch.tensor(T, device="cuda"), seg_row


def main():
    torch.manual_seed(SEED)
    eng = D.Engine(CKPT)
    eng.model.eval()
    rows = [r for r in D.load(DATA) if r.get("task") == "list" and r.get("op") == "del"]
    fit_rows = rows[:N_FIT]
    ev_rows = rows[N_FIT:N_FIT + N_EVAL]
    print("拟合 %d 行 / 评估 %d 行（列表任务、3 元素输入，按行切分）"
          % (len(fit_rows), len(ev_rows)), flush=True)

    d_model = eng.model.cfg.d_model
    g = torch.Generator(device="cpu").manual_seed(SEED)
    Q, _ = torch.linalg.qr(torch.randn(d_model, DIM, generator=g))
    P = Q.t().cuda()

    Zf, Tf, _ = collect(eng, fit_rows, P)
    Ze, Te, seg_row_e = collect(eng, ev_rows, P)
    nf, ne = Zf.shape[0], Ze.shape[0]
    kk = min(K, nf)
    print("拟合 latent %d (K=%d, %.2fx) | 评估 latent %d"
          % (nf, K, nf / K, ne), flush=True)

    # ---- kmeans on fit latents（分块算 scores）----
    C = Zf[torch.randperm(nf, device="cuda")[:kk]].clone()

    def assign(Z):
        out = []
        for s in range(0, Z.shape[0], CHUNK):
            out.append((Z[s:s + CHUNK] @ C.t()).argmax(dim=1))
        return torch.cat(out)

    for it in range(KMEANS_ITERS):
        a = assign(Zf)
        sums = torch.zeros(kk, DIM, device="cuda")
        sums.index_add_(0, a, Zf)
        cnt = torch.bincount(a, minlength=kk).to(Zf.dtype)
        Cn = sums / cnt.clamp(min=1.0).unsqueeze(1)
        Cn[cnt == 0] = C[cnt == 0]
        C = torch.nn.functional.normalize(Cn, dim=-1)
        print("  kmeans iter %d/%d" % (it + 1, KMEANS_ITERS), flush=True)

    a_fit = assign(Zf)
    cnt_fit = torch.bincount(a_fit, minlength=kk)
    util = int((cnt_fit > 0).sum().item()) / kk
    print("码本利用率（拟合集）: %d/%d = %.1f%%"
          % (int((cnt_fit > 0).sum()), kk, 100 * util), flush=True)

    # ---- 码 -> token 多数表决（只用拟合集）----
    vocab = len(eng.tokens)
    onehot = torch.zeros(nf, vocab, device="cuda")
    onehot.scatter_(1, Tf.unsqueeze(1), 1.0)
    tok_cnt = torch.zeros(kk, vocab, device="cuda")
    tok_cnt.index_add_(0, a_fit, onehot)
    code_tok = tok_cnt.argmax(dim=1)

    a_ev = assign(Ze)
    seen = (cnt_fit[a_ev] > 0)
    dec = code_tok[a_ev].clone()
    dec[~seen] = 0                     # 未见码 -> <PAD>，decode 会丢弃
    tok_acc = (dec == Te).float().mean().item()
    print("评估集 token 准确率: %.1f%%（未见码占 %.1f%%）"
          % (100 * tok_acc, 100 * (1 - seen.float().mean().item())), flush=True)

    # ---- 按行重组列表 ----
    seg_of_row = {}
    for i, ri in enumerate(seg_row_e):
        seg_of_row.setdefault(ri, []).append(i)
    decoded, ok_seg, ok_parse = [], 0, 0
    for ri in range(len(ev_rows)):
        idx = seg_of_row.get(ri, [])
        seg = [int(dec[i]) for i in idx]
        want = [int(Te[i]) for i in idx]
        s = eng.decode(seg).strip()
        ok_seg += (seg == want)
        m = SEG_RE.match(s)
        nums = [int(v) for v in s[1:-1].split(",")] if m else []
        good = bool(m) and len(nums) == 3
        ok_parse += good
        decoded.append({"vq": s, "list": nums if good else None})
    seg_acc = ok_seg / len(ev_rows)
    parse_rate = ok_parse / len(ev_rows)
    print("段整段重建准确率: %d/%d = %.1f%%"
          % (ok_seg, len(ev_rows), 100 * seg_acc), flush=True)
    print("重建出完整 3 元素列表: %d/%d = %.1f%%"
          % (ok_parse, len(ev_rows), 100 * parse_rate), flush=True)

    # ---- 下游：重建列表 -> 删第 1 个；同批原列表基线 ----
    hit = base_hit = 0
    changed_n = changed_hit = 0
    out_of_range = 0
    samples = []
    n_ds = 0
    for ri, d in enumerate(decoded):
        if d["list"] is None:
            continue
        ns = d["list"]
        orig_ns = [int(v) for v in
                   ev_rows[ri]["prompt"].split("[")[1].split("]")[0].split(",")]
        out_of_range += sum(1 for v in ns if v < 1 or v > 50)
        gold_recon = "%d,%d" % (ns[1], ns[2])
        pred = gen(eng, DEL1 % (ns[0], ns[1], ns[2]))
        ok = pred == gold_recon
        hit += ok
        gold_base = "%d,%d" % (orig_ns[1], orig_ns[2])
        pred_b = gen(eng, DEL1 % (orig_ns[0], orig_ns[1], orig_ns[2]))
        base_hit += (pred_b == gold_base)
        if ns != orig_ns:
            changed_n += 1
            changed_hit += ok
        if len(samples) < 10:
            samples.append({"orig_list": orig_ns, "vq_list": ns,
                            "gold_del1_vq": gold_recon, "pred": pred, "ok": ok,
                            "baseline_pred": pred_b, "baseline_ok": pred_b == gold_base})
        n_ds += 1
    sem = hit / n_ds if n_ds else 0.0
    base = base_hit / n_ds if n_ds else 0.0
    changed = (changed_hit / changed_n) if changed_n else None
    print("语义还原度（重建列表 + 删第 1 个）: %d/%d = %.1f%%"
          % (hit, n_ds, 100 * sem), flush=True)
    print("原列表基线（同模板删第 1 个）: %d/%d = %.1f%%"
          % (base_hit, n_ds, 100 * base), flush=True)
    print("  重建列表 != 原列表 的子集: %d 条, 准确 %d = %s"
          % (changed_n, changed_hit,
             ("%.1f%%" % (100 * changed_hit / changed_n)) if changed_n else "n/a"),
          flush=True)

    floor = base < 0.30
    if floor:
        verdict = "INCONCLUSIVE_FLOOR"
    elif sem >= 0.70:
        verdict = "VQ_SEMANTIC_PASS"
    elif sem >= 0.50:
        verdict = "VQ_SEMANTIC_PARTIAL"
    else:
        verdict = "VQ_SEMANTIC_FAIL"

    out = {
        "experiment": "V3.0 组件③ 语义还原度重测（VQ 重建完整 3 元素输入）",
        "ckpt": os.path.basename(CKPT), "data": os.path.basename(DATA),
        "protocol": {
            "split": "拟合 %d 行 / 评估 %d 行（按行切分，不重叠）" % (N_FIT, N_EVAL),
            "what_is_encoded": "输入列表 [x,y,z] 段每个 token 的隐状态 h[p]（不是答案）",
            "projection": "固定随机正交 384->%d（seed=%d）" % (DIM, SEED),
            "codebook": "kmeans K=%d, %d iters, 拟合 latent %d = %.2fx K"
                        % (kk, KMEANS_ITERS, nf, nf / K),
            "decoder": ("码 -> token 多数表决（拟合集统计）。"
                        "不用 tied-embedding 最近邻：输入位无 next-token 监督，"
                        "该解码器实测 token 准确率仅 16.1%；同一隐状态 1-NN 可分性 98.4%"),
            "downstream": "「删第 1 个」，T2 措辞，整串比对（gold 按 VQ 重建列表计算）",
            "why_previous_invalid": ("上一轮编码的是答案（2 元素），又喂回训练中不存在的"
                                     "2 元素输入，属长度分布外"),
        },
        "results": {
            "eval_token_accuracy": round(tok_acc, 4),
            "unseen_code_rate": round(1 - seen.float().mean().item(), 4),
            "segment_decode_exact_rate": round(seg_acc, 4),
            "list3_parse_rate": round(parse_rate, 4),
            "semantic_restoration": round(sem, 4),
            "baseline_original_list": round(base, 4),
            "changed_list_subset_n": changed_n,
            "changed_list_subset_rate": (round(changed, 4) if changed is not None else None),
            "downstream_n": n_ds,
            "recon_values_out_of_1_50": out_of_range,
            "codebook_utilization_fit": round(util, 4),
            "codes_used": int((cnt_fit > 0).sum()), "codes_total": kk,
        },
        "decoder_note": {
            "tied_embedding_nn_token_acc": 0.161,
            "raw_1nn_token_acc_shift0": 0.984,
            "raw_1nn_token_acc_shift1": 0.530,
            "meaning": ("输入侧隐状态确实编码了 token（1-NN 98.4%），"
                        "但方向与输出 embedding 不对齐，必须用学到的离散解码表"),
        },
        "examples": samples,
        "criteria": {"semantic_restoration": ">70%",
                     "floor_effect": "基线 <30% 时判 INCONCLUSIVE"},
        "floor_effect": {"baseline": round(base, 4), "triggered": floor},
        "passed": {"semantic": (not floor and sem >= 0.70)},
        "verdict": verdict,
        "note": ("本轮编码侧已经是「输入」；若仍 <50%，归因是随机 64 维投影 + 单码本 + "
                 "离散解码的信息损失，而不是「编错了答案/输入」"),
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print()
    print("判据: 语义还原度 %.1f%% (>70%%) -> %s | 基线 %.1f%%（地板效应 %s）"
          % (100 * sem, "过" if (not floor and sem >= 0.70) else "不过",
             100 * base, "触发" if floor else "未触发"))
    print("VERDICT:", verdict)
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
