# -*- coding: utf-8 -*-
"""
P0.74  原生框架「可信对照起点」训练器（批量化版，CE-only）

为什么新开一个脚本而不改 p5d3c10_run.py：
  - p5d3c10_run.py 是跑过几十轮历史实验的脚本，它的 B=1 与 cross-sample 队列耦合，
    改它会破坏历史可复现性；
  - 本轮只需要「纯 CE、两臂同预算」的对照起点，逻辑比老脚本简单得多。

与老脚本保持同口径的地方（改口径就没有可比性）：
  - 词表：runs/sod_v1_vocab.json（108 字符级 token），prompt/答案后面都接 <EOS>
  - 序列：ids = prompt + answer；labels = prompt 部分 -100（只在答案上算 CE）
  - cfg：sod_v1_config.get_config(preset)，与 P0 各轮同一套
  - 损失：**只留 CE**（不加 L_write / ent / div / L_contrast），单变量原则
  - 评测：与 v2_p0_70A_native_baseline.py 同一套贪心解码（max_new=8，遇 EOS 停）

与老脚本的唯一区别（也是本轮的目的）：
  - 按长度分桶组批，每步 B 条（默认 16），而非每步 1 条
  - 评测集用算式级留出集：holdout_interp（同分布新算式）/ holdout_ext（数值外推）

用法：
  py -3.11 scripts/v2_p0_74_train_batched.py --arm base --batch 16 --epochs 5
  py -3.11 scripts/v2_p0_74_train_batched.py --arm sea_all_matrix --batch 16 --epochs 5
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "runs")

import sod_layer as SL            # noqa: E402
from sod_v1_config import get_config   # noqa: E402

TRAIN = os.path.join(RUNS, "simple_split_v1_train.jsonl")
HOLD_INTERP = os.path.join(RUNS, "simple_split_v1_holdout_interp.jsonl")
HOLD_EXT = os.path.join(RUNS, "simple_split_v1_holdout_ext.jsonl")
VOCAB = os.path.join(RUNS, "sod_v1_vocab.json")

EOS = 2
PAD = 0
MAX_NEW = 8


# ---------------------------------------------------------------- 数据
def load_vocab():
    tok = json.load(open(VOCAB, encoding="utf-8"))["tokens"]
    return tok, {t: i for i, t in enumerate(tok)}


def encode(s, stoi, unk=3):
    return [stoi.get(c, unk) for c in s]


def read_jsonl(p):
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def build_train(rows, stoi, max_len):
    data = []
    for r in rows:
        p = encode(r["prompt"], stoi) + [EOS]
        a = encode(r["answer"], stoi) + [EOS]
        if len(p) + len(a) <= max_len:
            data.append((p, a))
    return data


def make_batches(data, batch, rng, bucket_mult=8):
    """按长度分桶组批：先按长度排序切块，块内打乱，块间打乱。
    这样同一批里长度接近，padding 少；同时保留随机性。"""
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]) + len(data[i][1]))
    chunk = max(batch, batch * bucket_mult)
    batches = []
    for s in range(0, len(order), chunk):
        blk = order[s:s + chunk]
        rng.shuffle(blk)
        for i in range(0, len(blk), batch):
            batches.append(blk[i:i + batch])
    rng.shuffle(batches)
    return batches


def collate(batch_idx, data, device):
    seqs, labs = [], []
    for i in batch_idx:
        p, a = data[i]
        seqs.append(p + a)
        labs.append([-100] * len(p) + a)
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), PAD, dtype=torch.long)
    lb = torch.full((len(seqs), L), -100, dtype=torch.long)
    for k, (s, l) in enumerate(zip(seqs, labs)):
        ids[k, :len(s)] = torch.tensor(s)
        lb[k, :len(l)] = torch.tensor(l)
    return ids.to(device), lb.to(device)


# ---------------------------------------------------------------- 评测
def gen_batch(model, prompts, tokens, stoi, device, max_new=MAX_NEW, chunk=8):
    """批量贪心解码。右 padding + 因果注意力 → pad 在末尾不影响前面位置的 logit。
    逐位置维护每行的真实长度，取 [i, cur_len-1] 的 argmax。"""
    outs = [""] * len(prompts)
    for s in range(0, len(prompts), chunk):
        part = prompts[s:s + chunk]
        cur = [encode(p, stoi) + [EOS] for p in part]
        lens = [len(c) for c in cur]
        L = max(lens)
        ids = torch.full((len(part), L), PAD, dtype=torch.long)
        for i, c in enumerate(cur):
            ids[i, :len(c)] = torch.tensor(c)
        ids = ids.to(device)
        gen = [[] for _ in part]
        done = [False] * len(part)
        with torch.no_grad():
            for _ in range(max_new):
                lg = model(ids)
                nxt = []
                for i in range(len(part)):
                    if done[i]:
                        nxt.append(EOS)
                        continue
                    tok = int(lg[i, lens[i] - 1].argmax())
                    if tok == EOS:
                        done[i] = True
                        nxt.append(EOS)
                    else:
                        gen[i].append(tok)
                        nxt.append(tok)
                if all(done):
                    break
                # 把新 token 写到每行自己的位置上（必要时右侧扩一列）
                if max(lens) + 1 > ids.shape[1]:
                    pad = torch.full((ids.shape[0], 1), PAD, dtype=torch.long, device=device)
                    ids = torch.cat([ids, pad], dim=1)
                for i in range(len(part)):
                    if not done[i]:
                        ids[i, lens[i]] = nxt[i]
                        lens[i] += 1
        for i in range(len(part)):
            outs[s + i] = "".join(tokens[t] for t in gen[i]
                                  if 0 <= t < len(tokens) and t > 2).strip()
    return outs


def eval_kv(model, tokens, stoi, device, kv_path=None):
    """P0.68 KV 检索任务评测：T=16/32/64 三档，各 200 条留出。"""
    path = kv_path or os.path.join(RUNS, "v2_p0_68_kv_eval.json")
    for c in getattr(model, "sea_cells", []) or []:
        c._cum_in = None
    blob = json.load(open(path, encoding="utf-8"))
    samples = blob["samples"] if "samples" in blob else blob
    out = {}
    for T in sorted(samples, key=lambda x: int(x)):
        rows = samples[T]
        preds = gen_batch(model, [r["prompt"] for r in rows], tokens, stoi, device)
        hit = sum(int(p.replace(" ", "") == str(r["answer"]).replace(" ", ""))
                  for p, r in zip(preds, rows))
        out[f"T{T}"] = {"rows": len(rows), "row_exact": round(hit / max(1, len(rows)), 4)}
    return out


def eval_set(model, rows, tokens, stoi, device, tag="", limit=None, rng=None):
    """exact-match，按行 与 按算式 两个口径都报。"""
    if limit and len(rows) > limit:
        by = collections.defaultdict(list)
        for r in rows:
            by[(r["task"], r["tmpl_id"])].append(r)
        pick = []
        per = max(1, limit // max(1, len(by)))
        for k, v in sorted(by.items()):
            vv = v[:]
            (rng or random).shuffle(vv)
            pick.extend(vv[:per])
        rows = pick
    model.eval()
    for c in getattr(model, "sea_cells", []) or []:
        c._cum_in = None
    preds = gen_batch(model, [r["prompt"] for r in rows], tokens, stoi, device)
    eq_seen = {}
    hit = 0
    import re as _re
    for r, pred in zip(rows, preds):
        gold = str(r["answer"]).replace("，", ",").replace(" ", "")
        ok = pred.replace(" ", "") == gold
        hit += int(ok)
        key = (r["task"], tuple(sorted(_re.findall(r"-?\d+", r["prompt"]))), gold)
        eq_seen.setdefault(key, ok)
    model.train()
    n = len(rows)
    eq_hit = sum(1 for v in eq_seen.values() if v)
    return {"tag": tag, "rows": n, "row_exact": round(hit / max(1, n), 4),
            "eqs": len(eq_seen), "eq_exact": round(eq_hit / max(1, len(eq_seen)), 4)}


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="base",
                    choices=["base", "sea_all", "sea_affine_vec", "sea_all_matrix"],
                    help="base=纯 Transformer(no_sea)；sea_all=每层海流块；"
                         "sea_affine_vec=每层海流块+仿射持久状态（向量海，有 a 参数）；"
                         "sea_all_matrix=每层+矩阵海")
    ap.add_argument("--preset", default="0.25oc")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seq-len", type=int, default=384)
    ap.add_argument("--eval-rows", type=int, default=300, help="每 epoch 每集抽多少行评测；0=全量")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--data", default="asls", choices=["asls", "kv"],
                    help="asls=算式级留出集；kv=P0.68 的 KV 检索任务")
    ap.add_argument("--kv-eval", default=None,
                    help="KV 评测文件（默认 runs/v2_p0_68_kv_eval.json），按 T=16/32/64 三档各 200 条")
    ap.add_argument("--a-fixed", type=float, default=None,
                    help="P0.79：把衰减 a 固定为该值（不训练），用于区分『训练推不动』与『任务最优点』")
    ap.add_argument("--chunk", type=int, default=0,
                    help="P0.81：按 chunk 长度分段前向（需 persist_state）。0=不分段。"
                         "矩阵海长序列必须分段，否则 [B,T,n,ds,ds] 状态会撑爆显存")
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="关闭梯度检查点（分段前向 + 变长 chunk 会触发 CheckpointError）")
    ap.add_argument("--answer-isolated", action="store_true",
                    help="P0.89：答案段作为独立 chunk 前向 → 答案位置的注意力看不到 prompt 原文，"
                         "只能通过状态取信息（状态唯一通路）。要求 B=1 且 persist_state")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="产物前缀（默认 v2_p0_74_<arm>_b<batch>）")
    args = ap.parse_args()

    dev = args.device
    tokens, stoi = load_vocab()

    cfg = copy.deepcopy(get_config(args.preset))
    cfg.vocab_size = len(tokens)
    cfg.no_sea = (args.arm == "base")
    cfg.sea_all = (args.arm != "base")
    cfg.matrix_sea = (args.arm == "sea_all_matrix")
    cfg.causal_write = True      # P0.78：泄漏已修，因果写入是硬要求（否则写入看到未来/答案）
    if args.arm == "sea_affine_vec":
        # 有 a 参数的最小形态：仿射持久状态 + 向量海（矩阵海在 4GB 上会被 KV 长序列撑爆）
        cfg.affine_state = True
        cfg.persist_state = True
    if cfg.matrix_sea:
        # sod_layer L281-283：矩阵海必须配仿射状态（affine_state 又要求 persist_state）
        cfg.affine_state = True
        cfg.persist_state = True
    cfg.grad_checkpoint = not args.no_grad_ckpt

    rows = read_jsonl(TRAIN if args.data == "asls" else os.path.join(RUNS, "v2_p0_68_kv_train.jsonl"))
    data = build_train(rows, stoi, args.max_seq_len)
    prefix = args.out or ("v2_p0_74_%s_b%d" % (args.arm, args.batch))

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    model = SL.SODModel(cfg).to(dev)
    model.train()
    n_par = sum(p.numel() for p in model.parameters())
    n_batches = math.ceil(len(data) / args.batch)
    total_steps = int(round(n_batches * args.epochs))

    # P0.79：固定 a（不训练）
    a_fixed_used = None
    if args.a_fixed is not None:
        a_fixed_used = float(args.a_fixed)
        with torch.no_grad():
            for c in model.sea_cells:
                p = c.a_vec_param()
                if getattr(c, "a_param", "softplus") == "logit":
                    p.fill_(math.log(a_fixed_used / (1.0 - a_fixed_used)))
                else:
                    p.fill_(math.log(1.0 / a_fixed_used - 1.0))     # exp(-softplus(x)) = a
                p.requires_grad_(False)
        got = [float(c.a_of().mean()) for c in model.sea_cells] if model.sea_cells else []
        print(f"[a-fixed] 设为 {a_fixed_used} | 实际 a_of 均值 (首层) = "
              f"{got[0] if got else 'n/a'}", flush=True)

    print(f"[cfg] arm={args.arm} preset={args.preset} d_model={cfg.d_model} "
          f"n_layers={cfg.n_layers} no_sea={cfg.no_sea} sea_all={cfg.sea_all} "
          f"matrix_sea={cfg.matrix_sea} params={n_par/1e6:.2f}M", flush=True)
    print(f"[data] train rows(usable)={len(data)} vocab={len(tokens)} "
          f"batch={args.batch} batches/epoch={n_batches} epochs={args.epochs} "
          f"total_steps={total_steps}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(0.03 * total_steps))))  # 3% 线性热身

    ev_in = read_jsonl(HOLD_INTERP)
    ev_ex = read_jsonl(HOLD_EXT)

    log = []
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    step = 0
    ep = 0
    while step < total_steps:
        ep += 1
        batches = make_batches(data, args.batch, rng)
        run_loss, run_n = 0.0, 0
        t_ep = time.time()
        for bidx in batches:
            if step >= total_steps:
                break
            ids, lb = collate(bidx, data, dev)
            # 每步开始都清掉跨 chunk 因果均值偏移（否则上一步的 batch 会污染这一步）
            for c in model.sea_cells:
                c._cum_in = None
            if args.answer_isolated and cfg.persist_state:
                # P0.89 状态唯一通路：prompt 单独建状态，答案段作为**独立 chunk** 前向
                # → 答案位置的注意力只能看到答案自身 + 状态，看不到 prompt 原文
                plen = int((lb[0] == -100).sum().item())
                a_ids, a_lab = ids[:, plen:], lb[:, plen:]
                sts = None
                for s0 in range(0, plen, args.chunk or plen):
                    seg = ids[:, s0:min(s0 + (args.chunk or plen), plen)]
                    for c in model.sea_cells:
                        c._cum_in = None if s0 == 0 else getattr(c, "_cum_out", None)
                    lg_p, sts = model(seg, None, state_in=sts, return_state=True)
                lg_a, sts = model(a_ids, None, state_in=sts, return_state=True)
                loss = (F.cross_entropy(lg_p[:, -1], a_lab[:, 0])
                        + F.cross_entropy(lg_a[:, :-1].reshape(-1, lg_a.shape[-1]),
                                          a_lab[:, 1:].reshape(-1), ignore_index=-100))
            elif args.chunk > 0 and cfg.persist_state and ids.shape[1] > args.chunk:
                # P0.81：分段前向（chunk），状态逐段传递；同时线程每层的跨 chunk 因果均值偏移
                sts, parts = None, []
                for s0 in range(0, ids.shape[1], args.chunk):
                    ic = ids[:, s0:s0 + args.chunk]
                    lg, sts = model(ic, None, state_in=sts, return_state=True)
                    parts.append(lg)
                    for c in model.sea_cells:
                        c._cum_in = getattr(c, "_cum_out", None)
                logits = torch.cat(parts, dim=1)
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                       lb[:, 1:].reshape(-1), ignore_index=-100)
            else:
                loss, _ = model(ids, lb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += float(loss.detach()) * len(bidx)
            run_n += len(bidx)
            step += 1
            if step % 200 == 0:
                el = time.time() - t_start
                print(f"  step {step}/{total_steps} ce={run_loss/max(1,run_n):.4f} "
                      f"{(step/el):.2f} step/s", flush=True)
        rec = {"epoch": ep, "steps": step, "ce_train": round(run_loss / max(1, run_n), 4),
               "sec": round(time.time() - t_ep, 1)}
        if not args.no_eval:
            if args.data == "kv":
                rec["kv_eval"] = eval_kv(model, tokens, stoi, dev, args.kv_eval)
                kv = rec["kv_eval"]
                print(f"[eval] ep{ep} ce={rec['ce_train']} " +
                      " ".join(f"T{k}={v['row_exact']:.3f}" for k, v in kv.items()) +
                      f" ({rec['sec']}s)", flush=True)
            else:
                lim = args.eval_rows or None
                rec["holdout_interp"] = eval_set(model, ev_in, tokens, stoi, dev,
                                                tag="interp", limit=lim, rng=rng)
                rec["holdout_ext"] = eval_set(model, ev_ex, tokens, stoi, dev,
                                             tag="ext", limit=lim, rng=rng)
                print(f"[eval] ep{ep} ce={rec['ce_train']} "
                      f"interp row={rec['holdout_interp']['row_exact']:.4f} "
                      f"eq={rec['holdout_interp']['eq_exact']:.4f} | "
                      f"ext row={rec['holdout_ext']['row_exact']:.4f} "
                      f"eq={rec['holdout_ext']['eq_exact']:.4f} "
                      f"({rec['sec']}s)", flush=True)
        log.append(rec)
        torch.save({"model": model.state_dict(), "cfg": vars(cfg), "step": step},
                   os.path.join(RUNS, "%s_last.pt" % prefix))

    # 末次全量评测
    final = {}
    if not args.no_eval:
        if args.data == "kv":
            final["kv_eval_full"] = eval_kv(model, tokens, stoi, dev, args.kv_eval)
            print("[final] " + json.dumps(final, ensure_ascii=False), flush=True)
        else:
            final["holdout_interp_full"] = eval_set(model, ev_in, tokens, stoi, dev, tag="interp_full")
            final["holdout_ext_full"] = eval_set(model, ev_ex, tokens, stoi, dev, tag="ext_full")
            print("[final] " + json.dumps(final, ensure_ascii=False), flush=True)

    out = {
        "experiment": "P0.74 原生对照起点（批量化 CE-only）",
        "script": "scripts/v2_p0_74_train_batched.py",
        "arm": args.arm, "preset": args.preset, "batch": args.batch,
        "epochs": args.epochs, "lr": args.lr, "seed": args.seed,
        "data": args.data, "chunk": args.chunk, "a_fixed": a_fixed_used,
        "final_a_mean_per_layer": ([round(float(c.a_of().mean()), 4) for c in model.sea_cells]
                                   if model.sea_cells else []),
        "peak_MB": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "ms_per_step": round((time.time() - t_start) / max(1, step) * 1000, 1),
        "config": {k: v for k, v in vars(cfg).items() if isinstance(v, (int, float, str, bool))},
        "params_M": round(n_par / 1e6, 3),
        "train_rows": len(data), "steps": step, "wall_sec": round(time.time() - t_start, 1),
        "ckpt": "%s_last.pt" % prefix,
        "log": log, "final": final,
        "notes": [
            "只留 CE（无 L_write/ent/div/L_contrast），单变量原则。",
            "评测集为算式级留出集：interp=同分布新算式，ext=数值外推；两者分开报，不混算。",
            "exact-match 按行与按算式两个口径都报；独立样本单位是算式（见 P0.72 manifest）。",
        ],
    }
    p = os.path.join(RUNS, "%s_report.json" % prefix)
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




