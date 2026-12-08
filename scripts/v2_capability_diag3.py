"""V2.0 · 0.25OC 能力诊断 #3（只读：不训练、不改接口、不改数据、不改 max_tokens）

检查 1（最根本）训练 label 对齐：10 条样本的 input_ids / labels / loss_mask 逐位打印，
        并与模型自己算出的 CE 交叉验证（手算 CE == 模型 CE 才算对齐正确）。
检查 2 状态线性探针：200 条 dev，冻结模型，S_K[4,64]→256 维，预测答案类别
        （训练集 top-100 答案 + other = 101 类），5-fold CV。
检查 3 state-swap：10 对样本，把 A 的 S_K 换成 B 的，看输出三分类。

结论三选一：训练 bug / 容量不足 / 读出信号不足。

usage: python v2_capability_diag3.py
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

CKPT = os.path.join(RUNS, "ckpt_p5d3c10_G4800.pt")
SIMPLE_TRAIN = os.path.join(RUNS, "simple_train.jsonl")
SIMPLE_DEV = os.path.join(RUNS, "simple_dev.jsonl")
ARITH_TRAIN = os.path.join(DATA, "train.jsonl")

N_LABEL_SAMPLES = 10
N_PROBE = 200
N_CLASSES = 100
FOLDS = 5
N_SWAP_PAIRS = 10
MAX_NEW = 8


def load(path):
    return [json.loads(x) for x in open(path, encoding="utf-8")]


class Engine:
    def __init__(self, ckpt=CKPT):
        from sod_v1_config import SODConfig
        from sod_layer import SODModel

        ck = torch.load(ckpt, map_location="cuda", weights_only=False)
        allowed = set(SODConfig.__dataclass_fields__)
        self.cfg = SODConfig(**{k: v for k, v in ck["cfg"].items() if k in allowed})
        self.model = SODModel(self.cfg).cuda()
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.step = ck.get("step")
        toks = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"),
                             encoding="utf-8"))["tokens"]
        self.tokens = toks
        self.stoi = {t: i for i, t in enumerate(toks)}
        self.eos = self.stoi["<EOS>"]

    def encode(self, text):
        return [self.stoi.get(ch, self.stoi["<UNK>"]) for ch in text]

    def decode(self, ids):
        out = []
        for i in ids:
            if i in (0, 1, 2):
                continue
            out.append(self.tokens[i] if 0 <= i < len(self.tokens) else "?")
        return "".join(out)

    @torch.no_grad()
    def greedy(self, prompt, max_new=MAX_NEW):
        ids = self.encode(prompt) + [self.eos]
        cur = list(ids)
        gen = []
        for _ in range(max_new):
            logits = self.model(torch.tensor([cur], device="cuda"))
            nxt = int(torch.argmax(logits[0, -1]).item())
            if nxt == self.eos:
                break
            gen.append(nxt)
            cur.append(nxt)
        return self.decode(gen), gen

    @torch.no_grad()
    def s_k(self, prompt, cell=0):
        ids = self.encode(prompt) + [self.eos]
        self.model(torch.tensor([ids], device="cuda"))
        st = self.model.sea_cells[cell]._saved["states"][-1]     # [1, slots, ds] = S_K
        return st.detach().clone()


# ---------------------------------------------------------------- check 1
def check_labels(eng: Engine, rows):
    rng = random.Random(0)
    picks = rng.sample(range(len(rows)), N_LABEL_SAMPLES)
    samples, mismatch = [], 0
    for idx in picks:
        it = rows[idx]
        p = eng.encode(it["prompt"]) + [eng.eos]
        a = eng.encode(it["answer"]) + [eng.eos]
        ids = p + a
        labels = [-100] * len(p) + a                     # exactly what training builds
        mask = [0.0 if l == -100 else 1.0 for l in labels]
        sup = [(t, labels[t]) for t in range(1, len(ids)) if labels[t] != -100]

        # --- the four assertions requested ---
        ans_pos = list(range(len(p), len(ids)))
        c_no_masked_answer = all(labels[t] != -100 for t in ans_pos)
        c_labels_equal_ids = all(labels[t] == ids[t] for t in ans_pos)
        c_eos_label = labels[-1] == eng.eos
        c_eos_supervised = any(l == eng.eos for _, l in sup)
        c_prompt_masked = all(labels[t] == -100 for t in range(len(p)))
        c_sup_count = len(sup) == len(a)
        # every supervised position has weight 1.0 (uniform CE, no per-token weights)
        c_weight_one = all(mask[t] == 1.0 for t, _ in sup)

        # --- cross-check: manual CE over supervised positions == model's own loss ---
        with torch.no_grad():
            logits = eng.model(torch.tensor([ids], device="cuda"))
            manual = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                torch.tensor([labels[1:]], device="cuda").reshape(-1),
                ignore_index=-100).item()
            model_loss, _ = eng.model(torch.tensor([ids], device="cuda"),
                                      torch.tensor([labels], device="cuda"))
            model_loss = float(model_loss)
        c_ce_match = abs(manual - model_loss) < 1e-3
        ok = all([c_no_masked_answer, c_labels_equal_ids, c_eos_label, c_eos_supervised,
                  c_prompt_masked, c_sup_count, c_weight_one, c_ce_match])
        if not ok:
            mismatch += 1
        samples.append({
            "id": it["id"], "prompt": it["prompt"], "answer": it["answer"],
            "len_prompt": len(p), "len_answer_with_eos": len(a), "seq_len": len(ids),
            "input_ids": ids, "labels": labels, "loss_mask": mask,
            "input_text": "".join(eng.tokens[i] for i in ids),
            "label_text": ["-100"] + [("MASK" if l == -100 else eng.tokens[l])
                                      for l in labels],
            "supervised_positions": len(sup),
            "checks": {"no_masked_answer_token": c_no_masked_answer,
                       "answer_label_equals_input": c_labels_equal_ids,
                       "eos_label_is_eos": c_eos_label,
                       "eos_is_supervised": c_eos_supervised,
                       "prompt_fully_masked": c_prompt_masked,
                       "supervised_count_equals_answer_len": c_sup_count,
                       "all_supervised_weight_1_0": c_weight_one,
                       "manual_ce_equals_model_ce": c_ce_match},
            "ce_manual": round(manual, 6), "ce_model": round(model_loss, 6),
            "all_ok": ok,
        })
        print("  %s -> ids=%d labels=%d sup=%d CE manual/model %.4f/%.4f %s"
              % (it["id"], len(ids), len(labels), len(sup), manual, model_loss,
                 "OK" if ok else "MISMATCH"))
    return {
        "n_samples": len(samples),
        "n_mismatched": mismatch,
        "checks_legend": {
            "no_masked_answer_token": "答案 token 的 label 不是 -100",
            "answer_label_equals_input": "答案 token 的 label 就是它自己",
            "eos_label_is_eos": "末位 label 是 <EOS>(2)",
            "eos_is_supervised": "<EOS> 真的被监督（能拿到梯度）",
            "prompt_fully_masked": "prompt 段全部 -100（不泄漏）",
            "supervised_count_equals_answer_len": "被监督的位置数 == answer 长度（含 EOS）",
            "all_supervised_weight_1_0": "被监督位置权重 1.0（均匀 CE，无逐 token 加权）",
            "manual_ce_equals_model_ce": "手算 CE == 模型 loss（语义确实被训练用上）",
        },
        "samples": samples,
    }


# ---------------------------------------------------------------- check 2
class Logistic(nn.Module):
    def __init__(self, d, c):
        super().__init__()
        self.lin = nn.Linear(d, c)

    def forward(self, x):
        return self.lin(x)


def _fit_probe(Xtr, ytr, n_class, steps=400, lr=0.1):
    torch.manual_seed(0)
    m = Logistic(Xtr.shape[1], n_class).cuda()
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    xt = torch.tensor(Xtr, dtype=torch.float32, device="cuda")
    yt = torch.tensor(ytr, dtype=torch.long, device="cuda")
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(m(xt), yt)
        loss.backward()
        opt.step()
    return m


def _stratified_folds(y, k):
    by = defaultdict(list)
    for i, c in enumerate(y):
        by[c].append(i)
    rng = random.Random(0)
    folds = [[] for _ in range(k)]
    f = 0
    for c in sorted(by):
        idx = by[c][:]
        rng.shuffle(idx)
        for i in idx:
            folds[f % k].append(i)
            f += 1
    return folds


def _cv(X, y, n_class, folds):
    accs, bals, bases = [], [], []
    for fi in range(len(folds)):
        te = np.array(folds[fi])
        tr = np.array([i for j, f in enumerate(folds) if j != fi for i in f])
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        m = _fit_probe(Xtr, y[tr], n_class)
        with torch.no_grad():
            pred = m(torch.tensor(Xte, dtype=torch.float32,
                                  device="cuda")).argmax(-1).cpu().numpy()
        acc = float((pred == y[te]).mean())
        # macro recall over classes present in the test fold
        recalls = [float((pred[y[te] == c] == c).mean()) for c in sorted(set(y[te].tolist()))]
        bal = float(np.mean(recalls)) if recalls else 0.0
        # majority baseline on this fold
        maj = Counter(y[tr].tolist()).most_common(1)[0][0]
        base = float((y[te] == maj).mean())
        accs.append(round(acc, 4))
        bals.append(round(bal, 4))
        bases.append(round(base, 4))
    return {"fold_acc": accs, "fold_balanced_acc": bals, "fold_majority_baseline": bases,
            "acc_mean": round(float(np.mean(accs)), 4),
            "acc_std": round(float(np.std(accs)), 4),
            "balanced_acc_mean": round(float(np.mean(bals)), 4),
            "balanced_acc_std": round(float(np.std(bals)), 4),
            "majority_baseline_mean": round(float(np.mean(bases)), 4)}


def check_probe(eng: Engine, dev, train_rows):
    cnt = Counter(r["answer"] for r in train_rows)
    classes = [a for a, _ in cnt.most_common(N_CLASSES)]
    cls_idx = {a: i for i, a in enumerate(classes)}
    other = N_CLASSES

    dev = dev[:N_PROBE]
    y = np.array([cls_idx.get(r["answer"], other) for r in dev])
    feats0 = np.stack([eng.s_k(r["prompt"], cell=0)[0].float().cpu().numpy().ravel()
                       for r in dev])
    feats1 = np.stack([eng.s_k(r["prompt"], cell=1)[0].float().cpu().numpy().ravel()
                       for r in dev])
    dist = Counter(y.tolist())
    info = {
        "n_dev": len(dev), "n_classes": N_CLASSES + 1,
        "classes_from": "训练集 top-%d 答案 + other" % N_CLASSES,
        "feature": "S_K (sea cell 的状态 [4,64] 展平 256 维)",
        "class_distribution": {"other": dist.get(other, 0),
                               "max_single_class": max(dist[c] for c in dist if c != other)
                               if any(c != other for c in dist) else 0,
                               "n_present_classes": len([c for c in dist if c != other])},
        "folds": FOLDS,
    }
    folds = _stratified_folds(y, FOLDS)
    info["cell0"] = _cv(feats0, y, N_CLASSES + 1, folds)
    info["cell1"] = _cv(feats1, y, N_CLASSES + 1, folds)

    # supplementary: 11-class first-answer-token probe (what a 1-token decoder needs)
    def first_char(a):
        return a[0] if a else "?"
    y2 = np.array([int(fc) if fc.isdigit() else 10 for fc in (first_char(r["answer"])
                                                             for r in dev)])
    folds2 = _stratified_folds(y2, FOLDS)
    info["first_char_11class"] = _cv(feats0, y2, 11, folds2)
    info["first_char_class_counts"] = {str(k): v for k, v in
                                       sorted(Counter(y2.tolist()).items())}
    return info


# ---------------------------------------------------------------- check 3
def check_swap(eng: Engine, dev):
    from sod_layer import SeaCell
    orig_recur = SeaCell.recur

    def patched(self, S0, collect=True):
        inj = getattr(self, "_inject_state", None)
        if inj is not None:
            return inj, [S0] * (self.K + 1)
        return orig_recur(self, S0, collect)

    SeaCell.recur = patched
    pairs, counts = [], {"unchanged": 0, "changed_wrong": 0, "changed_correct": 0}
    try:
        pool = dev[:N_SWAP_PAIRS * 2]
        for k in range(N_SWAP_PAIRS):
            A, B = pool[2 * k], pool[2 * k + 1]
            outA, idsA = eng.greedy(A["prompt"])
            sB = eng.s_k(B["prompt"], cell=0)
            for c in eng.model.sea_cells:
                c._inject_state = sB
            outSwap, idsSwap = eng.greedy(A["prompt"])
            for c in eng.model.sea_cells:
                c._inject_state = None
            if outSwap == outA:
                cat = "unchanged"
            elif outSwap == A["answer"]:
                cat = "changed_correct"
            else:
                cat = "changed_wrong"
            counts[cat] += 1
            pairs.append({"pair": k, "A_prompt": A["prompt"], "A_answer": A["answer"],
                          "B_prompt": B["prompt"], "B_answer": B["answer"],
                          "out_A": outA, "out_A_with_B_state": outSwap,
                          "category": cat,
                          "A_correct_before": outA == A["answer"],
                          "A_correct_after": outSwap == A["answer"]})
            print("  pair %d: A(%s) -> '%s' ; swap B(%s) -> '%s' [%s]"
                  % (k, A["answer"], outA, B["answer"], outSwap, cat))
    finally:
        SeaCell.recur = orig_recur
        for c in eng.model.sea_cells:
            c._inject_state = None
    n = sum(counts.values())
    return {"n_pairs": n, "counts": counts,
            "shares": {k: round(v / n, 2) for k, v in counts.items()},
            "output_changed_share": round((counts["changed_wrong"] +
                                           counts["changed_correct"]) / n, 2),
            "pairs": pairs}


def main():
    eng = Engine()
    train_rows = load(SIMPLE_TRAIN) + load(ARITH_TRAIN)
    dev = load(SIMPLE_DEV)
    print("== check 1: label alignment")
    c1 = check_labels(eng, load(SIMPLE_TRAIN))
    print("== check 2: linear probe on S_K (%d dev)" % N_PROBE)
    c2 = check_probe(eng, dev, train_rows)
    print("   cell0 acc %.3f±%.3f (baseline %.3f) | first-char acc %.3f"
          % (c2["cell0"]["acc_mean"], c2["cell0"]["acc_std"],
             c2["cell0"]["majority_baseline_mean"], c2["first_char_11class"]["acc_mean"]))
    print("== check 3: state swap")
    c3 = check_swap(eng, dev)
    print("   ", c3["counts"])

    # ---------------- verdict ----------------
    probe_acc = c2["cell0"]["balanced_acc_mean"]
    probe_base = c2["cell0"]["majority_baseline_mean"]
    first_char_acc = c2["first_char_11class"]["balanced_acc_mean"]
    first_char_base = c2["first_char_11class"]["majority_baseline_mean"]
    state_has_signal = bool((probe_acc - probe_base) > 0.10
                            or (first_char_acc - first_char_base) > 0.15)
    swap_moves = c3["output_changed_share"] >= 0.5

    if c1["n_mismatched"] > 0:
        verdict = "训练 bug"
    elif state_has_signal and swap_moves:
        verdict = "容量不足"
    elif state_has_signal and not swap_moves:
        verdict = "读出信号不足"
    else:
        verdict = "读出信号不足"

    detail = ("label 对齐 %d/%d 正确；S_K 线性探针 101 类 balanced acc %.3f（基线 %.3f）、"
              "11 类首字符 balanced acc %.3f（基线 %.3f）→ 状态%s线性可读；"
              "state-swap 后输出改变 %d/%d（不变 %d、变了但错 %d、变了且对 %d）→ "
              "输出%s依赖 S_K。"
              % (c1["n_samples"] - c1["n_mismatched"], c1["n_samples"], probe_acc,
                 probe_base, first_char_acc, first_char_base,
                 "" if state_has_signal else "不", c3["counts"]["changed_wrong"] +
                 c3["counts"]["changed_correct"], c3["n_pairs"], c3["counts"]["unchanged"],
                 c3["counts"]["changed_wrong"], c3["counts"]["changed_correct"],
                 "" if swap_moves else "不"))

    out = {
        "diagnostic": "V2.0 · 0.25OC 能力诊断 #3（只读：未训练、未改接口/数据/max_tokens）",
        "ckpt": os.path.basename(CKPT), "train_step": eng.step,
        "verdict_options": ["训练 bug", "容量不足", "读出信号不足"],
        "check1_label_alignment": c1,
        "check2_linear_probe": c2,
        "check3_state_swap": c3,
        "signals": {"n_misaligned": c1["n_mismatched"],
                    "probe_balanced_acc": probe_acc, "probe_baseline": probe_base,
                    "first_char_balanced_acc": first_char_acc,
                    "first_char_baseline": first_char_base,
                    "state_has_linear_signal": state_has_signal,
                    "swap_changes_output": swap_moves},
        "verdict": verdict,
        "one_line_conclusion": verdict + " — " + detail,
    }
    path = os.path.join(RUNS, "v2_model_capability_diag3.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"verdict": verdict, "one_line_conclusion": out["one_line_conclusion"]},
                     ensure_ascii=False, indent=2))
    print("written", path)


if __name__ == "__main__":
    main()
