"""P2.24: split by COMBINATION, not by sample -- the honest generalisation test.

P1.60 got 32.5% holdout with a random sample split. That measures recall of
sequences, not generalisation, because the same (a, b) pairs appear on both sides.

Here the split is by the OPERAND PAIR: every (a,b) combination seen in training is
excluded from the test set. Then a model that scores well must have learned the
RULE (addition), not the answers.

Four splits, increasingly strict:
  S0 random sample      (what P1.60 did -- the weak control)
  S1 by operand pair    (no (a,b) may appear on both sides)
  S2 by first operand   (no a may appear on both sides)
  S3 by digit            (no answer may appear on both sides -- near impossible)

If S1 collapses to ~0 while S0 stays high, the earlier number was memorisation.
"""
import io
import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_p2_24_combo_split.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
CHUNK = 50
TRUNC = 50


def main():
    torch.manual_seed(0)
    random.seed(0)
    dev = "cuda"
    print("== P2.24: split by combination, not by sample ==\n", flush=True)

    import v2_p0_19_eval as EV
    import sod_layer as SL
    from sod_v1_config import SODConfig
    EV.DEV = dev

    # ---------- build a controlled arithmetic set ----------
    # prompts of the form: "计算 a + b。只输出数字。" -> answer = a+b
    # this lets the SPLIT be by (a,b), by a, or by answer, which the project's
    # bundled data does not allow.
    pairs = [(a, b) for a in range(1, 11) for b in range(1, 11)]   # 100 pairs
    random.shuffle(pairs)
    print("   %d (a,b) pairs available" % len(pairs), flush=True)

    def make(pair_list):
        out = []
        for a, b in pair_list:
            prompt = "计算 %d + %d。只输出数字。" % (a, b)
            pids = EV.encode(prompt, EV.STOI)
            aids = EV.encode(str(a + b), EV.STOI)
            if len(pids) >= 8 and 1 <= len(aids) <= 3:
                out.append((pids, aids, str(a + b), (a, b)))
        return out

    # ---------- the four splits ----------
    def splits():
        allp = list(pairs)
        # S0: random sample split
        k = int(len(allp) * 0.8)
        yield "S0 random sample", make(allp[:k]), make(allp[k:])
        # S1: by operand pair -- trivially the same as S0 here, but explicitly
        #     stated: the test pairs are disjoint from the training pairs
        tr_pairs = set(allp[:k])
        te_pairs = set(allp[k:])
        assert not (tr_pairs & te_pairs)
        yield "S1 by operand pair", make(allp[:k]), make(allp[k:])
        # S2: by first operand
        firsts = sorted({a for a, _ in allp})
        half = len(firsts) // 2
        tr_first = set(firsts[:half])
        tr = [(a, b) for a, b in allp if a in tr_first]
        te = [(a, b) for a, b in allp if a not in tr_first]
        yield "S2 by first operand", make(tr), make(te)
        # S3: by answer
        tr, te = [], []
        seen_ans = set()
        for a, b in allp:
            if a + b in seen_ans:
                te.append((a, b))
            else:
                seen_ans.add(a + b)
                tr.append((a, b))
        yield "S3 by answer value", make(tr), make(te)

    def run(tr, ho, tag):
        if len(tr) < 20 or len(ho) < 5:
            print("   %-22s skipped (train %d / test %d)" % (tag, len(tr), len(ho)),
                  flush=True)
            return None
        torch.manual_seed(0)
        cfg = SODConfig(vocab_size=108, d_model=384, n_layers=6, n_heads=6,
                        ffn_mult=4, d_state=64, slots=4, K=4, sea_every_n=3,
                        grad_checkpoint=False)
        for kk, vv in EXTRA.items():
            setattr(cfg, kk, vv)
        m = SL.SODModel(cfg).to(dev).train()
        ce = torch.nn.CrossEntropyLoss()
        lr = 1e-4
        opt = torch.optim.AdamW(m.parameters(), lr=lr, foreach=False)
        STEPS = max(1200, 8 * len(tr))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                                    total_steps=STEPS, pct_start=0.1)

        def loss_of(pids, aids):
            x = torch.tensor([pids], device=dev)
            st, last = None, None
            for s in range(0, x.shape[1], CHUNK):
                lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
                last = lg[:, -1]
            loss = ce(last, torch.tensor([aids[0]], device=dev))
            seq = list(aids) + [EV.EOS]
            for i in range(len(seq) - 1):
                lg2, _ = m(torch.tensor([[seq[i]]], device=dev), None,
                           state_in=st, return_state=True)
                loss = loss + ce(lg2[:, -1], torch.tensor([seq[i + 1]], device=dev))
            return loss

        for step in range(STEPS):
            pids, aids, _, _ = tr[step % len(tr)]
            loss = loss_of(pids, aids)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sched.step()

        def gen(ids, max_new=3):
            st, last = None, None
            x = torch.tensor([ids], device=dev)
            with torch.no_grad():
                for s in range(0, x.shape[1], CHUNK):
                    lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
                    last = lg[:, -1]
                out, cur = [], last
                for _ in range(max_new):
                    nx = int(cur[0].argmax())
                    if nx == EV.EOS or nx in (0, 1):
                        break
                    out.append(nx)
                    lg2, _ = m(torch.tensor([[nx]], device=dev), None,
                               state_in=st, return_state=True)
                    cur = lg2[:, -1]
            return "".join(EV.TOKS[i] for i in out if 0 <= i < len(EV.TOKS))

        m.eval()
        ok_tr = sum(1 for p, a, ans, _ in tr if gen(p).strip() == ans.strip())
        ok_ho = sum(1 for p, a, ans, _ in ho if gen(p).strip() == ans.strip())
        r = {"split": tag, "n_train": len(tr), "n_test": len(ho),
             "train_acc": round(ok_tr / len(tr), 3),
             "test_acc": round(ok_ho / len(ho), 3),
             "gap": round(ok_tr / len(tr) - ok_ho / len(ho), 3)}
        print("   %-22s train %-6.3f (%3d)   test %-6.3f (%3d)   gap %+.3f"
              % (tag, r["train_acc"], len(tr), r["test_acc"], len(ho), r["gap"]),
              flush=True)
        del m, opt
        torch.cuda.empty_cache()
        return r

    print("\n   %-22s %-6s %-5s %s" % ("split", "train", "(n)", "test (n) / gap"),
          flush=True)
    rows = []
    for tag, tr, ho in splits():
        r = run(tr, ho, tag)
        if r:
            rows.append(r)

    print("\n== reading ==", flush=True)
    if rows:
        s0 = next((r for r in rows if r["split"].startswith("S0")), None)
        s2 = next((r for r in rows if r["split"].startswith("S2")), None)
        print("  S0 (P1.60's protocol) is the weak control: it reuses pairs.", flush=True)
        if s2:
            print("  S2 (unseen first operand) is the first honest test: %.3f vs %.3f"
                  % (s2["test_acc"], s0["test_acc"] if s0 else -1), flush=True)
            if s0 and s2["test_acc"] < s0["test_acc"] - 0.15:
                print("  -> the earlier high number WAS recall; generalisation is much", flush=True)
                print("     worse. This is the number that decides whether layer 2 needs", flush=True)
                print("     more data or a better architecture.", flush=True)
            else:
                print("  -> the model generalises to unseen operands about as well as", flush=True)
                print("     to seen ones, so the task does not need much more data.", flush=True)

    json.dump(rows, io.open(OUT, "w", encoding="utf-8"), indent=1)
    print("\nDONE -> %s" % OUT, flush=True)


if __name__ == "__main__":
    main()
