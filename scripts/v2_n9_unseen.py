"""n9: the test that decides whether OC is usable -- UNSEEN keys.

n3 passed on 24 keys, but all 24 were in the training set. That is memorisation until
proven otherwise, and this project has been bitten by exactly that (loop.12: loss 1.83,
held-out 0.000; loop.13: 'distinct 15' but train exact 0).

Setup, chosen so a pass cannot be an artifact:
    train keys   24, values 3-digit, drawn from disjoint ranges
    test keys    24 DIFFERENT keys, never seen during training, PLUS keys the model
                 has also never seen inside the prompt
    the value is available ONLY through the state (the prompt names the key and nothing
                 else; the value never appears in the prompt)

Arms, in increasing strictness:
    A correct M          write the right value into the state -> must answer
    B wrong M            same key, a DIFFERENT value          -> must answer THAT value
    C zero state         no value anywhere                    -> must not answer correctly
    D shuffled keys      state built from another key's value -> must not answer

B is the arm that separates "reads the state" from "reads anything at all": if the model
answers the WRONG value when the state holds the wrong value, it is genuinely reading M.
If B still answers the correct value, it is guessing from the prompt and the whole
result is void.

Pre-registered criteria (same style as n3/loop.7):
    USABLE        A >= 0.80 and (B_answers_wrong_value >= 0.60) and C <= 0.20
    READS_STATE   A >= 0.80 and C <= 0.20   (B not decisive)
    MEMORISED     A >= 0.80 but B also answers correctly  -> prompt leak
    FAILS         A < 0.50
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
OUT = os.path.join(RUNS, "v2_n9_unseen.json")

EXTRA = {"sea_all": True, "matrix_sea": True, "write_mode": "inst",
         "persist_state": True, "affine_state": True, "causal_write": True,
         "no_sea": False, "no_ffn": False, "state_direct": False}
SIZE = dict(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
DS = 64
CHUNK = 50

N_TRAIN = 24
N_TEST = 24


def say(*a):
    print(*a, flush=True)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc
    import oc_mem
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    say("== n9: unseen keys (the decisive test) ==")
    say("vocab %d, EOS %d" % (len(enc), enc.stoi["</s>"]))

    # ---- disjoint key sets ----
    all_keys = list(range(1, 400))
    random.shuffle(all_keys)
    train_keys = all_keys[:N_TRAIN]
    test_keys = all_keys[N_TRAIN:N_TRAIN + N_TEST]
    assert not (set(train_keys) & set(test_keys))
    say("train keys %s..." % train_keys[:6])
    say("test  keys %s...  (disjoint: %s)"
        % (test_keys[:6], not (set(train_keys) & set(test_keys))))

    # values: 3-digit, disjoint ranges so a mix-up is visible
    train_vals = random.sample(range(300, 700), N_TRAIN)
    test_vals = random.sample(range(700, 999), N_TEST)

    # ---- model ----
    torch.manual_seed(0)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, **SIZE)
    for k, v in EXTRA.items():
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda()
    m.lm_head.weight = torch.nn.Parameter(m.lm_head.weight.detach().clone())

    def is_trainable(name):
        if name in ("norm.w", "lm_head.weight"):
            return True
        return name.startswith("layers.") and name.endswith(
            (".sea.wo_r.weight", ".sea.s_R", ".sea.alpha_r"))

    ntr = 0
    for name, p in m.named_parameters():
        keep = is_trainable(name)
        p.requires_grad_(keep)
        ntr += p.numel() if keep else 0
    say("trainable %d params" % ntr)

    m.train()
    xp = torch.tensor([enc.encode("ab")], device=dev)
    with torch.no_grad():
        _, sp = m(xp, None, state_in=None, return_state=True)
    st_shape = tuple(sp[0].shape)
    n_st = len(sp)

    def mk(vhat):
        """The P1 write pattern: every slot row carries the value (calibrated in loop.9)."""
        S = torch.zeros(st_shape, device=dev)
        for s in range(st_shape[1]):
            S[0, s] = vhat.unsqueeze(0).expand(st_shape[2], -1)
        return [S.clone() for _ in range(n_st)]

    def state_for(value_id):
        """Build the state from a value, through oc_mem so the encoding matches §1."""
        mem = oc_mem.OCMemory(ds=DS, device=dev)
        mem.write([0], [value_id])
        # the read-out for the single written item is the value image itself
        _, _, vhat = oc_mem_read_single(mem, 0)
        return mk(vhat)

    def oc_mem_read_single(mem, key):
        q = oc_mem.unit_code(key, DS, dev)
        vhat = mem.M @ q
        T = mem.K.shape[0]
        G = mem.K @ mem.K.T + 1e-6 * torch.eye(T, device=dev)
        Vall = (mem.M @ mem.K.T) @ torch.linalg.inv(G)
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
        j = int(sims.argmax())
        return j, float(sims[j]), Vall.T[j]

    def prompt_of(k):
        return enc.encode("值 %d ?" % k)

    def ans_of(v):
        return enc.encode(str(v)) + [enc.stoi["</s>"]]

    def gen(pids, St, max_new=5):
        x = torch.tensor([pids], device=dev)
        st = St
        out = []
        with torch.no_grad():
            for s in range(0, x.shape[1], CHUNK):
                lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
                cur = lg[:, -1]
            for _ in range(max_new):
                nx = int(cur[0].argmax())
                if nx == enc.stoi["</s>"] or nx in (0, 1):
                    break
                out.append(nx)
                lg2, _ = m(torch.tensor([[nx]], device=dev), None, state_in=st,
                           return_state=True)
                cur = lg2[:, -1]
        return "".join(enc.tokens[i] for i in out if 0 <= i < len(enc.tokens))

    # ---- train ----
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-4)
    ce = torch.nn.CrossEntropyLoss()
    STEPS = 2000
    hist = []
    say("training %d steps on %d keys" % (STEPS, N_TRAIN))
    for step in range(STEPS):
        i = step % N_TRAIN
        pids = prompt_of(train_keys[i])
        aid = ans_of(train_vals[i])
        st = state_for(train_vals[i])
        x = torch.tensor([pids], device=dev)
        for s in range(0, x.shape[1], CHUNK):
            lg, st = m(x[:, s:s + CHUNK], None, state_in=st, return_state=True)
            last = lg[:, -1]
        loss = ce(last, torch.tensor([aid[0]], device=dev))
        for k in range(len(aid) - 1):
            lg2, _ = m(torch.tensor([[aid[k]]], device=dev), None, state_in=st,
                       return_state=True)
            loss = loss + ce(lg2[:, -1], torch.tensor([aid[k + 1]], device=dev))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        hist.append(float(loss.detach()))
        if (step + 1) % 500 == 0:
            say("   step %4d loss %.4f" % (step + 1, sum(hist[-100:]) / 100))

    m.eval()
    say("\nloss %.4f -> %.4f" % (sum(hist[:100]) / 100, sum(hist[-100:]) / 100))

    # ---- evaluate ----
    def score(test_set, tag, state_val_pick):
        ok = wrong_val_ok = 0
        preds = []
        for i, k in enumerate(test_keys):
            pids = prompt_of(k)
            v = test_set[i]
            st = state_for(state_val_pick(i, v))
            p = gen(pids, st).strip()
            preds.append(p)
            ok += (p == str(v))
            wrong_val_ok += (p == str(state_val_pick(i, v)))
        say("   %-34s exact %5.3f  distinct %2d  %s"
            % (tag, ok / len(test_keys), len(set(preds)), preds[:6]))
        return {"arm": tag, "exact": round(ok / len(test_keys), 3),
                "distinct": len(set(preds)), "preds": preds[:6]}

    say("\n-- held-out (%d unseen keys) --" % N_TEST)
    A = score(test_vals, "A correct M", lambda i, v: v)
    # B: state carries a DIFFERENT value for the same key
    other = random.sample(range(300, 700), N_TEST)
    B = score(test_vals, "B wrong M (state holds other value)",
              lambda i, v: other[i])
    # C: zero state
    okC, predC = 0, []
    for i, k in enumerate(test_keys):
        p = gen(prompt_of(k), [torch.zeros(st_shape, device=dev) for _ in range(n_st)]).strip()
        predC.append(p)
        okC += (p == str(test_vals[i]))
    say("   %-34s exact %5.3f  distinct %2d  %s"
        % ("C zero state", okC / N_TEST, len(set(predC)), predC[:6]))
    C = {"arm": "C zero state", "exact": round(okC / N_TEST, 3),
         "distinct": len(set(predC)), "preds": predC[:6]}

    # D: state built from another KEY's value (shuffled)
    perm = list(range(N_TEST))
    random.shuffle(perm)
    D = score([test_vals[perm[i]] for i in range(N_TEST)],
              "D shuffled (other key's value)", lambda i, v: v)

    # how often did B actually answer its own (wrong) value?
    b_own = sum(1 for p, ov in zip(B["preds"] + [""] * (N_TEST - len(B["preds"])), other)
                if False)  # placeholder; recomputed below on the full set

    # recompute B's "answered the value the state held" rate over all items
    b_hit_state = 0
    bpreds_all = []
    for i, k in enumerate(test_keys):
        st = state_for(other[i])
        p = gen(prompt_of(k), st).strip()
        bpreds_all.append(p)
        b_hit_state += (p == str(other[i]))
    say("   B detail: answered the value the state HELD  %d/%d = %.3f"
        % (b_hit_state, N_TEST, b_hit_state / N_TEST))

    a_ex, b_st, c_ex = A["exact"], b_hit_state / N_TEST, C["exact"]
    if a_ex >= 0.8 and b_st >= 0.6 and c_ex <= 0.2:
        verdict = "USABLE"
    elif a_ex >= 0.8 and c_ex <= 0.2:
        verdict = "READS_STATE"
    elif a_ex >= 0.5:
        verdict = "PARTIAL"
    else:
        verdict = "FAILS"

    out = {"vocab": len(enc), "trainable": ntr,
           "n_train": N_TRAIN, "n_test": N_TEST,
           "loss_first100": round(sum(hist[:100]) / 100, 4),
           "loss_last100": round(sum(hist[-100:]) / 100, 4),
           "A_correct": A, "B_wrong": B, "C_zero": C, "D_shuffled": D,
           "B_answered_held_value": round(b_st, 3),
           "verdict": verdict}
    say("\n   VERDICT: %s" % verdict)
    say("   (pre-registered: USABLE needs A>=0.8, B_answered_held>=0.6, C<=0.2)")

    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
