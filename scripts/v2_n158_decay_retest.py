"""n158: does the decay initialisation explain "the state carries no content"?

Everything this project concluded about the sea state -- n120 corr -0.074, n121 +0.100,
n131 preference 0.500, n135 top-10 0.100, n153 state-arm COPY 0.000 -- was measured with
`a = 0.5`. The model audit found why that value was never noticed:

    a = exp(-softplus(log_lambda)), log_lambda init 0, softplus(0) = ln 2
      => a = 0.5, half-life ONE token, and a^256 underflows to exactly 0.0 in fp32.

A state whose memory half-life is one token cannot hold content by construction, so "the
state carries no content" was partly a statement about the initialisation. n158 re-runs the
decisive test with a=0.999 (half-life 693 tokens, the value oc_mem.py already used).

Design, so the comparison is fair:

    ARM A   a_init 0.500   the old configuration, trained from scratch
    ARM B   a_init 0.999   the fix, trained from scratch, everything else identical

    same corpus range, same steps, same QA mix, same seed for the data order
    each arm trained just long enough to have a usable state without pretending to be a
    real pretrain -- the question is whether the state can carry the fact AT ALL

Scored with n153's instrument but built correctly this time:
    COPY      the model reproduces the planted number when the state carries the fact
    CONTROL   the model reproduces the WRONG number when the state carries a different
              fact (if both arms produce the same output regardless of the state, the
              state_in path is dead and neither number means anything)
    NO-STATE  baseline with state_in=None

The CONTROL arm is the one n153 lacked: without it, COPY=0 cannot be distinguished from
"state_in is not wired".
"""
import io
import json
import os
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n158_decay_retest.json")
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

STEPS = 3000


def say(*a):
    print(*a, flush=True)


def build(enc, a_init, seed=0):
    import sod_layer as SL
    from sod_v1_config import SODConfig
    torch.manual_seed(seed)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    cfg.a_init = a_init
    return SL.SODModel(cfg).cuda(), cfg


def train(model, enc, steps, qa_ratio=0.3, T=128, B=8, lr=3e-4, label=""):
    import mixed_corpus
    import train_seacot
    stream = train_seacot.CorpusWindow(enc, CORPUS, 0.0, 300.0,
                                       chars_per_window=(T + 1) * 4, seed=0)
    stream = mixed_corpus.MixedQASource(enc, stream, qa_ratio=qa_ratio, seed=0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
    ce = torch.nn.CrossEntropyLoss()
    model.train()
    acc = []
    t0 = time.time()
    for step in range(1, steps + 1):
        xs, ys = [], []
        guard = 0
        while len(xs) < B and guard < 200:
            ids = stream.sample(T + 1)
            guard += 1
            if ids is None:
                continue
            xs.append(torch.tensor(ids[:-1], dtype=torch.long))
            ys.append(torch.tensor(ids[1:], dtype=torch.long))
        if len(xs) < B:
            continue
        x = torch.stack(xs).cuda()
        y = torch.stack(ys).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        if not torch.isfinite(loss):
            opt.zero_grad()
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
        opt.step()
        for c in getattr(model, "sea_cells", []):
            if hasattr(c, "update_readout_ema"):
                c.update_readout_ema()
        acc.append(float(loss.detach()))
        if step % 1000 == 0:
            el = time.time() - t0
            say("      [%s] %4d/%d loss %.4f  %.0fs" %
                (label, step, steps, sum(acc[-100:]) / min(100, len(acc)), el))
    return sum(acc[-100:]) / min(100, len(acc))


@torch.no_grad()
def state_of(model, ids, T=256):
    st = None
    for s in range(0, len(ids), T):
        ch = ids[s:s + T]
        if len(ch) < 8:
            break
        x = torch.tensor([ch], device="cuda")
        _, st = model(x, None, state_in=st, return_state=True)
    return [t.detach() for t in st if t is not None] if st else None


@torch.no_grad()
def gen_ids(model, ids, n_gen=6, state=None):
    cur = list(ids)
    out = []
    st = state
    for _ in range(n_gen):
        x = torch.tensor([cur[-1024:]], device="cuda")
        lg, st = model(x, None, state_in=st, return_state=True)
        nxt = int(lg[0, -1].argmax())
        out.append(nxt)
        cur.append(nxt)
    return out


def score(model, enc, facts, state_mode):
    """state_mode: 'own' | 'wrong' | 'none'"""
    copy = 0
    for i, f in enumerate(facts):
        st = None
        if state_mode != "none":
            src = f if state_mode == "own" else facts[(i + 5) % len(facts)]
            st = state_of(model, enc.encode(
                "%s住在城西的老棉纺厂家属院，门牌号是%s。" % (src["name"], src["num"])))
        prompt = enc.encode("<ask>请问%s住在哪里，门牌号是<ans>" % f["name"])
        ids = gen_ids(model, prompt, 6, state=st)
        tgt = enc.encode(f["num"])
        k = min(len(ids), len(tgt))
        copy += int(ids[:k] == tgt[:k])
    return copy / len(facts)


def main():
    import determinism as D
    import oc_enc
    D.make_deterministic(warn_only=True)
    D.seed_everything(0)

    enc = oc_enc.OCEncoder()
    say("vocab %d | %s | %d steps per arm" % (len(enc), torch.cuda.get_device_name(0), STEPS))

    NAMES = ["邝先生", "郇医生", "訾老师", "嵇会计", "仝经理", "芮工程师",
             "贲主任", "逄老板", "郗教授", "隗师傅", "眭主管", "蒯律师"]
    facts = [{"name": n, "num": "%04d" % (1000 + (i * 733) % 8000)}
             for i, n in enumerate(NAMES)]

    results = {}
    for label, a_init in (("a=0.5 (old)", 0.5), ("a=0.999 (fix)", 0.999)):
        say("\n== %s ==" % label)
        model, cfg = build(enc, a_init, seed=0)
        a_val = float(model.sea_cells[0].a_of()[0])
        say("   measured a = %.4f" % a_val)
        final = train(model, enc, STEPS, label=label)
        model.eval()
        row = {"a": round(a_val, 4), "final_loss": round(final, 4)}
        for mode in ("none", "own", "wrong"):
            row[mode] = round(score(model, enc, facts, mode), 3)
            say("   state=%-5s COPY %.3f" % (mode, row[mode]))
        results[label] = row
        torch.save({"model": model.state_dict(), "steps": STEPS, "a_init": a_init},
                   os.path.join(RUNS, "ckpt_n158_%s.pt"
                                % ("a999" if a_init > 0.9 else "a500")))
        del model
        torch.cuda.empty_cache()

    # ---------------- verdict ----------------
    say("\n== reading ==")
    say("   'own' should be high if the state carries the fact;")
    say("   'wrong' should be low AND different from 'own' — that is the control n153 lacked.")
    old, new = results.get("a=0.5 (old)", {}), results.get("a=0.999 (fix)", {})
    say("   %-14s own %.3f | wrong %.3f | none %.3f | gap(own-wrong) %+.3f"
        % ("a=0.5", old.get("own", 0), old.get("wrong", 0), old.get("none", 0),
           old.get("own", 0) - old.get("wrong", 0)))
    say("   %-14s own %.3f | wrong %.3f | none %.3f | gap(own-wrong) %+.3f"
        % ("a=0.999", new.get("own", 0), new.get("wrong", 0), new.get("none", 0),
           new.get("own", 0) - new.get("wrong", 0)))
    gain = new.get("own", 0) - old.get("own", 0)
    control_alive = abs(new.get("own", 0) - new.get("wrong", 0)) > 0.1
    if gain > 0.25 and control_alive:
        verdict = ("THE DECAY WAS THE CONSTRAINT -- a=0.999 lifts state-carried COPY by "
                   "%+.2f and the wrong-state control separates by %.2f, so the state now "
                   "carries addressable content. Every earlier reading of 'the state holds "
                   "nothing' was measured at a one-token half-life." %
                   (gain, new.get("own", 0) - new.get("wrong", 0)))
    elif not control_alive:
        verdict = ("CONTROL DEAD -- own and wrong states give the same output, so state_in is "
                   "not reaching the prediction and neither number means anything.")
    else:
        verdict = ("a=0.999 does not rescue it (%+.2f). The state still does not carry the "
                   "fact, and now that is not an artefact of the decay initialisation." % gain)
    say("   -> %s" % verdict)

    json.dump({"steps": STEPS, "results": results, "gain": round(gain, 3),
               "control_alive": control_alive, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
