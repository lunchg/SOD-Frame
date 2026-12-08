"""n163: do task vectors from different domains interfere? The one unmeasured assumption.

The architecture the owner described is two parallel layer-2 branches over a FROZEN base:

    context knowledge --train--> expert A          (independent, activatable)
    context knowledge --train--> refine -> layer-2 (independent, activatable)
                                        |
    layer-1 base: frozen, never updated

Because the base never moves, the "model collapse" risk of iterated context distillation
(Shumailov et al. 2024) does not apply here -- there is no moving teacher loop. What is NOT
resolved by freezing is the OTHER risk: layer-2 blocks are activated together, and if their
updates point in the same direction they will fight. The literature measures task-vector
similarity and reports near-orthogonality for bioacoustic classifiers (cosine 0.01-0.09,
isca-archive 2026/nihal26) but that is a different modality and says nothing about text.

So this measures it here. The question the numbers answer:

    LOW cosine  -> the blocks are nearly independent, they can be summed or averaged when
                   several are active, and the architecture is sound
    HIGH cosine -> the blocks encode the same direction, activating two together will
                   double-count it, and they need routing instead of addition

Method: take one frozen base, fine-tune it on three genuinely different corpora (prose,
code, and a synthetic instruction set), form d_i = theta_i - theta_0 and report pairwise
cosine on the flattened vectors, at both the whole-model and per-tensor level. Per-tensor
matters because a whole-model average can look orthogonal while the output layer -- where the
behaviour actually lives -- is strongly aligned.

Everything is measured on this machine with the project's own model; nothing is quoted.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n163_task_vector_cosine.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
# mixed_corpus lives at the project root, not in scripts/
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "scripts") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "scripts"))


def say(*a):
    print(*a, flush=True)


def cos(a, b):
    na, nb = a.norm(), b.norm()
    if float(na) < 1e-12 or float(nb) < 1e-12:
        return 0.0
    return float((a @ b) / (na * nb))


def main():
    say("== task-vector cosine between domains ==")
    say("  a whole-model scalar hides per-tensor structure, so both are reported.")

    # ---------- build the base and three fine-tuned variants, all in fp32 on CPU ----------
    import determinism as D
    import oc_enc
    import sod_layer as SL
    from sod_v1_config import SODConfig

    D.make_deterministic(warn_only=True)
    D.seed_everything(0)
    enc = oc_enc.OCEncoder()
    V = len(enc)

    def fresh():
        torch.manual_seed(0)
        cfg = SODConfig(vocab_size=V, grad_checkpoint=False, d_model=384,
                        n_layers=2, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=2)
        for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                     ("persist_state", True), ("affine_state", True), ("causal_write", True)):
            setattr(cfg, k, v)
        cfg.wo_r_zero_init = False
        return SL.SODModel(cfg)

    # small, fast, deliberately *different* corpora
    corpora = {}
    # 1) prose: the shipped novel text
    p = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
    if os.path.exists(p):
        with io.open(p, "rb") as fh:
            fh.seek(50_000_000)
            corpora["prose"] = fh.read(300_000).decode("utf-8", errors="ignore")
    # 2) code: python
    p = os.path.join(ROOT, "data", "corpus", "github_python_decoded_v2.txt")
    if os.path.exists(p):
        with io.open(p, "rb") as fh:
            corpora["code"] = fh.read(300_000).decode("utf-8", errors="ignore")
    # 3) instruction-ish: the QA template corpus.
    # make_answer_sample returns a list of token IDS (verified by calling it), not text, so
    # the ids are decoded -- "".join(...) over ids raised "expected str, got int".
    import mixed_corpus
    corpora["instruct"] = "".join(
        enc.decode(mixed_corpus.make_answer_sample(
            __import__("random").Random(i), enc,
            mixed_corpus.FIELD_TEMPLATES[0].format(
                n=mixed_corpus.NAMES[i % 16], p=mixed_corpus.PLACES[i % 6],
                v="%04d" % (1000 + i * 37 % 8000)),
            mixed_corpus.NAMES[i % 16], "%04d" % (1000 + i * 37 % 8000),
            mixed_corpus.PLACES[i % 6],
            mixed_corpus.ASK_TEMPLATES[i % 8], True))
        for i in range(400))

    for k, v in corpora.items():
        say("  corpus %-9s %8d chars" % (k, len(v)))

    base = fresh()
    theta0 = {k: v.detach().clone().float() for k, v in base.state_dict().items()}

    T, B, STEPS = 128, 4, 300
    vectors = {}
    for name, text in corpora.items():
        m = fresh()
        m.load_state_dict({k: v for k, v in base.state_dict().items()}, strict=True)
        ids = enc.encode(text)
        if len(ids) < T * B * 2:
            say("  %s too short, skipped" % name)
            continue
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, foreach=False)
        ce = torch.nn.CrossEntropyLoss()
        m.train()
        torch.manual_seed(1)
        for step in range(STEPS):
            off = (step * T * B) % max(1, len(ids) - T * B - 1)
            chunk = ids[off:off + T * B + 1]
            if len(chunk) < T * B + 1:
                break
            x = torch.tensor(chunk[:-1], dtype=torch.long).view(B, T)
            y = torch.tensor(chunk[1:], dtype=torch.long).view(B, T)
            lg, _ = m(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, V), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            d = {k: (v.float() - theta0[k]) for k, v in m.state_dict().items()}
        vectors[name] = d
        say("  trained %-9s %d steps, |delta| = %.3f"
            % (name, STEPS, sum(float(t.norm()) ** 2 for t in d.values()) ** 0.5))

    names = list(vectors.keys())
    say("\n== pairwise cosine ==")
    say("  %-22s %8s" % ("pair", "cosine"))
    results = {"pairs": {}, "per_tensor": {}}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            # flattened over all tensors
            va = torch.cat([vectors[a][k].flatten() for k in sorted(vectors[a])])
            vb = torch.cat([vectors[b][k].flatten() for k in sorted(vectors[b])])
            c = cos(va, vb)
            say("  %-22s %8.4f" % ("%s vs %s" % (a, b), c))
            results["pairs"]["%s|%s" % (a, b)] = round(c, 4)
            # per-tensor, looking for the ones that ARE aligned
            top = []
            for k in sorted(vectors[a]):
                if k not in vectors[b]:
                    continue
                ck = cos(vectors[a][k].flatten(), vectors[b][k].flatten())
                top.append((ck, k))
            top.sort(reverse=True)
            results["per_tensor"]["%s|%s" % (a, b)] = {
                "max": [round(top[0][0], 4), top[0][1]] if top else None,
                "min": [round(top[-1][0], 4), top[-1][1]] if top else None,
                "above_0.5": [t[1] for t in top if t[0] > 0.5][:6],
            }
            if top:
                say("       most aligned tensor: %-40s %7.4f" % (top[0][1][:40], top[0][0]))
                say("       least aligned      : %-40s %7.4f" % (top[-1][1][:40], top[-1][0]))

    # ---------------- verdict ----------------
    vals = list(results["pairs"].values())
    worst = max(vals) if vals else 0.0
    mean = sum(vals) / len(vals) if vals else 0.0
    say("\n== reading ==")
    say("  frozen literature reference: bioacoustic task vectors cosine 0.01-0.09 (near-orthogonal)")
    say("  measured here, text domains: mean %.3f, worst %.3f" % (mean, worst))
    if worst < 0.3:
        verdict = ("NEARLY ORTHOGONAL (mean %.3f, worst %.3f): layer-2 blocks from different "
                   "domains can be active together and summed without double-counting. The "
                   "architecture is sound as described." % (mean, worst))
    elif worst < 0.7:
        verdict = ("PARTIALLY ALIGNED (mean %.3f, worst %.3f): summing two active blocks "
                   "will double-count part of the update. Routing (one block at a time) is "
                   "safer than addition when both apply." % (mean, worst))
    else:
        verdict = ("STRONGLY ALIGNED (mean %.3f, worst %.3f): the blocks point the same way, "
                   "so the domains are not as separate as intended and adding them would "
                   "amplify one direction. Needs routing, not addition." % (mean, worst))
    say("  -> %s" % verdict)

    json.dump({"pairs": results["pairs"], "per_tensor": results["per_tensor"],
               "mean": round(mean, 4), "worst": round(worst, 4),
               "corpora": {k: len(v) for k, v in corpora.items()},
               "steps": STEPS, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
