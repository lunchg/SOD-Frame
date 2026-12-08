"""n164: task-vector cosine, weighted by parameter count.

n163 reported mean 0.053 / worst 0.244 and called the domains "nearly orthogonal", but its
per-tensor table was dominated by single-element tensors: `s_R`, `alpha_r`, `log_lambda` and
`norm.w` are scalars or near-scalars, and for a scalar the cosine is +/-1 by definition. They
appeared as "most aligned, 1.0000" in every pair, which is arithmetic, not a finding.

A whole-model flattened cosine has the OPPOSITE problem: `emb.weight` is 8801 x 384 = 3.4M of
the model's parameters, so the flattened vector is mostly the embedding and the scalar reads
whatever the embedding says, hiding every other tensor.

So this measures the thing the architecture actually depends on:

    for each tensor, its own cosine AND its share of the parameter count
    then the parameter-weighted mean, per pair
    and the same restricted to the tensors that carry real weight

The layer-2 blocks only have to coexist if they are being ADDED, so the number that matters
is the weighted mean; a single 3-parameter tensor with cosine 1.0 is noise.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n164_task_vector_weighted.json")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def say(*a):
    print(*a, flush=True)


def cos(a, b):
    na, nb = float(a.norm()), float(b.norm())
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float((a @ b) / (na * nb))


def main():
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

    corpora = {}
    p = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
    if os.path.exists(p):
        with io.open(p, "rb") as fh:
            fh.seek(50_000_000)
            corpora["prose"] = fh.read(300_000).decode("utf-8", errors="ignore")
    p = os.path.join(ROOT, "data", "corpus", "github_python_decoded_v2.txt")
    if os.path.exists(p):
        with io.open(p, "rb") as fh:
            corpora["code"] = fh.read(300_000).decode("utf-8", errors="ignore")
    import mixed_corpus
    corpora["instruct"] = "".join(
        enc.decode(mixed_corpus.make_answer_sample(
            __import__("random").Random(i), enc,
            mixed_corpus.FIELD_TEMPLATES[0].format(
                n=mixed_corpus.NAMES[i % 16], p=mixed_corpus.PLACES[i % 6],
                v="%04d" % (1000 + i * 37 % 8000)),
            mixed_corpus.NAMES[i % 16], "%04d" % (1000 + i * 37 % 8000),
            mixed_corpus.PLACES[i % 6], mixed_corpus.ASK_TEMPLATES[i % 8], True))
        for i in range(400))

    base = fresh()
    theta0 = {k: v.detach().clone().float() for k, v in base.state_dict().items()}
    total_params = sum(t.numel() for t in theta0.values())

    T, B, STEPS = 128, 4, 300
    vectors = {}
    for name, text in corpora.items():
        m = fresh()
        m.load_state_dict(base.state_dict(), strict=True)
        ids = enc.encode(text)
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
            vectors[name] = {k: (v.float() - theta0[k]) for k, v in m.state_dict().items()}
        say("  trained %-9s |delta| %.2f" % (name, sum(float(t.norm()) ** 2
                                                       for t in vectors[name].values()) ** 0.5))

    names = list(vectors)
    say("\n== per-tensor cosine, with each tensor's share of the model ==")
    say("  %-34s %8s %9s %8s" % ("tensor", "params", "share", "cos"))
    results = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            rows = []
            # lm_head.weight and emb.weight are TIED (sod_layer ties them), so the same
            # 3.4M parameters appeared twice and made up 62% of the weighted mean on their
            # own. Counting a tied tensor once is the only way the average means anything.
            seen_shapes = set()
            for k in sorted(vectors[a]):
                if k not in vectors[b]:
                    continue
                if k in ("lm_head.weight", "emb.weight"):
                    key = ("tied", tuple(vectors[a][k].shape))
                    if key in seen_shapes:
                        say("  (skipping %s: tied to a tensor already counted)" % k)
                        continue
                    seen_shapes.add(key)
                n = vectors[a][k].numel()
                c = cos(vectors[a][k].flatten(), vectors[b][k].flatten())
                rows.append((n, c, k))
            rows.sort(reverse=True)
            big = [r for r in rows if r[0] >= 0.01 * total_params]
            # parameter-weighted mean over ALL tensors, and over the big ones only
            wsum = sum(n * c for n, c, _ in rows)
            ntot = sum(n for n, _, _ in rows)
            wmean = wsum / ntot if ntot else 0.0
            bw = sum(n * c for n, c, _ in big)
            bn = sum(n for n, _, _ in big)
            bwmean = bw / bn if bn else 0.0
            say("\n  pair %s vs %s" % (a, b))
            for n, c, k in rows[:6]:
                say("  %-34s %8d %8.3f%% %8.4f" % (k[:34], n, 100 * n / total_params, c))
            say("  %-34s %8s %8s %8.4f" % ("PARAMETER-WEIGHTED MEAN", "", "", wmean))
            say("  %-34s %8s %8s %8.4f  (tensors >=1%% of params)"
                % ("weighted mean, big tensors", "", "", bwmean))
            results["%s|%s" % (a, b)] = {
                "weighted": round(wmean, 4),
                "weighted_big": round(bwmean, 4),
                "top": [[k, n, round(c, 4)] for n, c, k in rows[:6]],
            }

    # ---------------- verdict ----------------
    ws = [v["weighted"] for v in results.values()]
    bs = [v["weighted_big"] for v in results.values()]
    say("\n== reading ==")
    say("  n163's whole-model numbers were dominated by emb.weight (3.4M of 4.4M params)")
    say("  and its per-tensor 'most aligned 1.0000' were scalars, where cosine is +/-1")
    say("  by definition. Neither is evidence about block interference.")
    say("  this measurement: parameter-weighted mean %.3f (big tensors %.3f)"
        % (sum(ws) / len(ws), sum(bs) / len(bs) if bs else 0))
    worst = max(abs(x) for x in ws) if ws else 0
    if worst < 0.3:
        verdict = ("ORTHOGONAL WHERE IT COUNTS (worst weighted |cos| %.3f): the large tensors "
                   "that carry the update move in different directions per domain, so two "
                   "layer-2 blocks can be active together and summed." % worst)
    elif worst < 0.7:
        verdict = ("PARTIALLY ALIGNED (worst weighted |cos| %.3f): addition will partially "
                   "double-count; prefer routing one block at a time." % worst)
    else:
        verdict = ("STRONGLY ALIGNED (worst weighted |cos| %.3f): blocks push the same "
                   "direction, addition is unsafe." % worst)
    say("  -> %s" % verdict)

    json.dump({"results": results, "verdict": verdict, "total_params": total_params,
               "steps": STEPS}, io.open(OUT, "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
