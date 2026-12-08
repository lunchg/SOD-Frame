"""n91: similarity grouping for expert batching -- and the chit-chat problem.

Two things.

PART 1  implement the grouping and check it beats capacity-only batching.
        Group by cosine to the buffer's centre; flush when a new item is far from it.
        Compare purity and fit against fixed-size batches on the SAME interleaved stream.

PART 2  the question that decides whether ANY of this works: what domain is ordinary
        conversation? If small talk is close to every domain's centre, similarity grouping
        will either lump all small talk together (fine) or pull real content into the
        small-talk group (not fine).

        This is measurable: build keys for (a) task queries, (b) code questions,
        (c) chit-chat, and measure the cosine of chit-chat to each other domain. If
        chit-chat sits near the middle of everything, it is a HUB and must be handled
        separately -- it cannot be an expert's domain without polluting the rest.

The honest answer to "what domain is chit-chat" therefore comes out of the numbers, not out
of a guess about how people talk.
"""
import io
import json
import os
import sys
from collections import Counter

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n91_similarity_grouping.json")

D_IN = 64
N_CLASSES = 32
DS = 64


def say(*a):
    print(*a, flush=True)


def make_expert(width=128):
    return nn.Sequential(nn.Linear(D_IN, width), nn.Tanh(),
                         nn.Linear(width, width), nn.Tanh(),
                         nn.Linear(width, N_CLASSES))


def fit(net, X, y, steps=1200):
    opt = torch.optim.Adam(net.parameters(), lr=4e-3)
    ce = nn.CrossEntropyLoss()
    for _ in range(steps):
        loss = ce(net(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return net


def make_stream(seed=0):
    """topics INTERLEAVED, so a fixed-size batch mixes them and grouping can help"""
    g = torch.Generator().manual_seed(seed)
    bases = [torch.randn(D_IN, generator=g) for _ in range(6)]
    stream = []
    for step in range(384):
        t = step % 6                      # round-robin: every batch mixes topics
        base = bases[t]
        x = base * 0.9 + 0.3 * torch.randn(D_IN, generator=g)
        y = (t * 5 + int((x * base).sum().item() * 10)) % N_CLASSES
        stream.append((x, y, t))
    return stream


def purity(items):
    if not items:
        return 0.0
    c = Counter(t for _, _, t in items)
    return c.most_common(1)[0][1] / len(items)


def eval_batches(batches, label):
    rows = []
    for i, b in enumerate(batches):
        if len(b) < 8:
            continue
        X = torch.stack([z[0] for z in b]).float()
        y = torch.tensor([z[1] for z in b])
        net = fit(make_expert(), X, y)
        with torch.no_grad():
            acc = float((net(X).argmax(-1) == y).float().mean())
        rows.append({"expert": i, "n": len(b), "purity": round(purity(b), 3),
                     "fit": round(acc, 3),
                     "topics": dict(Counter(t for _, _, t in b))})
    mp = sum(r["purity"] for r in rows) / len(rows) if rows else 0
    mf = sum(r["fit"] for r in rows) / len(rows) if rows else 0
    say("\n-- %s: %d experts --" % (label, len(rows)))
    for r in rows[:6]:
        say("   expert %-2d n=%-3d purity %.3f fit %.3f topics %s"
            % (r["expert"], r["n"], r["purity"], r["fit"], r["topics"]))
    if len(rows) > 6:
        say("   ... (%d more)" % (len(rows) - 6))
    say("   mean purity %.3f   mean fit %.3f" % (mp, mf))
    return rows, mp, mf


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    say("== n91: similarity grouping, and what domain chit-chat is ==")

    stream = make_stream()
    say("stream: %d items, 6 topics INTERLEAVED (round-robin)" % len(stream))

    # ---------- baseline: fixed-size batches ----------
    fixed = [stream[i:i + DS] for i in range(0, len(stream), DS)]
    fr, fp, ff = eval_batches(fixed, "fixed-size batches")

    # ---------- similarity grouping ----------
    # buffer items while they are close to the buffer's centre; flush when far away
    def group(threshold=0.6, min_size=8):
        batches, cur = [], []
        centre = None
        for x, y, t in stream:
            xn = x / x.norm().clamp_min(1e-9)
            if centre is None:
                cur = [(x, y, t)]
                centre = xn
                continue
            sim = float(xn @ centre)
            if sim >= threshold:
                cur.append((x, y, t))
                # running mean of directions
                m = torch.stack([c[0] / c[0].norm().clamp_min(1e-9) for c in cur])
                centre = m.mean(0)
                centre = centre / centre.norm().clamp_min(1e-9)
            else:
                if len(cur) >= min_size:
                    batches.append(cur)
                cur = [(x, y, t)]
                centre = xn
        if len(cur) >= min_size:
            batches.append(cur)
        return batches

    for thr in (0.3, 0.6, 0.9):
        gb = group(threshold=thr)
        gr, gp, gf = eval_batches(gb, "similarity grouping (thr=%.1f)" % thr)
        if thr == 0.6:
            chosen = (gr, gp, gf, len(gb))

    gr, gp, gf, n_g = chosen
    say("\n== comparison ==")
    say("   fixed-size : purity %.3f  fit %.3f  (%d experts)" % (fp, ff, len(fr)))
    say("   grouped    : purity %.3f  fit %.3f  (%d experts)" % (gp, gf, n_g))

    # ---------------- PART 2: chit-chat ----------------
    say("\n== PART 2: what domain is ordinary conversation? ==")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import oc_enc
    enc = oc_enc.OCEncoder()

    DOMAINS = {
        "task": ["第 {k} 项的值是什么", "查询第 {k} 项", "第 {k} 项是啥"],
        "code": ["这个函数怎么写", "帮我调试代码", "报错怎么解决"],
        "chitchat": ["今天天气怎么样", "你现在好吗", "聊聊最近的事",
                     "我觉得有点累", "周末去哪玩", "你叫什么名字"],
    }

    def key(q):
        v = torch.zeros(D_IN)
        for t in enc.encode(q):
            v[t % D_IN] += 1.0
        n = v.norm()
        return v / n if n > 0 else v

    centres = {}
    for dom, qs in DOMAINS.items():
        expanded = []
        for q in qs:
            if "{k}" in q:
                expanded.extend(q.format(k=k) for k in range(1, 17))
            else:
                expanded.append(q)
        K = torch.stack([key(q) for q in expanded])
        c = K.mean(0)
        centres[dom] = c / c.norm().clamp_min(1e-9)
        say("   %-9s %d queries, centre computed" % (dom, len(expanded)))

    say("\n   cosine between domain centres:")
    doms = list(centres)
    say("   %-10s %s" % ("", "".join("%12s" % d for d in doms)))
    for a in doms:
        row = "".join("%12.3f" % float(centres[a] @ centres[b]) for b in doms)
        say("   %-10s %s" % (a, row))

    cc_to_task = float(centres["chitchat"] @ centres["task"])
    cc_to_code = float(centres["chitchat"] @ centres["code"])
    say("\n   chit-chat to task : %.3f" % cc_to_task)
    say("   chit-chat to code : %.3f" % cc_to_code)
    hub = min(cc_to_task, cc_to_code) > 0.5 or max(cc_to_task, cc_to_code) > 0.8
    say("   -> chit-chat is %s" % ("a HUB: it sits near other domains, so grouping by "
                                   "similarity will pull it into them"
                                   if hub else "a distinct cluster: it can be its own expert"))

    say("\n   so the answer to 'what domain is chit-chat':")
    if hub:
        say("      it is NOT a domain. it is a high-frequency, low-information hub that")
        say("      appears everywhere. Grouping it with any domain pollutes that expert,")
        say("      and giving it its own expert wastes one on content with nothing to learn.")
        say("      -> it belongs in the /compact summary (n78), not in an expert.")
    else:
        say("      it forms its own cluster and can be an expert like any other.")

    out = {"fixed": {"purity": round(fp, 3), "fit": round(ff, 3), "n": len(fr)},
           "grouped": {"purity": round(gp, 3), "fit": round(gf, 3), "n": n_g},
           "chitchat": {"to_task": round(cc_to_task, 3),
                        "to_code": round(cc_to_code, 3), "is_hub": hub},
           "centres": {a: {b: round(float(centres[a] @ centres[b]), 3) for b in doms}
                       for a in doms}}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
