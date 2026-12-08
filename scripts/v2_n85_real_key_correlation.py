"""n85: the actual key correlation when keys come from REAL text.

n84 established that stability depends on key correlation rho, not on ds: random keys were
exact at ds=1024, while correlated keys collapsed to 1/128 at rho=0.9. So the question for
real use is one number: what is rho for keys derived from actual conversation text?

Three key encodings are measured, because the project has used all three:

    lexical    bag of characters of the question  (oc_enc, the pipeline's own keys)
    hashed     a random projection of the lexical key (what keyvec does)
    neural     the model's own hidden state for the question (if available cheaply)

For each: the pairwise cosine distribution (mean, 95th pct, max), and then the exact recall
at full capacity using THOSE keys. If the mean is near 0 and the max stays below ~0.5, the
state is stable in real use; if there is a cluster of near-duplicates, it is not.
"""
import io
import itertools
import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n85_real_key_correlation.json")

DS = 256


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    random.seed(0)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import oc_enc

    enc = oc_enc.OCEncoder()
    say("== n85: key correlation on REAL text ==")
    say("encoder %d tokens, ds=%d" % (len(enc), DS))

    # ---- build real question keys ----
    NP = ("第 {k} 项的值是什么", "第 {k} 项是啥", "{k} 号的值是多少",
          "查询第 {k} 项", "给我第 {k} 项的", "第 {k} 项那个值呢")
    NOOP = ("今天天气怎么样", "帮我写一段代码", "现在几点了", "讲讲历史",
            "推荐一部电影", "你叫什么名字")
    queries = []
    for tpl in NP:
        for k in range(1, 33):
            queries.append(tpl.format(k=k))
    queries.extend(NOOP)
    say("queries: %d" % len(queries))

    def lexical_key(q):
        ids = enc.encode(q)
        v = torch.zeros(DS)
        for t in ids:
            v[t % DS] += 1.0
        n = v.norm()
        return v / n if n > 0 else v

    def hashed_key(q):
        ids = enc.encode(q)
        g = torch.Generator().manual_seed(abs(hash(tuple(ids))) % (2 ** 31))
        v = torch.randn(DS, generator=g)
        return v / v.norm()

    encodings = {"lexical": lexical_key, "hashed": hashed_key}

    rows = {}
    for name, fn in encodings.items():
        K = torch.stack([fn(q) for q in queries])
        C = K @ K.T
        n = K.shape[0]
        off = C[~torch.eye(n, dtype=torch.bool)]
        mean = float(off.mean())
        p95 = float(torch.quantile(off, 0.95))
        mx = float(off.max())
        say("\n-- %s keys --" % name)
        say("   pairwise cosine: mean %+.4f  p95 %+.4f  max %+.4f"
            % (mean, p95, mx))

        # exact recall at full capacity, using these keys as is
        V = torch.eye(n)
        M = V.T @ K
        G = K @ K.T + 1e-6 * torch.eye(n)
        cond = float(torch.linalg.cond(G))
        Vall = (M @ K.T) @ torch.linalg.inv(G)
        ok = 0
        for i in range(n):
            sims = torch.nn.functional.cosine_similarity(
                (M @ K[i]).unsqueeze(0), Vall.T, dim=1)
            ok += (int(sims.argmax()) == i)
        say("   exact recall %d/%d   cond %.2e" % (ok, n, cond))
        rows[name] = {"n": n, "mean_cos": round(mean, 4), "p95_cos": round(p95, 4),
                      "max_cos": round(mx, 4), "exact": f"{ok}/{n}",
                      "cond": cond}

    # ---- the decision ----
    say("\n== what this means for real use ==")
    for name, r in rows.items():
        safe = r["p95_cos"] < 0.5
        say("   %-8s p95 cosine %+.3f -> %s"
            % (name, r["p95_cos"],
               "stable (n84: rho<0.5 was exact)" if safe
               else "AT RISK (n84: rho>=0.9 collapsed)"))

    # the worst offenders, so the failure is visible rather than averaged away
    say("\n-- the most similar query pairs (lexical keys) --")
    K = torch.stack([lexical_key(q) for q in queries])
    C = K @ K.T
    pairs = []
    for i, j in itertools.combinations(range(len(queries)), 2):
        pairs.append((float(C[i, j]), queries[i], queries[j]))
    pairs.sort(reverse=True)
    for s, a, b in pairs[:5]:
        say("   %.3f  %r  ==  %r" % (s, a, b))

    json.dump(rows, io.open(OUT, "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
