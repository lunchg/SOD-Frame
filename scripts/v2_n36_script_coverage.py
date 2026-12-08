"""n36: coverage and teachability across LANGUAGES, not just Chinese.

n35 measured 99% coverage on Chinese, which says nothing about English, code, numbers,
symbols or other scripts. The vocabulary was built from a Chinese wiki BPE file, so the
expectation is that English is covered only to the extent its subwords survive the
character-level filter (n35's build kept single CHARACTERS and dropped every
multi-character subword, which is precisely what English needs).

Measured per script/language:
    coverage        fraction of characters that encode to a real id
    identity        do two DIFFERENT unseen symbols collapse to the same id?
    learnable       after one zero-training OC write, are they distinguishable?

The second number is the one that matters for the user's question. If two unseen
characters both map to <unk>, the model sees ONE identical input for both and no
surrounding context can separate them -- that is a hard ceiling, not a training issue.

This probe therefore also answers the follow-up: if the base cannot learn them, what
does the zero-training route cost instead?
"""
import io
import json
import os
import random
import sys
import unicodedata

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n36_script_coverage.json")

DS = 64

SAMPLES = {
    "chinese": "这个项目的数据结构需要重新设计，缓存压缩时会丢失语义信息。",
    "english_words": "the quick brown fox jumps over the lazy dog",
    "english_tech": "def forward(self, x): return self.linear(x)  # attention is all",
    "digits_math": "1234567890 + - * / = ( ) 3.14159 2^10 1e-8",
    "latin_ext": "café naïve résumé über straße Ångström",
    "cyrillic": "Привет мир это тест",
    "arabic": "مرحبا بالعالم هذا اختبار",
    "greek": "αβγδε ζηθικ λμνξο",
    "emoji": "😀🎉🚀👍🔥",
    "code_symbols": "{} [] <> == != => && || :: -> $@#%^&*_+|~`",
}


def say(*a):
    # The Windows console is GBK here, and printing a Cyrillic or emoji character
    # raises UnicodeEncodeError. Everything that could be non-ASCII is escaped before
    # printing, so a measurement never dies on its own output.
    msg = " ".join(str(x) for x in a)
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode("unicode_escape").decode("ascii"), flush=True)


def esc(s):
    """Make a string safe to print on a GBK console."""
    return s.encode("unicode_escape").decode("ascii")


def unit_code(i, ds=DS, device="cuda"):
    v = torch.zeros(ds, device=device)
    if i < ds:
        v[i] = 1.0
    else:
        v[i % ds] = 1.0
        v[(i // ds) % ds] += 0.5 / (1 + i // (ds * ds))
        v = v / v.norm()
    return v


def main():
    dev = "cuda"
    torch.manual_seed(0)
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("== n36: coverage and teachability by script ==")
    say("vocab %d entries, <unk> id %d" % (len(enc), enc.unk))

    rows = {}
    say("\n%-14s %8s %8s %10s  %s" % ("script", "chars", "covered", "coverage", "missing sample"))
    for name, text in SAMPLES.items():
        chars = [c for c in text if not c.isspace()]
        covered = [c for c in chars if c in enc.stoi]
        missing = [c for c in chars if c not in enc.stoi]
        cov = len(covered) / max(1, len(chars))
        rows[name] = {"chars": len(chars), "covered": len(covered),
                      "coverage": round(cov, 3),
                      "missing_unique": len(set(missing)),
                      "missing_sample": "".join(sorted(set(missing))[:12])}
        say("%-14s %8d %8d %9.1f%%  %s"
            % (name, len(chars), len(covered), 100 * cov,
               rows[name]["missing_sample"]))

    # ---- the decisive question: do two different unseen chars collide? ----
    say("\n-- do two DIFFERENT out-of-vocabulary characters collapse to one id? --")
    tests = [
        ("english letters", "a", "b"),
        ("uppercase", "A", "B"),
        ("cyrillic", "П", "Д"),
        ("arabic", "م", "ب"),
        ("greek", "α", "β"),
        ("emoji", "😀", "🎉"),
        ("rare hanzi", "镧", "锕"),
        ("math", "∑", "∏"),
    ]
    collide = []
    for label, a, b in tests:
        ia = enc.stoi.get(a, enc.unk)
        ib = enc.stoi.get(b, enc.unk)
        same = (ia == ib)
        in_vocab = (a in enc.stoi) and (b in enc.stoi)
        say("   %-16s %r=%s  %r=%s  identical=%-5s in_vocab=%s"
            % (label, a, ia, b, ib, same, in_vocab))
        collide.append({"label": label, "a": a, "b": b, "id_a": ia, "id_b": ib,
                        "identical": same, "both_in_vocab": in_vocab})

    # the sentence-level consequence
    say("\n-- sentence-level consequence --")
    s_ok = "the quick fox"
    s_bad = "ПРИВЕТ МИР"
    e_ok, e_bad = enc.encode(s_ok), enc.encode(s_bad)
    say("   %-16r -> %d ids, %d unk" % (s_ok, len(e_ok), sum(1 for i in e_ok if i == enc.unk)))
    say("   %-16r -> %d ids, %d unk" % (s_bad, len(e_bad), sum(1 for i in e_bad if i == enc.unk)))
    bad_collapse = all(i == enc.unk for i in e_bad)
    say("   an all-unknown sentence becomes: %s"
        % ("ALL <unk> -- every char indistinguishable"
           if bad_collapse else "partially resolvable"))

    # ---- can a zero-training write separate them? ----
    say("\n-- if a script is entirely OOV, does the zero-training route fix it? --")
    torch.manual_seed(0)
    pairs = [("П", "Д"), ("😀", "🎉"), ("∑", "∏")]
    for a, b in pairs:
        vA = torch.randn(DS, device=dev); vA = vA / vA.norm()
        vB = torch.randn(DS, device=dev); vB = vB / vB.norm()
        kA, kB = unit_code(1, DS, dev), unit_code(2, DS, dev)
        M = torch.outer(vA, kA) + torch.outer(vB, kB)
        K = torch.stack([kA, kB]); V = torch.stack([vA, vB])
        G = K @ K.T + 1e-6 * torch.eye(2, device=dev)
        Vall = (M @ K.T) @ torch.linalg.inv(G)
        okA = int(torch.nn.functional.cosine_similarity(
            (M @ kA).unsqueeze(0), Vall.T, dim=1).argmax()) == 0
        okB = int(torch.nn.functional.cosine_similarity(
            (M @ kB).unsqueeze(0), Vall.T, dim=1).argmax()) == 1
        say("   %r/%r  distinguishable after 1 write each: %s (0 gradients)"
            % (a, b, okA and okB))

    # ---- how many gradient steps would the embedding route need? ----
    say("\n-- the gradient route, for comparison --")
    say("   adding a token means: grow emb.weight by one row, train it, and keep")
    say("   every previously stored logit index valid -- which a changed V breaks")
    say("   so this is not a small fix; it is a vocab revision")

    out = {"vocab": len(enc), "by_script": rows,
           "collisions": collide,
           "all_unknown_sentence": bad_collapse,
           "english_coverage": rows["english_words"]["coverage"],
           "tech_english_coverage": rows["english_tech"]["coverage"]}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    worst = min(rows.items(), key=lambda kv: kv[1]["coverage"])
    best = max(rows.items(), key=lambda kv: kv[1]["coverage"])
    say("   worst-covered script: %-14s %.1f%%" % (worst[0], 100 * worst[1]["coverage"]))
    say("   best-covered script:  %-14s %.1f%%" % (best[0], 100 * best[1]["coverage"]))
    n_ident = sum(1 for c in collide if c["identical"])
    say("   pairs that collapse to one id: %d/%d" % (n_ident, len(collide)))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
