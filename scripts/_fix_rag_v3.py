"""_fix_rag_v3.py -- the last three index defects, applied with a file instead of a shell string.

Defects still open after _fix_rag_index.py, all measured on the live proxy:

    1  Proxy.__init__ kept min_score=1.0 while argparse said 20.0, and main() built the proxy
       without passing min_score -- so the floor never applied and an 18.6-scoring hit was
       returned as if approved.
    2  a page matching only a few common bigrams reached exactly the 12.0 cap, which is what
       let "1+1 ?" and "how is the weather" produce hits at score 12.0 against a code index.
    3  bigrams alone were treated as evidence. In a corpus of source files, an answerable
       question names something -- a file, a class, an identifier. Requiring one of those is
       the difference between "the index found the artifact you asked about" and "the index
       found a page that shares two characters".

The repair keeps the parts that measured well: the file-name index took 'serve_rag.py Corpus
bigram' from zero relevant hits to the top five all being serve_rag.py at 78.6, and the
rarity-weighted exact match put the right class at 18.6 for a natural-language question.
"""
import io
import sys

PATH = r"D:\SeaCoT\serve_rag.py"

OLD_RANK = """        ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [(pid, sc) for pid, sc in ranked if sc >= min_score]"""

NEW_RANK = """        # bigrams ALONE are not evidence. Measured: "1+1 ?" and "how is the weather" each
        # matched a few common bigrams and produced a hit at the 12.0 cap. An answerable
        # question about this corpus names something -- a file, a class, an identifier -- so
        # require one of those before returning a page at all.
        strong = set()
        for term in q_terms:
            strong |= self.byname.get(term, set())
        for tok in set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]{5,80}", query)):
            ids = self.exact.get(tok)
            if ids and len(ids) <= 0.25 * n:
                strong |= ids

        ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:max(k * 4, 12)]
        kept = [(pid, sc) for pid, sc in ranked if sc >= min_score and pid in strong]
        return kept[:k]"""


def main():
    src = io.open(PATH, encoding="utf-8").read()
    changed = []

    a = "def __init__(self, upstream, corpus, top_k=3, min_score=1.0, max_ctx_chars=9000):"
    b = "def __init__(self, upstream, corpus, top_k=3, min_score=20.0, max_ctx_chars=9000):"
    if a in src:
        src = src.replace(a, b)
        changed.append("class default min_score 1.0 -> 20.0")

    a = "                bump(pid, min(s, 12.0))"
    b = "                bump(pid, min(s, 6.0))"
    if a in src:
        src = src.replace(a, b)
        changed.append("bigram cap 12.0 -> 6.0")

    if OLD_RANK in src:
        src = src.replace(OLD_RANK, NEW_RANK)
        changed.append("strong-signal requirement added")
    else:
        print("rank block not found verbatim; leaving it alone")

    if not changed:
        print("nothing matched -- file unchanged")
        return 1
    io.open(PATH, "w", encoding="utf-8", newline="\n").write(src)
    import ast
    ast.parse(src)
    print("patched:")
    for c in changed:
        print("  " + c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
