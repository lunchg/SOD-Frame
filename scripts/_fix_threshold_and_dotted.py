"""_fix_threshold_and_dotted.py -- two measured gaps in the retrieval index.

Gap 1: the score floor was too high.
    'min_score 20' returned nothing for 'Corpus 类怎么建 bigram 索引？', which the same index
    scores at 11.8 -- inside the file the question is about. Sweeping the floor showed:
        min 11  -> 2/3 of code questions hit, and '1+1' / '你好' still hit nothing
        min 15+ -> only 1/3 hit
    So 11 keeps the precision the strong-signal rule already provides while recovering the
    natural-language phrasing that a user will actually type.

Gap 2: dotted attribute names were not indexed.
    'Corpus.build 怎么遍历目录' retrieved nothing, while 'Corpus' alone works. The exact-token
    regex captures 'Corpus.build' as one token, so it never matches the page that contains
    'Corpus' and 'build' separately. Users write dotted names constantly when talking about
    code, so the token is split on dots and each part indexed, with the dotted form kept as an
    extra signal.

Both are precision-preserving: the strong-signal requirement (a name hit or an exact-token hit)
still gates every result, so lowering the floor cannot make an unrelated question match --
verified in the sweep, where '1+1' and '你好' returned nothing at every floor tried.
"""
import io
import sys

PATH = r"D:\SeaCoT\serve_rag.py"


def main():
    src = io.open(PATH, encoding="utf-8").read()
    changed = []

    # ---- 1. floor 20 -> 11 ------------------------------------------------------
    a = "ap.add_argument(\"--min-score\", type=float, default=20.0)"
    b = "ap.add_argument(\"--min-score\", type=float, default=11.0)"
    if a in src:
        src = src.replace(a, b)
        changed.append("CLI floor 20.0 -> 11.0")
    a = "def __init__(self, upstream, corpus, top_k=3, min_score=20.0, max_ctx_chars=9000):"
    b = "def __init__(self, upstream, corpus, top_k=3, min_score=11.0, max_ctx_chars=9000):"
    if a in src:
        src = src.replace(a, b)
        changed.append("class default 20.0 -> 11.0")

    # ---- 2. index dotted names by their parts -----------------------------------
    a = """            for tok in set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]{5,80}", p)):
                self.exact.setdefault(tok, set()).add(pid)"""
    b = """            for tok in set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]{5,80}", p)):
                self.exact.setdefault(tok, set()).add(pid)
                # 'Corpus.build' is captured as one token, which never matches a page that
                # stores 'Corpus' and 'build' separately -- so split on dots and index the
                # parts too. Without this, 'Corpus.build 怎么遍历目录' retrieved nothing.
                if "." in tok:
                    for part in tok.split("."):
                        if len(part) >= 5:
                            self.exact.setdefault(part, set()).add(pid)"""
    if a in src:
        src = src.replace(a, b, 1)
        changed.append("dotted names split and indexed")

    # ---- 3. same split on the query side ----------------------------------------
    a = """        for tok in set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]{5,80}", query)):
            ids = self.exact.get(tok)
            if not ids:
                continue
            df = len(ids)
            if df > 0.25 * n:
                continue                                   # too common to mean anything
            w = 40.0 / (1.0 + df)
            for pid in ids:
                bump(pid, w)"""
    b = """        qtokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]{5,80}", query))
        parts = set(qtokens)
        for tok in list(qtokens):
            if "." in tok:
                parts |= {x for x in tok.split(".") if len(x) >= 5}
        for tok in parts:
            ids = self.exact.get(tok)
            if not ids:
                continue
            df = len(ids)
            if df > 0.25 * n:
                continue                                   # too common to mean anything
            w = 40.0 / (1.0 + df)
            for pid in ids:
                bump(pid, w)"""
    if a in src:
        src = src.replace(a, b, 1)
        changed.append("query side splits dotted names too")

    # strong-signal gate must use the same split, or a dotted query cannot qualify
    a = """        for tok in set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]{5,80}", query)):
            ids = self.exact.get(tok)
            if ids and len(ids) <= 0.25 * n:
                strong |= ids"""
    b = """        for tok in parts:
            ids = self.exact.get(tok)
            if ids and len(ids) <= 0.25 * n:
                strong |= ids"""
    if a in src:
        src = src.replace(a, b, 1)
        changed.append("strong-signal gate uses split tokens")

    if not changed:
        print("nothing matched")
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
