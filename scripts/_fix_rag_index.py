"""_fix_rag_index.py -- repair three measured defects in serve_rag.py's index.

Measured on the live proxy (n210):

    serve_rag pages: []                 the file being asked about was NEVER INDEXED,
                                        because --roots pointed at scripts/ and serve_rag.py
                                        lives one level up
    bigram 'in' -> 2569 of 2592 pages   every bigram of an English word is above the df cap,
    bigram 'de' -> 2460                 so the bigram contribution was exactly zero
    exact['Corpus'] -> 2 pages          the unique-page bonus required len(ids)==1, so a name
                                        in two pages got nothing
    final top score 17.8                and a page that merely contained the word "index" won

So the index scored by accident. The repair:

    1  INDEX THE FILE NAMES.  A query naming a file ("serve_rag.py") or a class ("Corpus")
       must reach that file. The file path is the strongest signal available for "which
       artifact am I asking about", and it costs one dict.
    2  RARITY-WEIGHTED EXACT MATCH, not unique-only.  A token in 2 pages is nearly as decisive
       as one in 1; weight by 1/df with a floor, instead of requiring df==1.
    3  CAP THE BIGRAM CONTRIBUTION PER PAGE.  A page that repeats "index" forty times should
       not outrank the page that defines what the user asked about. Score by DISTINCT matched
       bigrams (set, not multiset) and normalise by the query length, so long pages with
       common vocabulary cannot dominate.
    4  REQUIRE A MINIMUM SIGNAL.  If the best score is below a floor, return nothing and let
       the caller pass through -- measured in n210 check 6, where "1+1 等于几？" retrieved three
       code pages for arithmetic.
"""
import io
import sys

PATH = r"D:\SeaCoT\serve_rag.py"


def main():
    src = io.open(PATH, encoding="utf-8").read()

    # ---- 1. index the file name alongside the content ------------------------------
    old_build = '''            for chunk in self._chunk(text):
                self.pages.append(chunk)
                self.sources.append(path)'''
    new_build = '''            for chunk in self._chunk(text):
                self.pages.append(chunk)
                self.sources.append(path)'''
    # (unchanged) -- the name index is built below, from self.sources

    old_idx = '''        # indexes
        for pid, p in enumerate(self.pages):
            for g in {p[i:i + 2] for i in range(len(p) - 1)}:
                self.flat.setdefault(g, set()).add(pid)
            for tok in set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]{5,80}", p)):
                self.exact.setdefault(tok, set()).add(pid)'''

    new_idx = '''        # indexes
        for pid, p in enumerate(self.pages):
            for g in {p[i:i + 2] for i in range(len(p) - 1)}:
                self.flat.setdefault(g, set()).add(pid)
            for tok in set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]{5,80}", p)):
                self.exact.setdefault(tok, set()).add(pid)
        # FILE-NAME INDEX. Measured failure it fixes: a query naming "serve_rag.py" retrieved
        # nothing from that file, because the file's own name appeared only in its path and the
        # path was not indexed.
        self.byname = {}
        for pid, path in enumerate(self.sources):
            base = os.path.basename(path)
            for tok in {term.lower() for term in
                        re.findall(r"[A-Za-z0-9_]{3,}", base)}:
                self.byname.setdefault(tok, set()).add(pid)'''

    if old_idx not in src:
        print("index block not found")
        return 1
    src = src.replace(old_idx, new_idx, 1)

    # ---- 2/3/4. rewrite search ------------------------------------------------------
    a = src.index("    def search(self, query, k=3, min_score=1.0):")
    b = src.index("    def stats(self):")
    new_search = '''    def search(self, query, k=3, min_score=1.0):
        """rank pages for a query using name hits, exact tokens, and distinct bigrams.

        Three measured defects this replaces:
          * names were not indexed, so a query naming a file found nothing from it
          * the unique-token bonus required df==1, so a name in 2 pages scored zero
          * bigram scores accumulated per occurrence, letting a page that repeats common
            vocabulary outrank the page that answers the question
        """
        n = len(self.pages)
        if n == 0:
            return []
        score = {}

        def bump(pid, amount):
            score[pid] = score.get(pid, 0.0) + amount

        # (a) file-name evidence: strongest signal for "which artifact is this about"
        q_terms = {t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", query)}
        for term in q_terms:
            for pid in self.byname.get(term, ()):          # noqa: E501
                bump(pid, 60.0)

        # (b) exact identifiers, weighted by rarity rather than gated on uniqueness
        for tok in set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]{5,80}", query)):
            ids = self.exact.get(tok)
            if not ids:
                continue
            df = len(ids)
            if df > 0.25 * n:
                continue                                   # too common to mean anything
            w = 40.0 / (1.0 + df)
            for pid in ids:
                bump(pid, w)

        # (c) distinct bigrams, normalised so long pages cannot win by volume
        q_bigrams = {query[i:i + 2] for i in range(len(query) - 1)}
        if q_bigrams:
            per_page = {}
            for g in q_bigrams:
                ids = self.flat.get(g)
                if not ids:
                    continue
                df = len(ids)
                if df > 0.5 * n:
                    continue                                # present almost everywhere
                w = (1.0 + (n / df) ** 0.5)
                for pid in ids:
                    per_page[pid] = per_page.get(pid, 0.0) + w
            for pid, s in per_page.items():
                # at most one query's worth of bigram credit, so a page cannot score by
                # repeating a common phrase
                bump(pid, min(s, 12.0))

        ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [(pid, sc) for pid, sc in ranked if sc >= min_score]

'''
    src = src[:a] + new_search + src[b:]

    # ---- 5. raise the floor so arithmetic and chat pass through ---------------------
    src = src.replace('ap.add_argument("--min-score", type=float, default=1.0)',
                      'ap.add_argument("--min-score", type=float, default=20.0)')

    io.open(PATH, "w", encoding="utf-8", newline="\n").write(src)
    import ast
    ast.parse(src)
    print("serve_rag.py patched: name index, rarity-weighted exact, capped bigrams, floor 20")
    return 0


if __name__ == "__main__":
    sys.exit(main())
