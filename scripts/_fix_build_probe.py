"""_fix_build_probe.py -- repair n208's ground truth, which was wrong in the first version.

THE BUG:
    defs = re.findall(r"def\\s+(...)\\s*\\(", p)
    outer = defs[0]                          # first function on the page
    calls = set(re.findall(r"\\b(...)\\s*\\(", p))   # calls ANYWHERE on the page

so the "correct answer" was a function called somewhere on the page, not inside `outer`. On the
page it picked, it demanded 'execfile' for `_edge_set_value`, whose body does not mention
execfile at all -- it calls `self.font.render(...)`. The model answered 'render', which is
right, and was scored wrong. That is a broken criterion pointing the other way from the one n207
had, and it is the more dangerous direction: it makes a working system look broken.

The repair extracts the body first, then takes candidates only from inside it, and additionally
requires that the name appears in no other page (so the answer is unambiguous) and is not a
Python builtin or keyword.
"""
import io
import re
import sys

PATH = r"D:\SeaCoT\scripts\v2_n208_long_context_corrected.py"

NEW = '''def build_probe(pages):
    """a question whose ANSWER does not appear in the question.

    Ground truth is taken from the body of the named function ONLY. The first version searched
    the whole page for callees, so it demanded an answer that the named function never used,
    scored the model's correct reply as wrong, and made a working setup look broken.
    """
    STOPWORDS = {"if", "for", "while", "return", "print", "len", "str", "int", "float",
                 "list", "dict", "set", "tuple", "range", "open", "super", "self",
                 "True", "False", "None", "def", "class", "lambda", "not", "and", "or",
                 "import", "from", "with", "as", "in", "is", "try", "except", "raise"}
    for pid, p in enumerate(pages):
        defs = list(re.finditer(r"^def\\s+([A-Za-z_][A-Za-z0-9_]{4,40})\\s*\\(", p, re.M))
        for di, dm in enumerate(defs):
            outer = dm.group(1)
            body_end = defs[di + 1].start() if di + 1 < len(defs) else len(p)
            body = p[dm.end():body_end]
            if len(body.strip()) < 20:
                continue
            calls = set(re.findall(r"\\b([A-Za-z_][A-Za-z0-9_]{3,40})\\s*\\(", body))
            calls -= STOPWORDS
            calls.discard(outer)
            for inner in sorted(calls):
                if inner in outer or outer in inner:
                    continue
                if inner not in body:
                    continue
                # unambiguous: the name must occur in exactly one page of the slice
                in_pages = sum(1 for q in pages
                               if re.search(r"\\b%s\\s*\\(" % re.escape(inner), q))
                if in_pages != 1:
                    continue
                return pid, outer, inner
    return None, None, None


'''


def main():
    src = io.open(PATH, encoding="utf-8").read()
    a = src.index("def build_probe(pages):")
    b = src.index("def start_server(")
    out = src[:a] + NEW + src[b:]
    io.open(PATH, "w", encoding="utf-8", newline="\n").write(out)
    import ast
    ast.parse(out)
    print("build_probe replaced, syntax OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
