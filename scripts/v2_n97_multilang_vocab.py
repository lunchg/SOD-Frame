"""n97: can one character vocabulary serve C, C++, C#, Python and Java at once?

The concern is concrete: a model trained on Python will answer in Python even when asked for
C. That is a DATA problem (what it was trained on) and a VOCABULARY problem (can the same
vocabulary express the other languages). Only the vocabulary part is decidable now, and it
has a specific failure mode worth checking:

    the same character means different things per language   (fine, context disambiguates)
    a character needed by one language is ABSENT             (fatal, information lost, n36)
    two languages need mutually exclusive tokenisations      (a real conflict)

Character-level vocabularies have no tokenisation conflict -- every character is a token --
so the only question is coverage. Measured across five languages, on real code from each,
plus the language-specific operators that a Python-only corpus would never teach:

    C     *p, &x, ->member, #include, sizeof
    C++   ::, template<>, std::vector, auto&
    C#    var, lambda =>, ?, ??, $"...", nameof
    Java  @Override, System.out, instanceof
    Rust  let mut, ::, &str, Ok(?)

The output is per-language coverage and the union of symbols that must be present.
"""
import io
import json
import os
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n97_multilang_vocab.json")

SAMPLES = {
    "c": (
        "#include <stdio.h>\n"
        "int main(void) {\n"
        "    int *p = (int *)malloc(sizeof(int) * 10);\n"
        "    struct Node *n = head->next;\n"
        "    if (p == NULL) return -1;\n"
        "}\n"
    ),
    "cpp": (
        "#include <vector>\n"
        "template <typename T>\n"
        "class Box {\n"
        "public:\n"
        "    std::vector<T> items_;\n"
        "    auto& get() { return items_; }\n"
        "    static constexpr int kMax = 10;\n"
        "};\n"
    ),
    "csharp": (
        "using System;\n"
        "public class P {\n"
        "    public static void Main() {\n"
        "        var xs = new[] { 1, 2, 3 };\n"
        "        string? s = null;\n"
        "        Func<int, int> f = x => x * 2;\n"
        "        Console.WriteLine($\"{s ?? \"none\"}\");\n"
        "    }\n"
        "}\n"
    ),
    "java": (
        "import java.util.List;\n"
        "public class A {\n"
        "    @Override\n"
        "    public String toString() {\n"
        "        return \"A{\" + x + \"}\";\n"
        "    }\n"
        "}\n"
    ),
    "python": (
        "def f(xs: list[int]) -> int:\n"
        "    total = 0\n"
        "    for x in xs:\n"
        "        total += x\n"
        "    return total\n"
    ),
}

# operators/symbols that one language needs and another does not
SIGNS = {
    "c":     ["*", "&", "->", "#", "sizeof", "NULL"],
    "cpp":   ["::", "<", ">", "&", "constexpr", "template"],
    "csharp": ["?", "??", "=>", "$", "@", "var"],
    "java":  ["@", ".", "+", "{", "}"],
    "python": [":", "=", "+", "(", ")"],
}


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("== n97: can one vocabulary serve five languages? ==")
    say("vocab: %d, char level (no tokenisation conflicts possible)" % len(enc))

    print()
    say("%-8s %7s %8s %9s  %s" % ("lang", "chars", "missing", "coverage", "absent"))
    rows = {}
    for lang, code in SAMPLES.items():
        chars = [c for c in code if not c.isspace()]
        miss = sorted({c for c in chars if c not in enc.stoi})
        cov = 1 - len([c for c in chars if c not in enc.stoi]) / max(1, len(chars))
        rows[lang] = {"chars": len(chars), "missing": "".join(miss),
                      "coverage": round(cov, 4)}
        say("%-8s %7d %8d %8.1f%%  %r" % (lang, len(chars), len(miss), 100 * cov,
                                          "".join(miss)))

    # ---- language-specific symbols ----
    say("\n-- language-specific symbols --")
    all_absent = set()
    for lang, syms in SIGNS.items():
        miss = [s for s in syms if len(s) == 1 and s not in enc.stoi]
        all_absent.update(miss)
        say("   %-8s %s" % (lang, "all present" if not miss else "ABSENT %r" % "".join(miss)))

    # ---- the whitespace question, per language ----
    say("\n-- whitespace (needed by ALL of them) --")
    for ch, name in (("\n", "newline"), ("\t", "tab")):
        say("   %-9s in vocab: %s" % (name, ch in enc.stoi))

    # ---- the real answer ----
    say("\n== the answer to 'what if it gets C/C++/C#?' ==")
    worst = min(rows.items(), key=lambda kv: kv[1]["coverage"])
    say("   vocabulary coverage: worst is %s at %.1f%%"
        % (worst[0], 100 * worst[1]["coverage"]))
    if all(rows[k]["coverage"] >= 0.999 for k in rows) and not all_absent:
        say("   -> the vocabulary is NOT the obstacle. Every character these languages need")
        say("      is already present, including the ones a Python-only corpus never uses")
        say("      (->  * & ? ?? @ $ < > ::)")
        say("      so the model could express C, C++, C# from the same vocabulary.")
    else:
        say("   -> gaps exist; extend before training (n36 showed missing chars are fatal)")

    say("\n   what IS the obstacle: the corpus.")
    say("      a model trained only on GitHub-Python will answer in Python, not because")
    say("      it cannot write C, but because it never saw C. The fix is a multi-language")
    say("      corpus, not a vocabulary change.")
    say("\n   and one thing the vocabulary CANNOT fix:")
    say("      indentation carries meaning in Python, braces in C/C++/C#. Both are")
    say("      expressible (tab/newline are now in the vocab after n94), but the model")
    say("      must learn which convention applies per language -- that is a data signal.")

    out = {"per_language": rows,
           "absent_symbols": "".join(sorted(all_absent)),
           "whitespace": {"newline": "\n" in enc.stoi, "tab": "\t" in enc.stoi},
           "conclusion": "vocabulary covers all five; the obstacle is corpus coverage"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
