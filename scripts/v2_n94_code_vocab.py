"""n94: can the current vocabulary carry code at all?

Before adding a code corpus, one thing has to be checked: a character-level vocabulary with
8,618 entries was built from Chinese wiki text. Code is mostly ASCII symbols and English
identifiers. Two failure modes are possible:

    F1  a symbol used by code is not in the vocabulary -> becomes <unk> -> information lost
    F2  the symbol IS in the vocabulary, but the model has never seen it in a code context,
        which is a training problem, not a vocabulary one

Only F1 is fatal, and only F1 is measurable here. The test is coverage over real code, plus
the specific characters most used by code (indentation, brackets, operators).

Also measured: how a code line tokenises, since a character-level vocabulary makes code
expensive -- one token per character, so a 200-char line is 200 tokens.
"""
import io
import json
import os
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n94_code_vocab.json")

# real code, in several styles, to see the coverage honestly
SAMPLES = {
    "python": (
        "def train(model, loader, epochs=10):\n"
        "    opt = torch.optim.Adam(model.parameters(), lr=1e-3)\n"
        "    for ep in range(epochs):\n"
        "        for x, y in loader:\n"
        "            loss = model(x, y)\n"
        "            opt.zero_grad()\n"
        "            loss.backward()\n"
        "            opt.step()\n"
        "    return model\n"
    ),
    "javascript": (
        "const parse = (s) => {\n"
        "  const out = [];\n"
        "  for (let i = 0; i < s.length; i++) {\n"
        "    if (s[i] === '{') out.push(i);\n"
        "  }\n"
        "  return out;\n"
        "};\n"
    ),
    "cpp": (
        "#include <vector>\n"
        "int main() {\n"
        "    std::vector<int> v{1, 2, 3};\n"
        "    for (auto& x : v) x *= 2;\n"
        "    return 0;\n"
        "}\n"
    ),
    "sql": (
        "SELECT id, name FROM users\n"
        "WHERE age >= 18 AND city = 'Beijing'\n"
        "ORDER BY id DESC LIMIT 10;\n"
    ),
    "shell": (
        "for f in *.txt; do\n"
        "    echo \"$f\" | sed 's/\\.txt$/.bak/'\n"
        "done\n"
    ),
}

SYMBOLS = list(" \t\n(){}[]<>=+-*/%&|^~!?:;,._'\"`@#$\\") + \
          ["->", "==", "!=", ">=", "<=", "&&", "||", "::", "=>", "+=", "-=", "*=", "/="]


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import oc_enc
    enc = oc_enc.OCEncoder()
    say("== n94: can the current vocabulary carry code? ==")
    say("vocab: %d entries, unk id %d" % (len(enc), enc.unk))

    # ---- F1: coverage per language ----
    say("\n-- F1: character coverage on real code --")
    say("   %-12s %8s %8s %10s  %s"
        % ("language", "chars", "missing", "coverage", "missing symbols"))
    rows = {}
    for lang, code in SAMPLES.items():
        chars = [c for c in code if not c.isspace()]
        missing = sorted({c for c in chars if c not in enc.stoi})
        cov = 1 - len([c for c in chars if c not in enc.stoi]) / max(1, len(chars))
        rows[lang] = {"chars": len(chars), "missing": len(missing),
                      "coverage": round(cov, 3),
                      "missing_symbols": "".join(missing[:12])}
        say("   %-12s %8d %8d %9.1f%%  %r"
            % (lang, len(chars), len([c for c in chars if c not in enc.stoi]),
               100 * cov, "".join(missing[:12])))

    # ---- the specific symbols code leans on ----
    say("\n-- the symbols code leans on --")
    absent = [s for s in SYMBOLS if len(s) == 1 and s not in enc.stoi]
    say("   tested %d single-char symbols, absent: %d" % (
        len([s for s in SYMBOLS if len(s) == 1]), len(absent)))
    if absent:
        say("   ABSENT: %r" % "".join(absent))
    else:
        say("   all present")

    # ---- tokenisation cost ----
    say("\n-- tokenisation cost, character level means 1 token per char --")
    line = "            loss = model(x, y)"
    say("   %r" % line)
    say("   %d chars -> %d tokens" % (len(line), len(enc.encode(line))))
    say("   a 500-line Python file (~20k chars) costs ~%d tokens" % 20000)

    # ---- the verdict ----
    worst = min(rows.items(), key=lambda kv: kv[1]["coverage"])
    say("\n== verdict ==")
    say("   worst language: %s at %.1f%% coverage"
        % (worst[0], 100 * worst[1]["coverage"]))
    ok = all(r["coverage"] >= 0.99 for r in rows.values()) and not absent
    if ok:
        say("   the vocabulary can carry code: coverage >= 99% everywhere and every")
        say("   common symbol is present. So adding a code corpus needs NO vocabulary change.")
        say("   what is missing is code IN THE TRAINING DATA, not symbols in the vocab.")
    else:
        say("   the vocabulary has real gaps for code; extend it BEFORE training,")
        say("   because a missing symbol destroys information irreversibly (n36).")

    out = {"rows": rows, "absent_symbols": "".join(absent),
           "vocab_can_carry_code": ok,
           "tokens_per_char": 1}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
