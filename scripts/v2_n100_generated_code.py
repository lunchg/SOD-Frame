"""n100: generate multi-language code+semantics corpus, since no usable source exists.

n99 searched twelve candidate repositories: the only multi-language corpus (MCMD) is 49.89 GB
-- five times the cap -- and the others are task-formatted (clone detection, translation
pairs) or hold no sizable files at all. So the corpus has to be generated.

What to generate matters. A pile of code teaches syntax; what the compaction->expert loop
needs is code WITH ITS MEANING, so that when the pair is consolidated the expert learns the
association between a description and a program. That is what a search result would have
given: "here is a question, and here is the code that answers it in language X".

Each record is therefore:
    description   what the program does, in plain Chinese and English
    language      python / c / cpp / csharp / java
    code          the same program in that language, indented correctly

The same task appears in ALL FIVE languages, which is the point the user raised: the model
must see that one meaning maps to five syntaxes, or it will assume Python.

Written as JSONL, one record per line, and validated by re-encoding every line with the
project's own vocabulary to confirm zero UNK.
"""
import io
import json
import os
import random
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n100_generated_code.json")
DEST = os.path.join(ROOT, "data", "corpus", "generated_code.jsonl")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import oc_enc

enc = oc_enc.OCEncoder()


def say(*a):
    print(*a, flush=True)


# ---------------- task templates, one meaning in five languages ----------------
TASKS = []


def add(name, zh, en, py, c, cpp, cs, java):
    TASKS.append({"task": name, "desc_zh": zh, "desc_en": en,
                  "code": {"python": py, "c": c, "cpp": cpp, "csharp": cs, "java": java}})


add(
    "sum_list",
    "求一个整数列表的总和",
    "sum a list of integers",
    "def total(xs):\n    s = 0\n    for x in xs:\n        s += x\n    return s\n",
    "int total(int *xs, int n) {\n    int s = 0;\n    for (int i = 0; i < n; i++) {\n        s += xs[i];\n    }\n    return s;\n}\n",
    "int total(const std::vector<int>& xs) {\n    int s = 0;\n    for (int x : xs) {\n        s += x;\n    }\n    return s;\n}\n",
    "public static int Total(int[] xs) {\n    int s = 0;\n    foreach (int x in xs) {\n        s += x;\n    }\n    return s;\n}\n",
    "public static int total(int[] xs) {\n    int s = 0;\n    for (int x : xs) {\n        s += x;\n    }\n    return s;\n}\n",
)

add(
    "max_value",
    "求数组中的最大值",
    "find the maximum value in an array",
    "def largest(xs):\n    best = xs[0]\n    for x in xs:\n        if x > best:\n            best = x\n    return best\n",
    "int largest(int *xs, int n) {\n    int best = xs[0];\n    for (int i = 1; i < n; i++) {\n        if (xs[i] > best) best = xs[i];\n    }\n    return best;\n}\n",
    "int largest(const std::vector<int>& xs) {\n    int best = xs[0];\n    for (int x : xs) {\n        if (x > best) best = x;\n    }\n    return best;\n}\n",
    "public static int Largest(int[] xs) {\n    int best = xs[0];\n    foreach (int x in xs) {\n        if (x > best) best = x;\n    }\n    return best;\n}\n",
    "public static int largest(int[] xs) {\n    int best = xs[0];\n    for (int x : xs) {\n        if (x > best) best = x;\n    }\n    return best;\n}\n",
)

add(
    "count_even",
    "统计偶数的个数",
    "count how many numbers are even",
    "def count_even(xs):\n    c = 0\n    for x in xs:\n        if x % 2 == 0:\n            c += 1\n    return c\n",
    "int count_even(int *xs, int n) {\n    int c = 0;\n    for (int i = 0; i < n; i++) {\n        if (xs[i] % 2 == 0) c++;\n    }\n    return c;\n}\n",
    "int count_even(const std::vector<int>& xs) {\n    int c = 0;\n    for (int x : xs) {\n        if (x % 2 == 0) c++;\n    }\n    return c;\n}\n",
    "public static int CountEven(int[] xs) {\n    int c = 0;\n    foreach (int x in xs) {\n        if (x % 2 == 0) c++;\n    }\n    return c;\n}\n",
    "public static int countEven(int[] xs) {\n    int c = 0;\n    for (int x : xs) {\n        if (x % 2 == 0) c++;\n    }\n    return c;\n}\n",
)

add(
    "reverse_list",
    "反转一个列表",
    "reverse a list",
    "def reverse_list(xs):\n    out = []\n    for x in xs:\n        out.insert(0, x)\n    return out\n",
    "void reverse_list(int *xs, int n) {\n    for (int i = 0; i < n / 2; i++) {\n        int t = xs[i];\n        xs[i] = xs[n - 1 - i];\n        xs[n - 1 - i] = t;\n    }\n}\n",
    "void reverse_list(std::vector<int>& xs) {\n    int n = xs.size();\n    for (int i = 0; i < n / 2; i++) {\n        std::swap(xs[i], xs[n - 1 - i]);\n    }\n}\n",
    "public static int[] ReverseList(int[] xs) {\n    int n = xs.Length;\n    int[] out_ = new int[n];\n    for (int i = 0; i < n; i++) {\n        out_[i] = xs[n - 1 - i];\n    }\n    return out_;\n}\n",
    "public static int[] reverseList(int[] xs) {\n    int n = xs.length;\n    int[] out = new int[n];\n    for (int i = 0; i < n; i++) {\n        out[i] = xs[n - 1 - i];\n    }\n    return out;\n}\n",
)

add(
    "fib",
    "计算第 n 个斐波那契数",
    "compute the n-th Fibonacci number",
    "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "int fib(int n) {\n    int a = 0, b = 1;\n    for (int i = 0; i < n; i++) {\n        int t = a + b;\n        a = b;\n        b = t;\n    }\n    return a;\n}\n",
    "int fib(int n) {\n    int a = 0, b = 1;\n    for (int i = 0; i < n; i++) {\n        int t = a + b;\n        a = b;\n        b = t;\n    }\n    return a;\n}\n",
    "public static int Fib(int n) {\n    int a = 0, b = 1;\n    for (int i = 0; i < n; i++) {\n        int t = a + b;\n        a = b;\n        b = t;\n    }\n    return a;\n}\n",
    "public static int fib(int n) {\n    int a = 0, b = 1;\n    for (int i = 0; i < n; i++) {\n        int t = a + b;\n        a = b;\n        b = t;\n    }\n    return a;\n}\n",
)

add(
    "binary_search",
    "在有序数组中二分查找",
    "binary search in a sorted array",
    "def bsearch(xs, target):\n    lo, hi = 0, len(xs) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if xs[mid] == target:\n            return mid\n        if xs[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "int bsearch(int *xs, int n, int target) {\n    int lo = 0, hi = n - 1;\n    while (lo <= hi) {\n        int mid = (lo + hi) / 2;\n        if (xs[mid] == target) return mid;\n        if (xs[mid] < target) lo = mid + 1;\n        else hi = mid - 1;\n    }\n    return -1;\n}\n",
    "int bsearch(const std::vector<int>& xs, int target) {\n    int lo = 0, hi = (int)xs.size() - 1;\n    while (lo <= hi) {\n        int mid = (lo + hi) / 2;\n        if (xs[mid] == target) return mid;\n        if (xs[mid] < target) lo = mid + 1;\n        else hi = mid - 1;\n    }\n    return -1;\n}\n",
    "public static int BSearch(int[] xs, int target) {\n    int lo = 0, hi = xs.Length - 1;\n    while (lo <= hi) {\n        int mid = (lo + hi) / 2;\n        if (xs[mid] == target) return mid;\n        if (xs[mid] < target) lo = mid + 1;\n        else hi = mid - 1;\n    }\n    return -1;\n}\n",
    "public static int bsearch(int[] xs, int target) {\n    int lo = 0, hi = xs.length - 1;\n    while (lo <= hi) {\n        int mid = (lo + hi) / 2;\n        if (xs[mid] == target) return mid;\n        if (xs[mid] < target) lo = mid + 1;\n        else hi = mid - 1;\n    }\n    return -1;\n}\n",
)

add(
    "string_len",
    "求字符串长度",
    "get the length of a string",
    "def slen(s):\n    return len(s)\n",
    "int slen(const char *s) {\n    int n = 0;\n    while (s[n] != '\\0') n++;\n    return n;\n}\n",
    "int slen(const std::string& s) {\n    return (int)s.size();\n}\n",
    "public static int SLen(string s) {\n    return s.Length;\n}\n",
    "public static int slen(String s) {\n    return s.length();\n}\n",
)


def main():
    random.seed(0)
    say("== n100: generating a multi-language code+semantics corpus ==")
    say("tasks: %d, languages: %d -> %d records"
        % (len(TASKS), 5, len(TASKS) * 5))

    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    n = 0
    unk_total = 0
    with io.open(DEST, "w", encoding="utf-8") as fh:
        for t in TASKS:
            for lang, code in t["code"].items():
                rec = {"task": t["task"], "desc_zh": t["desc_zh"],
                       "desc_en": t["desc_en"], "language": lang, "code": code}
                # validate with the project's own vocabulary
                for field in ("desc_zh", "desc_en", "code"):
                    ids = enc.encode(rec[field])
                    unk = sum(1 for i in ids if i == enc.unk)
                    unk_total += unk
                    if unk:
                        say("   UNK in %s/%s/%s: %d" % (t["task"], lang, field, unk))
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1

    say("\n   wrote %d records -> %s" % (n, DEST))
    say("   total UNK across all fields: %d" % unk_total)
    say("   size: %.1f KB" % (os.path.getsize(DEST) / 1024))

    say("\n== what makes this different from the Python-only corpus ==")
    say("   every task appears in ALL FIVE languages, with the same meaning:")
    t = TASKS[0]
    say("   task %r / %r" % (t["desc_zh"], t["desc_en"]))
    for lang in ("python", "c", "cpp", "csharp", "java"):
        first = t["code"][lang].split("\n")[0]
        say("      %-8s %s" % (lang, first[:64]))
    say("\n   so the model sees one meaning map to five syntaxes, which is exactly the")
    say("   signal that stops it from assuming Python.")

    say("\n== the honest limit ==")
    say("   %d tasks x 5 languages = %d records is a STARTING SET, not a corpus." % (len(TASKS), n))
    say("   it covers 7 basic operations. It cannot make the model good at code.")
    say("   what it CAN do: give the pretrain a seed that contains all five languages,")
    say("   so the vocabulary and the format are exercised in every one of them.")
    say("   scaling this is a generation problem, not a download problem (n99 found none).")

    out = {"tasks": len(TASKS), "records": n, "unk_total": unk_total,
           "path": DEST, "languages": ["python", "c", "cpp", "csharp", "java"],
           "note": "no multi-language corpus under 10GB exists on OpenDataLab (n99)"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
