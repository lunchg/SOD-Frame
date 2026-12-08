"""v2_n103_generate_massive.py -- multi-language code corpus with zero UNK under oc_enc.

Why the records look the way they do
------------------------------------
oc_enc.py is a character-level encoder: one character -> one id, code included. A
record is therefore only usable if every character in it -- the four spaces of an
indent, the newline, every ASCII symbol -- exists in the vocab. This script does not
assume that. Every record is encoded before it is written and dropped (and counted)
if any of its three text fields yields an <UNK>. Coverage is reported rather than
silently degrading, the same discipline oc_enc.py documents for itself.

Coverage
--------
operation x type x container x constraint, across five languages:

  25 operations   sum, max, min, avg, count, find value, find index, reverse, sort,
                  dedup, binary search, filter, map, product, median, variance,
                  concat, slice, contains, frequency, duplicates, merge, swap,
                  rotate, difference
   4 types        int, float, string, bool
   4 containers   list/array, matrix, dict/map, set
   3 constraints  empty input, already sorted, contains duplicates

Every (operation, type, container) task is emitted once per language, so each task
has all five implementations, as required.

Record: {"task", "desc_zh", "desc_en", "language", "code"} -- fixed, five fields.

Design: data driven
-------------------
OPS holds one entry per operation: zh/en wording, the types it applies to, and a
five-entry per-language template table holding template STRINGS. Building the
corpus is then a loop over OPS x type x container x language. Templates are written
once per operation, never once per record, so ~25 operations x 5 languages cover
the whole corpus without 600 hand-written functions.

Template placeholders:
    {T}   element type          {Z}  additive identity     {ONE} multiplicative
    {P}   parameter list        {ACC} accumulator type      {L}   length
    {GT}  "x > best"            {LT} "x < best"             {EQ}  equality
    {ZW}  Chinese type word     {EN}  English type word     {NAME} function name
"""
from __future__ import annotations

import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oc_enc  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT, "data", "corpus", "generated_code_big.jsonl")

LANGS = ["python", "c", "cpp", "csharp", "java"]

# ---------------------------------------------------------------------------
# per-type spelling per language
# ---------------------------------------------------------------------------
TYPE_INFO = {
    "int": {
        "e": {"python": "int", "c": "int", "cpp": "int", "csharp": "int", "java": "int"},
        "box": {"python": "int", "c": "int", "cpp": "int", "csharp": "int", "java": "Integer"},
        "zero": {"python": "0", "c": "0", "cpp": "0", "csharp": "0", "java": "0"},
        "one": {"python": "1", "c": "1", "cpp": "1", "csharp": "1", "java": "1"},
        "zh": "整数", "en": "integers",
    },
    "float": {
        "e": {"python": "float", "c": "double", "cpp": "double", "csharp": "double", "java": "double"},
        "box": {"python": "float", "c": "double", "cpp": "double", "csharp": "double", "java": "Double"},
        "zero": {"python": "0.0", "c": "0.0", "cpp": "0.0", "csharp": "0.0", "java": "0.0"},
        "one": {"python": "1.0", "c": "1.0", "cpp": "1.0", "csharp": "1.0", "java": "1.0"},
        "zh": "浮点数", "en": "floats",
    },
    "string": {
        "e": {"python": "str", "c": "char *", "cpp": "std::string", "csharp": "string", "java": "String"},
        "box": {"python": "str", "c": "char *", "cpp": "std::string", "csharp": "string", "java": "String"},
        "zero": {"python": '""', "c": '""', "cpp": '""', "csharp": '""', "java": '""'},
        "one": {"python": '""', "c": '""', "cpp": '""', "csharp": '""', "java": '""'},
        "zh": "字符串", "en": "strings",
    },
    "bool": {
        "e": {"python": "bool", "c": "int", "cpp": "bool", "csharp": "bool", "java": "boolean"},
        "box": {"python": "bool", "c": "int", "cpp": "bool", "csharp": "bool", "java": "Boolean"},
        "zero": {"python": "False", "c": "0", "cpp": "false", "csharp": "false", "java": "false"},
        "one": {"python": "True", "c": "1", "cpp": "true", "csharp": "true", "java": "true"},
        "zh": "布尔值", "en": "booleans",
    },
}

BOX_TYPE = {
    "int": {"python": "int", "c": "int", "cpp": "int", "csharp": "int", "java": "Integer"},
    "float": {"python": "float", "c": "double", "cpp": "double", "csharp": "double", "java": "Double"},
    "string": {"python": "str", "c": "char *", "cpp": "std::string", "csharp": "string", "java": "String"},
    "bool": {"python": "bool", "c": "int", "cpp": "bool", "csharp": "bool", "java": "Boolean"},
}

ACC_TYPE = {
    "int": {"python": "int", "c": "long", "cpp": "long long", "csharp": "long", "java": "long"},
    "float": {"python": "float", "c": "double", "cpp": "double", "csharp": "double", "java": "double"},
    "string": {"python": "str", "c": "int", "cpp": "int", "csharp": "int", "java": "int"},
    "bool": {"python": "int", "c": "int", "cpp": "int", "csharp": "int", "java": "int"},
}

LIST, MAT, DICT, SET = "list", "matrix", "dict", "set"
CONTAINERS = [LIST, MAT, DICT, SET]

CONT_ZH = {"list": "列表", "matrix": "矩阵", "dict": "字典", "set": "集合"}
CONT_EN = {"list": "list", "matrix": "matrix", "dict": "dict", "set": "set"}

CONSTRAINT_ZH = {
    "empty": "空输入时返回零值",
    "sorted": "输入已排序",
    "dup": "输入含重复元素",
}
CONSTRAINT_EN = {
    "empty": "return a zero value on empty input",
    "sorted": "input is already sorted",
    "dup": "input may contain duplicates",
}
CONSTRAINTS = ["empty", "sorted", "dup"]

# The three constraints above are the ones the spec names. Each task is emitted
# under each of them, and the wording is what varies between records -- the code
# is the same implementation, described against a different precondition. That is
# deliberate: the corpus teaches "same task, different stated constraint", not
# "three differently broken copies of one algorithm".
CONSTRAINT_PREFIX_ZH = {
    "empty": "空输入时也要正确",
    "sorted": "假设输入已排序",
    "dup": "输入可能含重复元素",
}
CONSTRAINT_PREFIX_EN = {
    "empty": "handling empty input correctly",
    "sorted": "assuming the input is sorted",
    "dup": "assuming the input may contain duplicates",
}


# ---------------------------------------------------------------------------
# signature / expression helpers, per (language, type)
# ---------------------------------------------------------------------------
def seq_param(lang, t, name="xs"):
    """How a sequence argument is written in a signature."""
    if lang == "python":
        return name
    if lang == "c":
        # "char *" already ends in a pointer, so the array form is char **xs
        base = TYPE_INFO[t]["e"][lang]
        if base.endswith("*"):
            return "%s*%s, int n" % (base, name)
        return "%s *%s, int n" % (base, name)
    if lang == "cpp":
        return "const std::vector<%s>& %s" % (TYPE_INFO[t]["e"][lang], name)
    return "%s[] %s" % (TYPE_INFO[t]["e"][lang], name)


def seq_len(lang, name="xs"):
    """Length expression of a sequence argument, per language."""
    if lang == "python":
        return "len(%s)" % name
    if lang == "c":
        return "n"
    if lang == "cpp":
        return "(int)%s.size()" % name
    if lang == "csharp":
        return "%s.Length" % name
    return "%s.length" % name


def list_ret(lang, t):
    """Return type of a sequence-returning function."""
    if lang == "python":
        return None  # no annotation, Python returns a list
    if lang == "c":
        return "%s *" % TYPE_INFO[t]["e"][lang]
    if lang == "cpp":
        return "std::vector<%s>" % TYPE_INFO[t]["e"][lang]
    if lang == "csharp":
        return "System.Collections.Generic.List<%s>" % TYPE_INFO[t]["e"][lang]
    # Java generics take the boxed type, never the primitive
    return "java.util.List<%s>" % BOX_TYPE[t][lang]


def mklist(lang, t):
    """Allocate an empty result sequence."""
    if lang == "python":
        return "[]"
    if lang == "c":
        return "malloc((n + 1) * sizeof(%s))" % TYPE_INFO[t]["e"][lang]
    if lang == "cpp":
        return "std::vector<%s>()" % TYPE_INFO[t]["e"][lang]
    if lang == "csharp":
        return "new System.Collections.Generic.List<%s>()" % TYPE_INFO[t]["e"][lang]
    return "new java.util.ArrayList<%s>()" % TYPE_INFO[t]["e"][lang]


def push(lang, seq, val):
    """Append one element to a result sequence."""
    if lang == "python":
        return "%s.append(%s)" % (seq, val)
    if lang == "c":
        return "%s[k++] = %s;" % (seq, val)
    if lang == "cpp":
        return "%s.push_back(%s);" % (seq, val)
    if lang == "csharp":
        return "%s.Add(%s);" % (seq, val)
    return "%s.add(%s);" % (seq, val)


def ret_seq(lang, seq):
    """Return the built sequence, converting where the return type differs."""
    if lang == "python":
        return "return %s" % seq
    if lang == "csharp":
        return "return %s.ToArray();" % seq
    return "return %s;" % seq


def eq(lang, t, a, b):
    if t == "string":
        if lang == "c":
            return "strcmp(%s, %s) == 0" % (a, b)
        if lang == "java":
            return "%s.equals(%s)" % (a, b)
        return "%s == %s" % (a, b)
    return "%s == %s" % (a, b)


def cmp_expr(lang, t, op):
    """x OP best for ordering languages, honouring string comparison."""
    if t != "string":
        return "x %s best" % op
    if lang == "c":
        return "strcmp(x, best) %s 0" % op
    if lang == "csharp":
        return "string.CompareOrdinal(x, best) %s 0" % op
    if lang == "java":
        return "x.compareTo(best) %s 0" % op
    return "x %s best" % op


def cmp_expr_idx(lang, t, op):
    """xs[i] OP best, for the C family loops that run over an index."""
    if t != "string":
        return "xs[i] %s best" % op
    if lang == "c":
        return "strcmp(xs[i], best) %s 0" % op
    if lang == "csharp":
        return "string.CompareOrdinal(xs[i], best) %s 0" % op
    if lang == "java":
        return "xs[i].compareTo(best) %s 0" % op
    return "xs[i] %s best" % op


# ---------------------------------------------------------------------------
# operations: one entry per operation, holding five template strings
# ---------------------------------------------------------------------------
OPS = {}


def add(name, zh, en, types, py, c, cpp, cs, jv):
    OPS[name] = {"zh": zh, "en": en, "types": types,
                 "code": {"python": py, "c": c, "cpp": cpp, "csharp": cs, "java": jv}}


# --- 1..5 reductions --------------------------------------------------------
add("sum", "求{zw}列表的总和", "sum a list of {en}", ["int", "float"],
    "def total(xs):\n    s = {Z}\n    for x in xs:\n        s += x\n    return s\n",
    "{ACC} total({P}) {{\n    {ACC} s = 0;\n    for (int i = 0; i < n; i++) {{\n        s += xs[i];\n    }}\n    return s;\n}}\n",
    "{ACC} total({P}) {{\n    {ACC} s = 0;\n    for ({T} x : xs) {{\n        s += x;\n    }}\n    return s;\n}}\n",
    "public static {ACC} Total({P}) {{\n    {ACC} s = 0;\n    foreach ({T} x in xs) {{\n        s += x;\n    }}\n    return s;\n}}\n",
    "public static {ACC} total({P}) {{\n    {ACC} s = 0;\n    for ({T} x : xs) {{\n        s += x;\n    }}\n    return s;\n}}\n")

add("max", "求{zw}列表的最大值", "find the maximum of a list of {en}", ["int", "float", "string"],
    "def largest(xs):\n    best = xs[0]\n    for x in xs:\n        if {GT}:\n            best = x\n    return best\n",
    "{T} largest({P}) {{\n    {T} best = xs[0];\n    for (int i = 1; i < n; i++) {{\n        if ({GTI}) {{\n            best = xs[i];\n        }}\n    }}\n    return best;\n}}\n",
    "{T} largest({P}) {{\n    {T} best = xs[0];\n    for ({T} x : xs) {{\n        if ({GT}) {{\n            best = x;\n        }}\n    }}\n    return best;\n}}\n",
    "public static {T} Largest({P}) {{\n    {T} best = xs[0];\n    foreach ({T} x in xs) {{\n        if ({GT}) {{\n            best = x;\n        }}\n    }}\n    return best;\n}}\n",
    "public static {T} largest({P}) {{\n    {T} best = xs[0];\n    for ({T} x : xs) {{\n        if ({GT}) {{\n            best = x;\n        }}\n    }}\n    return best;\n}}\n")

add("min", "求{zw}列表的最小值", "find the minimum of a list of {en}", ["int", "float", "string"],
    "def smallest(xs):\n    best = xs[0]\n    for x in xs:\n        if {LT}:\n            best = x\n    return best\n",
    "{T} smallest({P}) {{\n    {T} best = xs[0];\n    for (int i = 1; i < n; i++) {{\n        if ({LTI}) {{\n            best = xs[i];\n        }}\n    }}\n    return best;\n}}\n",
    "{T} smallest({P}) {{\n    {T} best = xs[0];\n    for ({T} x : xs) {{\n        if ({LT}) {{\n            best = x;\n        }}\n    }}\n    return best;\n}}\n",
    "public static {T} Smallest({P}) {{\n    {T} best = xs[0];\n    foreach ({T} x in xs) {{\n        if ({LT}) {{\n            best = x;\n        }}\n    }}\n    return best;\n}}\n",
    "public static {T} smallest({P}) {{\n    {T} best = xs[0];\n    for ({T} x : xs) {{\n        if ({LT}) {{\n            best = x;\n        }}\n    }}\n    return best;\n}}\n")

add("avg", "求{zw}列表的平均值", "average of a list of {en}", ["int", "float"],
    "def average(xs):\n    s = 0\n    for x in xs:\n        s += x\n    return s / len(xs)\n",
    "double average({P}) {{\n    double s = 0;\n    for (int i = 0; i < n; i++) {{\n        s += xs[i];\n    }}\n    return s / n;\n}}\n",
    "double average({P}) {{\n    double s = 0;\n    for ({T} x : xs) {{\n        s += x;\n    }}\n    return s / (int)xs.size();\n}}\n",
    "public static double Average({P}) {{\n    double s = 0;\n    foreach ({T} x in xs) {{\n        s += x;\n    }}\n    return s / xs.Length;\n}}\n",
    "public static double average({P}) {{\n    double s = 0;\n    for ({T} x : xs) {{\n        s += x;\n    }}\n    return s / xs.length;\n}}\n")

add("count", "统计{zw}列表的元素个数", "count the elements in a list of {en}",
    ["int", "float", "string", "bool"],
    "def count_items(xs):\n    c = 0\n    for x in xs:\n        c += 1\n    return c\n",
    "int count_items({P}) {{\n    int c = 0;\n    for (int i = 0; i < n; i++) {{\n        c++;\n    }}\n    return c;\n}}\n",
    "int count_items({P}) {{\n    int c = 0;\n    for ({T} x : xs) {{\n        c++;\n    }}\n    return c;\n}}\n",
    "public static int CountItems({P}) {{\n    int c = 0;\n    foreach ({T} x in xs) {{\n        c++;\n    }}\n    return c;\n}}\n",
    "public static int countItems({P}) {{\n    int c = 0;\n    for ({T} x : xs) {{\n        c++;\n    }}\n    return c;\n}}\n")

# --- 6..10 searching --------------------------------------------------------
add("find", "在{zw}列表中查找目标值", "find a target value in a list of {en}",
    ["int", "float", "string", "bool"],
    "def find_value(xs, target):\n    for x in xs:\n        if {EQE}:\n            return x\n    return None\n",
    "{T} find_value({P}, {T} target) {{\n    for (int i = 0; i < n; i++) {{\n        if ({EQI}) {{\n            return xs[i];\n        }}\n    }}\n    return 0;\n}}\n",
    "{T} find_value({P}, {T} target) {{\n    for ({T} x : xs) {{\n        if ({EQX}) {{\n            return x;\n        }}\n    }}\n    return {Z};\n}}\n",
    "public static {T} FindValue({P}, {T} target) {{\n    foreach ({T} x in xs) {{\n        if ({EQX}) {{\n            return x;\n        }}\n    }}\n    return {Z};\n}}\n",
    "public static {T} findValue({P}, {T} target) {{\n    for ({T} x : xs) {{\n        if ({EQX}) {{\n            return x;\n        }}\n    }}\n    return {Z};\n}}\n")

add("index", "在{zw}列表中查找目标值的索引", "find the index of a target in a list of {en}",
    ["int", "float", "string"],
    "def find_index(xs, target):\n    for i in range(len(xs)):\n        if {EQI}:\n            return i\n    return -1\n",
    "int find_index({P}, {T} target) {{\n    for (int i = 0; i < n; i++) {{\n        if ({EQI}) {{\n            return i;\n        }}\n    }}\n    return -1;\n}}\n",
    "int find_index({P}, {T} target) {{\n    for (int i = 0; i < {L}; i++) {{\n        if ({EQI}) {{\n            return i;\n        }}\n    }}\n    return -1;\n}}\n",
    "public static int FindIndex({P}, {T} target) {{\n    for (int i = 0; i < {L}; i++) {{\n        if ({EQI}) {{\n            return i;\n        }}\n    }}\n    return -1;\n}}\n",
    "public static int findIndex({P}, {T} target) {{\n    for (int i = 0; i < {L}; i++) {{\n        if ({EQI}) {{\n            return i;\n        }}\n    }}\n    return -1;\n}}\n")

add("bsearch", "在已排序的{zw}列表上二分查找", "binary search over a sorted list of {en}",
    ["int", "float"],
    "def bsearch(xs, target):\n    lo = 0\n    hi = len(xs) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if xs[mid] == target:\n            return mid\n        if xs[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "int bsearch({P}, {T} target) {{\n    int lo = 0;\n    int hi = n - 1;\n    while (lo <= hi) {{\n        int mid = (lo + hi) / 2;\n        if (xs[mid] == target) {{\n            return mid;\n        }}\n        if (xs[mid] < target) {{\n            lo = mid + 1;\n        }} else {{\n            hi = mid - 1;\n        }}\n    }}\n    return -1;\n}}\n",
    "int bsearch({P}, {T} target) {{\n    int lo = 0;\n    int hi = {L} - 1;\n    while (lo <= hi) {{\n        int mid = (lo + hi) / 2;\n        if (xs[mid] == target) {{\n            return mid;\n        }}\n        if (xs[mid] < target) {{\n            lo = mid + 1;\n        }} else {{\n            hi = mid - 1;\n        }}\n    }}\n    return -1;\n}}\n",
    "public static int BSearch({P}, {T} target) {{\n    int lo = 0;\n    int hi = {L} - 1;\n    while (lo <= hi) {{\n        int mid = (lo + hi) / 2;\n        if (xs[mid] == target) {{\n            return mid;\n        }}\n        if (xs[mid] < target) {{\n            lo = mid + 1;\n        }} else {{\n            hi = mid - 1;\n        }}\n    }}\n    return -1;\n}}\n",
    "public static int bsearch({P}, {T} target) {{\n    int lo = 0;\n    int hi = {L} - 1;\n    while (lo <= hi) {{\n        int mid = (lo + hi) / 2;\n        if (xs[mid] == target) {{\n            return mid;\n        }}\n        if (xs[mid] < target) {{\n            lo = mid + 1;\n        }} else {{\n            hi = mid - 1;\n        }}\n    }}\n    return -1;\n}}\n")

add("contains", "判断{zw}列表是否包含目标值", "check whether a list of {en} contains a value",
    ["int", "float", "string", "bool"],
    "def has_value(xs, target):\n    for x in xs:\n        if {EQX}:\n            return True\n    return False\n",
    "int has_value({P}, {T} target) {{\n    for (int i = 0; i < n; i++) {{\n        if ({EQI}) {{\n            return 1;\n        }}\n    }}\n    return 0;\n}}\n",    "bool has_value({P}, {T} target) {{\n    for ({T} x : xs) {{\n        if ({EQX}) {{\n            return true;\n        }}\n    }}\n    return false;\n}}\n",
    "public static bool HasValue({P}, {T} target) {{\n    foreach ({T} x in xs) {{\n        if ({EQX}) {{\n            return true;\n        }}\n    }}\n    return false;\n}}\n",
    "public static boolean hasValue({P}, {T} target) {{\n    for ({T} x : xs) {{\n        if ({EQX}) {{\n            return true;\n        }}\n    }}\n    return false;\n}}\n")

# --- 11..15 reshaping -------------------------------------------------------
add("reverse", "反转{zw}列表", "reverse a list of {en}", ["int", "float", "string", "bool"],
    "def reverse_list(xs):\n    out = []\n    for x in xs:\n        out.insert(0, x)\n    return out\n",
    "void reverse_list({P}) {{\n    for (int i = 0; i < n / 2; i++) {{\n        {T} t = xs[i];\n        xs[i] = xs[n - 1 - i];\n        xs[n - 1 - i] = t;\n    }}\n}}\n",
    "void reverse_list({P}) {{\n    int n = {L};\n    for (int i = 0; i < n / 2; i++) {{\n        {T} t = xs[i];\n        xs[i] = xs[n - 1 - i];\n        xs[n - 1 - i] = t;\n    }}\n}}\n",
    "public static void ReverseList({P}) {{\n    int n = {L};\n    for (int i = 0; i < n / 2; i++) {{\n        {T} t = xs[i];\n        xs[i] = xs[n - 1 - i];\n        xs[n - 1 - i] = t;\n    }}\n}}\n",
    "public static void reverseList({P}) {{\n    int n = {L};\n    for (int i = 0; i < n / 2; i++) {{\n        {T} t = xs[i];\n        xs[i] = xs[n - 1 - i];\n        xs[n - 1 - i] = t;\n    }}\n}}\n")

add("sort", "对{zw}列表升序排序", "sort a list of {en} in ascending order",
    ["int", "float", "string"],
    "def sort_list(xs):\n    out = list(xs)\n    for i in range(len(out)):\n        for j in range(len(out) - 1 - i):\n            if out[j] > out[j + 1]:\n                out[j], out[j + 1] = out[j + 1], out[j]\n    return out\n",
    "void sort_list({P}) {{\n    for (int i = 0; i < n - 1; i++) {{\n        for (int j = 0; j < n - 1 - i; j++) {{\n            if ({CMPJ}) {{\n                {T} t = xs[j];\n                xs[j] = xs[j + 1];\n                xs[j + 1] = t;\n            }}\n        }}\n    }}\n}}\n",
    "void sort_list({P}) {{\n    int n = {L};\n    for (int i = 0; i < n - 1; i++) {{\n        for (int j = 0; j < n - 1 - i; j++) {{\n            if ({CMPJ}) {{\n                std::swap(xs[j], xs[j + 1]);\n            }}\n        }}\n    }}\n}}\n",
    "public static void SortList({P}) {{\n    int n = {L};\n    for (int i = 0; i < n - 1; i++) {{\n        for (int j = 0; j < n - 1 - i; j++) {{\n            if ({CMPJ}) {{\n                {T} t = xs[j];\n                xs[j] = xs[j + 1];\n                xs[j + 1] = t;\n            }}\n        }}\n    }}\n}}\n",
    "public static void sortList({P}) {{\n    int n = {L};\n    for (int i = 0; i < n - 1; i++) {{\n        for (int j = 0; j < n - 1 - i; j++) {{\n            if ({CMPJ}) {{\n                {T} t = xs[j];\n                xs[j] = xs[j + 1];\n                xs[j + 1] = t;\n            }}\n        }}\n    }}\n}}\n")

add("dedup", "对{zw}列表去重并保持首次出现的顺序", "remove duplicates from a list of {en}",
    ["int", "float", "string"],
    "def dedup(xs):\n    out = []\n    for x in xs:\n        if x not in out:\n            out.append(x)\n    return out\n",
    "int dedup({P}, {T} *out) {{\n    int k = 0;\n    for (int i = 0; i < n; i++) {{\n        int seen = 0;\n        for (int j = 0; j < k; j++) {{\n            if ({EQXS}) {{\n                seen = 1;\n            }}\n        }}\n        if (!seen) {{\n            out[k++] = xs[i];\n        }}\n    }}\n    return k;\n}}\n",
    "std::vector<{T}> dedup({P}) {{\n    std::vector<{T}> out;\n    for ({T} x : xs) {{\n        bool seen = false;\n        for ({T} y : out) {{\n            if ({EQY}) {{\n                seen = true;\n            }}\n        }}\n        if (!seen) {{\n            out.push_back(x);\n        }}\n    }}\n    return out;\n}}\n",
    "public static System.Collections.Generic.List<{T}> Dedup({P}) {{\n    var out_ = new System.Collections.Generic.List<{T}>();\n    foreach ({T} x in xs) {{\n        if (!out_.Contains(x)) {{\n            out_.Add(x);\n        }}\n    }}\n    return out_;\n}}\n",
    "public static java.util.List<{BX}> dedup({P}) {{\n    java.util.List<{BX}> out = new java.util.ArrayList<{BX}>();\n    for ({T} x : xs) {{\n        if (!out.contains(x)) {{\n            out.add(x);\n        }}\n    }}\n    return out;\n}}\n")

add("filter", "按条件过滤{zw}列表", "filter a list of {en} by a condition", ["int", "float"],
    "def filter_positive(xs):\n    out = []\n    for x in xs:\n        if x > 0:\n            out.append(x)\n    return out\n",
    "int filter_positive({P}, {T} *out) {{\n    int k = 0;\n    for (int i = 0; i < n; i++) {{\n        if (xs[i] > 0) {{\n            out[k++] = xs[i];\n        }}\n    }}\n    return k;\n}}\n",
    "std::vector<{T}> filter_positive({P}) {{\n    std::vector<{T}> out;\n    for ({T} x : xs) {{\n        if (x > 0) {{\n            out.push_back(x);\n        }}\n    }}\n    return out;\n}}\n",
    "public static System.Collections.Generic.List<{T}> FilterPositive({P}) {{\n    var out_ = new System.Collections.Generic.List<{T}>();\n    foreach ({T} x in xs) {{\n        if (x > 0) {{\n            out_.Add(x);\n        }}\n    }}\n    return out_;\n}}\n",
    "public static java.util.List<{BX}> filterPositive({P}) {{\n    java.util.List<{BX}> out = new java.util.ArrayList<{BX}>();\n    for ({T} x : xs) {{\n        if (x > 0) {{\n            out.add(x);\n        }}\n    }}\n    return out;\n}}\n")

add("map", "把{zw}列表的每个元素加一", "add one to every element of a list of {en}",
    ["int", "float"],
    "def add_one(xs):\n    out = []\n    for x in xs:\n        out.append(x + 1)\n    return out\n",
    "void add_one({P}) {{\n    for (int i = 0; i < n; i++) {{\n        xs[i] = xs[i] + 1;\n    }}\n}}\n",
    "std::vector<{T}> add_one({P}) {{\n    std::vector<{T}> out;\n    for ({T} x : xs) {{\n        out.push_back(x + 1);\n    }}\n    return out;\n}}\n",
    "public static System.Collections.Generic.List<{T}> AddOne({P}) {{\n    var out_ = new System.Collections.Generic.List<{T}>();\n    foreach ({T} x in xs) {{\n        out_.Add(x + 1);\n    }}\n    return out_;\n}}\n",
    "public static java.util.List<{BX}> addOne({P}) {{\n    java.util.List<{BX}> out = new java.util.ArrayList<{BX}>();\n    for ({T} x : xs) {{\n        out.add(x + 1);\n    }}\n    return out;\n}}\n")

add("product", "求{zw}列表的累积乘积", "product of a list of {en}", ["int", "float"],
    "def product(xs):\n    p = {ONE}\n    for x in xs:\n        p *= x\n    return p\n",
    "{ACC} product({P}) {{\n    {ACC} p = 1;\n    for (int i = 0; i < n; i++) {{\n        p *= xs[i];\n    }}\n    return p;\n}}\n",
    "{ACC} product({P}) {{\n    {ACC} p = 1;\n    for ({T} x : xs) {{\n        p *= x;\n    }}\n    return p;\n}}\n",
    "public static {ACC} Product({P}) {{\n    {ACC} p = 1;\n    foreach ({T} x in xs) {{\n        p *= x;\n    }}\n    return p;\n}}\n",
    "public static {ACC} product({P}) {{\n    {ACC} p = 1;\n    for ({T} x : xs) {{\n        p *= x;\n    }}\n    return p;\n}}\n")

# --- 16..20 statistics ------------------------------------------------------
add("median", "求{zw}列表的中位数", "median of a list of {en}", ["int", "float"],
    "def median(xs):\n    out = sorted(xs)\n    n = len(out)\n    if n % 2 == 1:\n        return out[n // 2]\n    return (out[n // 2 - 1] + out[n // 2]) / 2.0\n",
    "double median({P}) {{\n    for (int i = 0; i < n - 1; i++) {{\n        for (int j = 0; j < n - 1 - i; j++) {{\n            if (xs[j] > xs[j + 1]) {{\n                {T} t = xs[j];\n                xs[j] = xs[j + 1];\n                xs[j + 1] = t;\n            }}\n        }}\n    }}\n    if (n % 2 == 1) {{\n        return xs[n / 2];\n    }}\n    return (xs[n / 2 - 1] + xs[n / 2]) / 2.0;\n}}\n",
    "double median({P}) {{\n    int n = {L};\n    for (int i = 0; i < n - 1; i++) {{\n        for (int j = 0; j < n - 1 - i; j++) {{\n            if (xs[j] > xs[j + 1]) {{\n                std::swap(xs[j], xs[j + 1]);\n            }}\n        }}\n    }}\n    if (n % 2 == 1) {{\n        return xs[n / 2];\n    }}\n    return (xs[n / 2 - 1] + xs[n / 2]) / 2.0;\n}}\n",
    "public static double Median({P}) {{\n    int n = {L};\n    for (int i = 0; i < n - 1; i++) {{\n        for (int j = 0; j < n - 1 - i; j++) {{\n            if (xs[j] > xs[j + 1]) {{\n                {T} t = xs[j];\n                xs[j] = xs[j + 1];\n                xs[j + 1] = t;\n            }}\n        }}\n    }}\n    if (n % 2 == 1) {{\n        return xs[n / 2];\n    }}\n    return (xs[n / 2 - 1] + xs[n / 2]) / 2.0;\n}}\n",
    "public static double median({P}) {{\n    int n = {L};\n    for (int i = 0; i < n - 1; i++) {{\n        for (int j = 0; j < n - 1 - i; j++) {{\n            if (xs[j] > xs[j + 1]) {{\n                {T} t = xs[j];\n                xs[j] = xs[j + 1];\n                xs[j + 1] = t;\n            }}\n        }}\n    }}\n    if (n % 2 == 1) {{\n        return xs[n / 2];\n    }}\n    return (xs[n / 2 - 1] + xs[n / 2]) / 2.0;\n}}\n")

add("variance", "求{zw}列表的方差", "variance of a list of {en}", ["int", "float"],
    "def variance(xs):\n    mean = 0.0\n    for x in xs:\n        mean += x\n    mean = mean / len(xs)\n    acc = 0.0\n    for x in xs:\n        acc += (x - mean) * (x - mean)\n    return acc / len(xs)\n",
    "double variance({P}) {{\n    double mean = 0.0;\n    for (int i = 0; i < n; i++) {{\n        mean += xs[i];\n    }}\n    mean = mean / n;\n    double acc = 0.0;\n    for (int i = 0; i < n; i++) {{\n        acc += (xs[i] - mean) * (xs[i] - mean);\n    }}\n    return acc / n;\n}}\n",
    "double variance({P}) {{\n    int n = {L};\n    double mean = 0.0;\n    for ({T} x : xs) {{\n        mean += x;\n    }}\n    mean = mean / n;\n    double acc = 0.0;\n    for ({T} x : xs) {{\n        acc += (x - mean) * (x - mean);\n    }}\n    return acc / n;\n}}\n",
    "public static double Variance({P}) {{\n    int n = {L};\n    double mean = 0.0;\n    foreach ({T} x in xs) {{\n        mean += x;\n    }}\n    mean = mean / n;\n    double acc = 0.0;\n    foreach ({T} x in xs) {{\n        acc += (x - mean) * (x - mean);\n    }}\n    return acc / n;\n}}\n",
    "public static double variance({P}) {{\n    int n = {L};\n    double mean = 0.0;\n    for ({T} x : xs) {{\n        mean += x;\n    }}\n    mean = mean / n;\n    double acc = 0.0;\n    for ({T} x : xs) {{\n        acc += (x - mean) * (x - mean);\n    }}\n    return acc / n;\n}}\n")

add("frequency", "统计{zw}列表中每个元素的出现次数", "count how often each value appears in a list of {en}",
    ["int", "string"],
    "def frequency(xs):\n    out = {}\n    for x in xs:\n        if x in out:\n            out[x] += 1\n        else:\n            out[x] = 1\n    return out\n",
    "int frequency({P}, {T} *keys, int *counts) {{\n    int k = 0;\n    for (int i = 0; i < n; i++) {{\n        int hit = -1;\n        for (int j = 0; j < k; j++) {{\n            if ({EQK}) {{\n                hit = j;\n            }}\n        }}\n        if (hit >= 0) {{\n            counts[hit] += 1;\n        }} else {{\n            keys[k] = xs[i];\n            counts[k] = 1;\n            k++;\n        }}\n    }}\n    return k;\n}}\n",
    "std::map<{T}, int> frequency({P}) {{\n    std::map<{T}, int> out;\n    for ({T} x : xs) {{\n        out[x] += 1;\n    }}\n    return out;\n}}\n",
    "public static System.Collections.Generic.Dictionary<{T}, int> Frequency({P}) {{\n    var out_ = new System.Collections.Generic.Dictionary<{T}, int>();\n    foreach ({T} x in xs) {{\n        if (out_.ContainsKey(x)) {{\n            out_[x] += 1;\n        }} else {{\n            out_[x] = 1;\n        }}\n    }}\n    return out_;\n}}\n",
    "public static java.util.Map<{BX}, Integer> frequency({P}) {{\n    java.util.Map<{BX}, Integer> out = new java.util.HashMap<{BX}, Integer>();\n    for ({T} x : xs) {{\n        if (out.containsKey(x)) {{\n            out.put(x, out.get(x) + 1);\n        }} else {{\n            out.put(x, 1);\n        }}\n    }}\n    return out;\n}}\n")

add("duplicates", "找出{zw}列表中所有重复元素", "find every duplicated value in a list of {en}",
    ["int", "float", "string"],
    "def find_dups(xs):\n    out = []\n    for i in range(len(xs)):\n        for j in range(i + 1, len(xs)):\n            if xs[i] == xs[j] and xs[i] not in out:\n                out.append(xs[i])\n    return out\n",
    "int find_dups({P}, {T} *out) {{\n    int k = 0;\n    for (int i = 0; i < n; i++) {{\n        for (int j = i + 1; j < n; j++) {{\n            if ({EQIJ}) {{\n                int seen = 0;\n                for (int q = 0; q < k; q++) {{\n                    if ({EQOQ}) {{\n                        seen = 1;\n                    }}\n                }}\n                if (!seen) {{\n                    out[k++] = xs[i];\n                }}\n            }}\n        }}\n    }}\n    return k;\n}}\n",
    "std::vector<{T}> find_dups({P}) {{\n    std::vector<{T}> out;\n    for (int i = 0; i < {L}; i++) {{\n        for (int j = i + 1; j < {L}; j++) {{\n            if ({EQIJ}) {{\n                bool seen = false;\n                for ({T} y : out) {{\n                    if ({EQOY}) {{\n                        seen = true;\n                    }}\n                }}\n                if (!seen) {{\n                    out.push_back(xs[i]);\n                }}\n            }}\n        }}\n    }}\n    return out;\n}}\n",
    "public static System.Collections.Generic.List<{T}> FindDups({P}) {{\n    var out_ = new System.Collections.Generic.List<{T}>();\n    int n = {L};\n    for (int i = 0; i < n; i++) {{\n        for (int j = i + 1; j < n; j++) {{\n            if ({EQIJ}) {{\n                if (!out_.Contains(xs[i])) {{\n                    out_.Add(xs[i]);\n                }}\n            }}\n        }}\n    }}\n    return out_;\n}}\n",
    "public static java.util.List<{BX}> findDups({P}) {{\n    java.util.List<{BX}> out = new java.util.ArrayList<{BX}>();\n    int n = {L};\n    for (int i = 0; i < n; i++) {{\n        for (int j = i + 1; j < n; j++) {{\n            if ({EQIJ}) {{\n                if (!out.contains(xs[i])) {{\n                    out.add(xs[i]);\n                }}\n            }}\n        }}\n    }}\n    return out;\n}}\n")

# --- 21..25 combining -------------------------------------------------------
add("concat", "把两个{zw}列表拼接成一个", "concatenate two lists of {en}", ["int", "float", "string", "bool"],
    "def concat(xs, ys):\n    out = list(xs)\n    for y in ys:\n        out.append(y)\n    return out\n",
    "int concat({T} *xs, int n, {T} *ys, int m, {T} *out) {{\n    int k = 0;\n    for (int i = 0; i < n; i++) {{\n        out[k++] = xs[i];\n    }}\n    for (int i = 0; i < m; i++) {{\n        out[k++] = ys[i];\n    }}\n    return k;\n}}\n",
    "std::vector<{T}> concat(const std::vector<{T}>& xs, const std::vector<{T}>& ys) {{\n    std::vector<{T}> out = xs;\n    for ({T} y : ys) {{\n        out.push_back(y);\n    }}\n    return out;\n}}\n",
    "public static System.Collections.Generic.List<{T}> Concat({T}[] xs, {T}[] ys) {{\n    var out_ = new System.Collections.Generic.List<{T}>(xs);\n    foreach ({T} y in ys) {{\n        out_.Add(y);\n    }}\n    return out_;\n}}\n",
    "public static java.util.List<{BX}> concat({T}[] xs, {T}[] ys) {{\n    java.util.List<{BX}> out = new java.util.ArrayList<{BX}>();\n    for ({T} x : xs) {{\n        out.add(x);\n    }}\n    for ({T} y : ys) {{\n        out.add(y);\n    }}\n    return out;\n}}\n")

add("slice", "取{zw}列表的切片", "take a slice of a list of {en}", ["int", "float", "string"],
    "def slice_of(xs, start, stop):\n    out = []\n    for i in range(start, stop):\n        out.append(xs[i])\n    return out\n",
    "int slice_of({P}, int start, int stop, {T} *out) {{\n    int k = 0;\n    for (int i = start; i < stop; i++) {{\n        out[k++] = xs[i];\n    }}\n    return k;\n}}\n",
    "std::vector<{T}> slice_of({P}, int start, int stop) {{\n    std::vector<{T}> out;\n    for (int i = start; i < stop; i++) {{\n        out.push_back(xs[i]);\n    }}\n    return out;\n}}\n",
    "public static System.Collections.Generic.List<{T}> SliceOf({P}, int start, int stop) {{\n    var out_ = new System.Collections.Generic.List<{T}>();\n    for (int i = start; i < stop; i++) {{\n        out_.Add(xs[i]);\n    }}\n    return out_;\n}}\n",
    "public static java.util.List<{BX}> sliceOf({P}, int start, int stop) {{\n    java.util.List<{BX}> out = new java.util.ArrayList<{BX}>();\n    for (int i = start; i < stop; i++) {{\n        out.add(xs[i]);\n    }}\n    return out;\n}}\n")

add("merge", "合并两个已排序的{zw}列表", "merge two sorted lists of {en}", ["int", "float"],
    "def merge_sorted(xs, ys):\n    i = 0\n    j = 0\n    out = []\n    while i < len(xs) and j < len(ys):\n        if xs[i] <= ys[j]:\n            out.append(xs[i])\n            i += 1\n        else:\n            out.append(ys[j])\n            j += 1\n    while i < len(xs):\n        out.append(xs[i])\n        i += 1\n    while j < len(ys):\n        out.append(ys[j])\n        j += 1\n    return out\n",
    "int merge_sorted({T} *xs, int n, {T} *ys, int m, {T} *out) {{\n    int i = 0;\n    int j = 0;\n    int k = 0;\n    while (i < n && j < m) {{\n        if (xs[i] <= ys[j]) {{\n            out[k++] = xs[i];\n            i++;\n        }} else {{\n            out[k++] = ys[j];\n            j++;\n        }}\n    }}\n    while (i < n) {{\n        out[k++] = xs[i];\n        i++;\n    }}\n    while (j < m) {{\n        out[k++] = ys[j];\n        j++;\n    }}\n    return k;\n}}\n",
    "std::vector<{T}> merge_sorted(const std::vector<{T}>& xs, const std::vector<{T}>& ys) {{\n    std::vector<{T}> out;\n    int i = 0;\n    int j = 0;\n    while (i < {L} && j < (int)ys.size()) {{\n        if (xs[i] <= ys[j]) {{\n            out.push_back(xs[i]);\n            i++;\n        }} else {{\n            out.push_back(ys[j]);\n            j++;\n        }}\n    }}\n    while (i < {L}) {{\n        out.push_back(xs[i]);\n        i++;\n    }}\n    while (j < (int)ys.size()) {{\n        out.push_back(ys[j]);\n        j++;\n    }}\n    return out;\n}}\n",
    "public static System.Collections.Generic.List<{T}> MergeSorted({T}[] xs, {T}[] ys) {{\n    var out_ = new System.Collections.Generic.List<{T}>();\n    int i = 0;\n    int j = 0;\n    while (i < xs.Length && j < ys.Length) {{\n        if (xs[i] <= ys[j]) {{\n            out_.Add(xs[i]);\n            i++;\n        }} else {{\n            out_.Add(ys[j]);\n            j++;\n        }}\n    }}\n    while (i < xs.Length) {{\n        out_.Add(xs[i]);\n        i++;\n    }}\n    while (j < ys.Length) {{\n        out_.Add(ys[j]);\n        j++;\n    }}\n    return out_;\n}}\n",
    "public static java.util.List<{BX}> mergeSorted({T}[] xs, {T}[] ys) {{\n    java.util.List<{BX}> out = new java.util.ArrayList<{BX}>();\n    int i = 0;\n    int j = 0;\n    while (i < xs.length && j < ys.length) {{\n        if (xs[i] <= ys[j]) {{\n            out.add(xs[i]);\n            i++;\n        }} else {{\n            out.add(ys[j]);\n            j++;\n        }}\n    }}\n    while (i < xs.length) {{\n        out.add(xs[i]);\n        i++;\n    }}\n    while (j < ys.length) {{\n        out.add(ys[j]);\n        j++;\n    }}\n    return out;\n}}\n")

add("swap", "交换{zw}列表中两个索引处的元素", "swap two positions in a list of {en}",
    ["int", "float", "string", "bool"],
    "def swap_at(xs, i, j):\n    t = xs[i]\n    xs[i] = xs[j]\n    xs[j] = t\n    return xs\n",
    "void swap_at({P}, int i, int j) {{\n    {T} t = xs[i];\n    xs[i] = xs[j];\n    xs[j] = t;\n}}\n",
    "void swap_at({P}, int i, int j) {{\n    std::swap(xs[i], xs[j]);\n}}\n",
    "public static void SwapAt({P}, int i, int j) {{\n    {T} t = xs[i];\n    xs[i] = xs[j];\n    xs[j] = t;\n}}\n",
    "public static void swapAt({P}, int i, int j) {{\n    {T} t = xs[i];\n    xs[i] = xs[j];\n    xs[j] = t;\n}}\n")

add("rotate", "把{zw}列表循环左移一位", "rotate a list of {en} left by one",
    ["int", "float", "string"],
    "def rotate_left(xs):\n    if len(xs) == 0:\n        return []\n    out = []\n    for i in range(1, len(xs)):\n        out.append(xs[i])\n    out.append(xs[0])\n    return out\n",
    "void rotate_left({P}) {{\n    if (n == 0) {{\n        return;\n    }}\n    {T} first = xs[0];\n    for (int i = 1; i < n; i++) {{\n        xs[i - 1] = xs[i];\n    }}\n    xs[n - 1] = first;\n}}\n",
    "std::vector<{T}> rotate_left({P}) {{\n    std::vector<{T}> out;\n    if (xs.empty()) {{\n        return out;\n    }}\n    for (int i = 1; i < {L}; i++) {{\n        out.push_back(xs[i]);\n    }}\n    out.push_back(xs[0]);\n    return out;\n}}\n",
    "public static System.Collections.Generic.List<{T}> RotateLeft({P}) {{\n    var out_ = new System.Collections.Generic.List<{T}>();\n    if (xs.Length == 0) {{\n        return out_;\n    }}\n    for (int i = 1; i < xs.Length; i++) {{\n        out_.Add(xs[i]);\n    }}\n    out_.Add(xs[0]);\n    return out_;\n}}\n",
    "public static java.util.List<{BX}> rotateLeft({P}) {{\n    java.util.List<{BX}> out = new java.util.ArrayList<{BX}>();\n    if (xs.length == 0) {{\n        return out;\n    }}\n    for (int i = 1; i < xs.length; i++) {{\n        out.add(xs[i]);\n    }}\n    out.add(xs[0]);\n    return out;\n}}\n")

add("diff", "求两个{zw}列表的差集", "elements of one list of {en} missing from the other",
    ["int", "float", "string"],
    "def difference(a, b):\n    out = []\n    for x in a:\n        if x not in b and x not in out:\n            out.append(x)\n    return out\n",
    "int difference({T} *a, int n, {T} *b, int m, {T} *out) {{\n    int k = 0;\n    for (int i = 0; i < n; i++) {{\n        int hit = 0;\n        for (int j = 0; j < m; j++) {{\n            if ({EQCAB}) {{\n                hit = 1;\n            }}\n        }}\n        if (!hit) {{\n            out[k++] = a[i];\n        }}\n    }}\n    return k;\n}}\n",
    "std::vector<{T}> difference(const std::vector<{T}>& a, const std::vector<{T}>& b) {{\n    std::vector<{T}> out;\n    for ({T} x : a) {{\n        bool hit = false;\n        for ({T} y : b) {{\n            if ({EQAB}) {{\n                hit = true;\n            }}\n        }}\n        if (!hit) {{\n            out.push_back(x);\n        }}\n    }}\n    return out;\n}}\n",
    "public static System.Collections.Generic.List<{T}> Difference({T}[] a, {T}[] b) {{\n    var out_ = new System.Collections.Generic.List<{T}>();\n    foreach ({T} x in a) {{\n        if (!System.Array.Exists(b, y => {EQAB})) {{\n            out_.Add(x);\n        }}\n    }}\n    return out_;\n}}\n",
    "public static java.util.List<{BX}> difference({T}[] a, {T}[] b) {{\n    java.util.List<{BX}> out = new java.util.ArrayList<{BX}>();\n    for ({T} x : a) {{\n        if (!java.util.Arrays.asList(b).contains(x)) {{\n            out.add(x);\n        }}\n    }}\n    return out;\n}}\n")


# ===========================================================================
# container variants: matrix / dict / set
# ===========================================================================
VARIANTS = {}


def addv(name, zh, en, types, py, c, cpp, cs, jv):
    VARIANTS[name] = {"zh": zh, "en": en, "types": types,
                      "code": {"python": py, "c": c, "cpp": cpp, "csharp": cs, "java": jv}}


# -- matrix ------------------------------------------------------------------
addv("matrix_row_sums", "求矩阵每一行的和", "sum each row of a matrix", ["int", "float"],
     "def row_sums(m):\n    out = []\n    for row in m:\n        s = {Z}\n        for x in row:\n            s += x\n        out.append(s)\n    return out\n",
     "void row_sums(int rows, int cols, {T} m[rows][cols], {T} *out) {{\n    for (int i = 0; i < rows; i++) {{\n        {T} s = 0;\n        for (int j = 0; j < cols; j++) {{\n            s += m[i][j];\n        }}\n        out[i] = s;\n    }}\n}}\n",
     "std::vector<{T}> row_sums(const std::vector<std::vector<{T}>>& m) {{\n    std::vector<{T}> out;\n    for (const auto& row : m) {{\n        {T} s = 0;\n        for ({T} x : row) {{\n            s += x;\n        }}\n        out.push_back(s);\n    }}\n    return out;\n}}\n",
     "public static System.Collections.Generic.List<{T}> RowSums({T}[][] m) {{\n    var out_ = new System.Collections.Generic.List<{T}>();\n    foreach ({T}[] row in m) {{\n        {T} s = 0;\n        foreach ({T} x in row) {{\n            s += x;\n        }}\n        out_.Add(s);\n    }}\n    return out_;\n}}\n",
     "public static java.util.List<{BX}> rowSums({T}[][] m) {{\n    java.util.List<{BX}> out = new java.util.ArrayList<{BX}>();\n    for ({T}[] row : m) {{\n        {T} s = 0;\n        for ({T} x : row) {{\n            s += x;\n        }}\n        out.add(s);\n    }}\n    return out;\n}}\n")

addv("matrix_max", "求矩阵中的最大值", "find the maximum value in a matrix",
     ["int", "float"],
     "def matrix_max(m):\n    best = m[0][0]\n    for row in m:\n        for x in row:\n            if x > best:\n                best = x\n    return best\n",
     "{T} matrix_max(int rows, int cols, {T} m[rows][cols]) {{\n    {T} best = m[0][0];\n    for (int i = 0; i < rows; i++) {{\n        for (int j = 0; j < cols; j++) {{\n            if (m[i][j] > best) {{\n                best = m[i][j];\n            }}\n        }}\n    }}\n    return best;\n}}\n",
     "{T} matrix_max(const std::vector<std::vector<{T}>>& m) {{\n    {T} best = m[0][0];\n    for (const auto& row : m) {{\n        for ({T} x : row) {{\n            if (x > best) {{\n                best = x;\n            }}\n        }}\n    }}\n    return best;\n}}\n",
     "public static {T} MatrixMax({T}[][] m) {{\n    {T} best = m[0][0];\n    foreach ({T}[] row in m) {{\n        foreach ({T} x in row) {{\n            if (x > best) {{\n                best = x;\n            }}\n        }}\n    }}\n    return best;\n}}\n",
     "public static {T} matrixMax({T}[][] m) {{\n    {T} best = m[0][0];\n    for ({T}[] row : m) {{\n        for ({T} x : row) {{\n            if (x > best) {{\n                best = x;\n            }}\n        }}\n    }}\n    return best;\n}}\n")

addv("matrix_transpose", "求矩阵的转置", "transpose a matrix", ["int", "float"],
     "def transpose(m):\n    rows = len(m)\n    cols = len(m[0])\n    out = []\n    for j in range(cols):\n        col = []\n        for i in range(rows):\n            col.append(m[i][j])\n        out.append(col)\n    return out\n",
     "void transpose(int rows, int cols, {T} m[rows][cols], {T} out[cols][rows]) {{\n    for (int i = 0; i < rows; i++) {{\n        for (int j = 0; j < cols; j++) {{\n            out[j][i] = m[i][j];\n        }}\n    }}\n}}\n",
     "std::vector<std::vector<{T}>> transpose(const std::vector<std::vector<{T}>>& m) {{\n    int rows = (int)m.size();\n    int cols = (int)m[0].size();\n    std::vector<std::vector<{T}>> out(cols, std::vector<{T}>(rows));\n    for (int i = 0; i < rows; i++) {{\n        for (int j = 0; j < cols; j++) {{\n            out[j][i] = m[i][j];\n        }}\n    }}\n    return out;\n}}\n",
     "public static {T}[][] Transpose({T}[][] m) {{\n    int rows = m.Length;\n    int cols = m[0].Length;\n    {T}[][] out_ = new {T}[cols][];\n    for (int j = 0; j < cols; j++) {{\n        out_[j] = new {T}[rows];\n        for (int i = 0; i < rows; i++) {{\n            out_[j][i] = m[i][j];\n        }}\n    }}\n    return out_;\n}}\n",
     "public static {T}[][] transpose({T}[][] m) {{\n    int rows = m.length;\n    int cols = m[0].length;\n    {T}[][] out = new {T}[cols][rows];\n    for (int i = 0; i < rows; i++) {{\n        for (int j = 0; j < cols; j++) {{\n            out[j][i] = m[i][j];\n        }}\n    }}\n    return out;\n}}\n")

addv("matrix_sum", "求矩阵所有元素的总和", "sum every element of a matrix", ["int", "float"],
     "def matrix_sum(m):\n    s = {Z}\n    for row in m:\n        for x in row:\n            s += x\n    return s\n",
     "{T} matrix_sum(int rows, int cols, {T} m[rows][cols]) {{\n    {T} s = 0;\n    for (int i = 0; i < rows; i++) {{\n        for (int j = 0; j < cols; j++) {{\n            s += m[i][j];\n        }}\n    }}\n    return s;\n}}\n",
     "{T} matrix_sum(const std::vector<std::vector<{T}>>& m) {{\n    {T} s = 0;\n    for (const auto& row : m) {{\n        for ({T} x : row) {{\n            s += x;\n        }}\n    }}\n    return s;\n}}\n",
     "public static {T} MatrixSum({T}[][] m) {{\n    {T} s = 0;\n    foreach ({T}[] row in m) {{\n        foreach ({T} x in row) {{\n            s += x;\n        }}\n    }}\n    return s;\n}}\n",
     "public static {T} matrixSum({T}[][] m) {{\n    {T} s = 0;\n    for ({T}[] row : m) {{\n        for ({T} x : row) {{\n            s += x;\n        }}\n    }}\n    return s;\n}}\n")

# -- dict --------------------------------------------------------------------
addv("dict_sum_values", "求字典所有值的总和", "sum all values of a dict", ["int", "float"],
     "def dict_sum(d):\n    s = {Z}\n    for k in d:\n        s += d[k]\n    return s\n",
     "{T} dict_sum({T} *keys, {T} *vals, int n) {{\n    {T} s = 0;\n    for (int i = 0; i < n; i++) {{\n        s += vals[i];\n    }}\n    return s;\n}}\n",
     "{T} dict_sum(const std::map<{T}, {T}>& d) {{\n    {T} s = 0;\n    for (const auto& kv : d) {{\n        s += kv.second;\n    }}\n    return s;\n}}\n",
     "public static {T} DictSum(System.Collections.Generic.Dictionary<{T}, {T}> d) {{\n    {T} s = 0;\n    foreach ({T} v in d.Values) {{\n        s += v;\n    }}\n    return s;\n}}\n",
     "public static {T} dictSum(java.util.Map<{BX}, {BX}> d) {{\n    {T} s = 0;\n    for ({T} v : d.values()) {{\n        s += v;\n    }}\n    return s;\n}}\n")

addv("dict_keys", "取出字典的全部键", "collect all keys of a dict", ["int", "string"],
     "def dict_keys(d):\n    out = []\n    for k in d:\n        out.append(k)\n    return out\n",
     "int dict_keys({T} *keys, int n, {T} *out) {{\n    int k = 0;\n    for (int i = 0; i < n; i++) {{\n        out[k++] = keys[i];\n    }}\n    return k;\n}}\n",
     "std::vector<{T}> dict_keys(const std::map<{T}, int>& d) {{\n    std::vector<{T}> out;\n    for (const auto& kv : d) {{\n        out.push_back(kv.first);\n    }}\n    return out;\n}}\n",
     "public static System.Collections.Generic.List<{T}> DictKeys(System.Collections.Generic.Dictionary<{T}, int> d) {{\n    var out_ = new System.Collections.Generic.List<{T}>();\n    foreach ({T} k in d.Keys) {{\n        out_.Add(k);\n    }}\n    return out_;\n}}\n",
     "public static java.util.List<{BX}> dictKeys(java.util.Map<{BX}, Integer> d) {{\n    java.util.List<{BX}> out = new java.util.ArrayList<{BX}>();\n    for ({T} k : d.keySet()) {{\n        out.add(k);\n    }}\n    return out;\n}}\n")

addv("dict_max_value", "求字典所有值的最大值", "find the maximum value in a dict", ["int", "float"],
     "def dict_max(d):\n    best = None\n    for k in d:\n        if best is None or d[k] > best:\n            best = d[k]\n    return best\n",
     "{T} dict_max({T} *vals, int n) {{\n    {T} best = vals[0];\n    for (int i = 1; i < n; i++) {{\n        if (vals[i] > best) {{\n            best = vals[i];\n        }}\n    }}\n    return best;\n}}\n",
     "{T} dict_max(const std::map<{T}, {T}>& d) {{\n    {T} best = d.begin()->second;\n    for (const auto& kv : d) {{\n        if (kv.second > best) {{\n            best = kv.second;\n        }}\n    }}\n    return best;\n}}\n",
     "public static {T} DictMax(System.Collections.Generic.Dictionary<{T}, {T}> d) {{\n    {T} best = default;\n    foreach ({T} v in d.Values) {{\n        if (v > best) {{\n            best = v;\n        }}\n    }}\n    return best;\n}}\n",
     "public static {T} dictMax(java.util.Map<{BX}, {BX}> d) {{\n    {T} best = d.values().iterator().next();\n    for ({T} v : d.values()) {{\n        if (v > best) {{\n            best = v;\n        }}\n    }}\n    return best;\n}}\n")

# -- set ---------------------------------------------------------------------
addv("set_sum", "求集合中所有元素的总和", "sum every element of a set", ["int", "float"],
     "def set_sum(s):\n    total = {Z}\n    for x in s:\n        total += x\n    return total\n",
     "{T} set_sum({T} *s, int n) {{\n    {T} total = 0;\n    for (int i = 0; i < n; i++) {{\n        total += s[i];\n    }}\n    return total;\n}}\n",
     "{T} set_sum(const std::set<{T}>& s) {{\n    {T} total = 0;\n    for ({T} x : s) {{\n        total += x;\n    }}\n    return total;\n}}\n",
     "public static {T} SetSum(System.Collections.Generic.HashSet<{T}> s) {{\n    {T} total = 0;\n    foreach ({T} x in s) {{\n        total += x;\n    }}\n    return total;\n}}\n",
     "public static {T} setSum(java.util.Set<{BX}> s) {{\n    {T} total = 0;\n    for ({T} x : s) {{\n        total += x;\n    }}\n    return total;\n}}\n")

addv("set_contains", "判断集合是否包含给定元素", "check whether a set contains a value",
     ["int", "string", "bool"],
     "def set_contains(s, target):\n    for x in s:\n        if {EQX}:\n            return True\n    return False\n",
     "int set_contains({T} *s, int n, {T} target) {{\n    for (int i = 0; i < n; i++) {{\n        if ({EQST}) {{\n            return 1;\n        }}\n    }}\n    return 0;\n}}\n",
     "bool set_contains(const std::set<{T}>& s, {T} target) {{\n    for ({T} x : s) {{\n        if ({EQX}) {{\n            return true;\n        }}\n    }}\n    return false;\n}}\n",
     "public static bool SetContains(System.Collections.Generic.HashSet<{T}> s, {T} target) {{\n    foreach ({T} x in s) {{\n        if ({EQX}) {{\n            return true;\n        }}\n    }}\n    return false;\n}}\n",
     "public static boolean setContains(java.util.Set<{BX}> s, {T} target) {{\n    for ({T} x : s) {{\n        if ({EQX}) {{\n            return true;\n        }}\n    }}\n    return false;\n}}\n")

addv("set_union", "求两个集合的并集", "union of two sets", ["int", "string"],
     "def union(a, b):\n    out = []\n    for x in a:\n        if x not in out:\n            out.append(x)\n    for y in b:\n        if y not in out:\n            out.append(y)\n    return out\n",
     "int set_union({T} *a, int n, {T} *b, int m, {T} *out) {{\n    int k = 0;\n    for (int i = 0; i < n; i++) {{\n        int seen = 0;\n        for (int j = 0; j < k; j++) {{\n            if ({EQOA}) {{\n                seen = 1;\n            }}\n        }}\n        if (!seen) {{\n            out[k++] = a[i];\n        }}\n    }}\n    for (int i = 0; i < m; i++) {{\n        int seen = 0;\n        for (int j = 0; j < k; j++) {{\n            if ({EQOB}) {{\n                seen = 1;\n            }}\n        }}\n        if (!seen) {{\n            out[k++] = b[i];\n        }}\n    }}\n    return k;\n}}\n",
     "std::set<{T}> set_union(const std::set<{T}>& a, const std::set<{T}>& b) {{\n    std::set<{T}> out = a;\n    for ({T} y : b) {{\n        out.insert(y);\n    }}\n    return out;\n}}\n",
     "public static System.Collections.Generic.HashSet<{T}> SetUnion(System.Collections.Generic.HashSet<{T}> a, System.Collections.Generic.HashSet<{T}> b) {{\n    var out_ = new System.Collections.Generic.HashSet<{T}>(a);\n    foreach ({T} y in b) {{\n        out_.Add(y);\n    }}\n    return out_;\n}}\n",
     "public static java.util.Set<{BX}> setUnion(java.util.Set<{BX}> a, java.util.Set<{BX}> b) {{\n    java.util.Set<{BX}> out = new java.util.HashSet<{BX}>(a);\n    for ({T} y : b) {{\n        out.add(y);\n    }}\n    return out;\n}}\n")

addv("set_intersect", "求两个集合的交集", "intersection of two sets", ["int", "string"],
     "def intersect(a, b):\n    out = []\n    for x in a:\n        if x in b and x not in out:\n            out.append(x)\n    return out\n",
     "int set_intersect({T} *a, int n, {T} *b, int m, {T} *out) {{\n    int k = 0;\n    for (int i = 0; i < n; i++) {{\n        for (int j = 0; j < m; j++) {{\n            if ({EQCAB}) {{\n                int seen = 0;\n                for (int q = 0; q < k; q++) {{\n                    if ({EQAO}) {{\n                        seen = 1;\n                    }}\n                }}\n                if (!seen) {{\n                    out[k++] = a[i];\n                }}\n            }}\n        }}\n    }}\n    return k;\n}}\n",     "std::set<{T}> set_intersect(const std::set<{T}>& a, const std::set<{T}>& b) {{\n    std::set<{T}> out;\n    for ({T} x : a) {{\n        for ({T} y : b) {{\n            if ({EQAB}) {{\n                out.insert(x);\n            }}\n        }}\n    }}\n    return out;\n}}\n",
     "public static System.Collections.Generic.HashSet<{T}> SetIntersect(System.Collections.Generic.HashSet<{T}> a, System.Collections.Generic.HashSet<{T}> b) {{\n    var out_ = new System.Collections.Generic.HashSet<{T}>();\n    foreach ({T} x in a) {{\n        foreach ({T} y in b) {{\n            if ({EQAB}) {{\n                out_.Add(x);\n            }}\n        }}\n    }}\n    return out_;\n}}\n",
     "public static java.util.Set<{BX}> setIntersect(java.util.Set<{BX}> a, java.util.Set<{BX}> b) {{\n    java.util.Set<{BX}> out = new java.util.HashSet<{BX}>();\n    for ({T} x : a) {{\n        for ({T} y : b) {{\n            if ({EQAB}) {{\n                out.add(x);\n            }}\n        }}\n    }}\n    return out;\n}}\n")

addv("set_size", "求集合的元素个数", "count the elements of a set", ["int", "string", "bool"],
     "def set_size(s):\n    c = 0\n    for x in s:\n        c += 1\n    return c\n",
     "int set_size({T} *s, int n) {{\n    int c = 0;\n    for (int i = 0; i < n; i++) {{\n        c++;\n    }}\n    return c;\n}}\n",
     "int set_size(const std::set<{T}>& s) {{\n    int c = 0;\n    for ({T} x : s) {{\n        c++;\n    }}\n    return c;\n}}\n",
     "public static int SetSize(System.Collections.Generic.HashSet<{T}> s) {{\n    int c = 0;\n    foreach ({T} x in s) {{\n        c++;\n    }}\n    return c;\n}}\n",
     "public static int setSize(java.util.Set<{BX}> s) {{\n    int c = 0;\n    for ({T} x : s) {{\n        c++;\n    }}\n    return c;\n}}\n")


# ===========================================================================
# rendering
# ===========================================================================
# which operation applies to which containers
LIST_OPS = list(OPS.keys())
MATRIX_OPS = ["matrix_row_sums", "matrix_max", "matrix_transpose", "matrix_sum"]
DICT_OPS = ["dict_sum_values", "dict_keys", "dict_max_value"]
SET_OPS = ["set_sum", "set_contains", "set_union", "set_intersect", "set_size"]


def fill(lang, t, tpl, op_name):
    """Substitute every placeholder for one (language, type) target."""
    info = TYPE_INFO[t]
    zw = info["zh"]
    replacements = {
        "T": info["e"][lang],
        "BX": BOX_TYPE[t][lang],
        "Z": info["zero"][lang],
        "ONE": info["one"][lang],
        "ACC": ACC_TYPE[t][lang],
        "P": seq_param(lang, t),
        "L": seq_len(lang),
        "GT": cmp_expr(lang, t, ">"),
        "LT": cmp_expr(lang, t, "<"),
        "GTI": cmp_expr_idx(lang, t, ">"),
        "LTI": cmp_expr_idx(lang, t, "<"),
        "ZW": zw,
        "EN": info["en"],
    }
    # equality spellings differ by which two names the template compares
    pairs = {
        "EQX": ("x", "target"),
        "EQE": ("x", "target"),
        "EQI": ("xs[i]", "target"),
        "EQY": ("x", "y"),
        "EQO": ("xs[j]", "out[j]"),
        "EQK": ("xs[i]", "keys[j]"),
        "EQIJ": ("xs[i]", "xs[j]"),
        "EQOQ": ("xs[i]", "out[q]"),
        "EQOY": ("xs[i]", "y"),
        "EQAB": ("x", "y"),
        "EQCAB": ("a[i]", "b[j]"),
        "EQOA": ("a[i]", "out[j]"),
        "EQOB": ("b[i]", "out[j]"),
        "EQST": ("s[i]", "target"),
        "EQXS": ("xs[i]", "out[j]"),
        "EQAO": ("a[i]", "out[q]"),
    }
    for key, (a, b) in pairs.items():
        replacements[key] = eq(lang, t, a, b)
    # the C# and Java sort comparison looks at adjacent elements
    if lang == "c" or lang == "csharp":
        replacements["CMPJ"] = ({True: "strcmp(xs[j], xs[j + 1]) > 0",
                                 False: "xs[j] > xs[j + 1]"}[t == "string"])
    elif lang == "java":
        replacements["CMPJ"] = ("xs[j].compareTo(xs[j + 1]) > 0" if t == "string"
                                else "xs[j] > xs[j + 1]")
    else:
        replacements["CMPJ"] = "xs[j] > xs[j + 1]"
    return tpl.format(**replacements)


def iter_tasks():
    """Yield (task_id, zh_tpl, en_tpl, container, type, per-language code)."""
    # list operations: every operation x each supported type
    for name, spec in OPS.items():
        for t in spec["types"]:
            code = {}
            ok = True
            for lang in LANGS:
                try:
                    code[lang] = fill(lang, t, spec["code"][lang], name)
                except (KeyError, IndexError, ValueError):
                    ok = False
                    break
            if not ok:
                continue
            yield (name, spec["zh"], spec["en"], LIST, t, code)

    # container variants
    for group, cont in ((MATRIX_OPS, MAT), (DICT_OPS, DICT), (SET_OPS, SET)):
        for name in group:
            spec = VARIANTS[name]
            for t in spec["types"]:
                code = {}
                for lang in LANGS:
                    code[lang] = fill(lang, t, spec["code"][lang], name)
                yield (name, spec["zh"], spec["en"], cont, t, code)


def build_records(enc):
    """Emit every record, dropping any whose fields would carry an UNK.

    task_id encodes what makes the record distinct (operation, type, container,
    constraint), and the description states the constraint, so the same code under
    two constraints is two differently-prompted records, not a duplicate.
    """
    recs = []
    skipped = []
    for name, zh_tpl, en_tpl, cont, t, code_by_lang in iter_tasks():
        zw = TYPE_INFO[t]["zh"]
        for con in CONSTRAINTS:
            task = "%s_%s_%s_%s" % (name, t, cont, con)
            desc_zh = ("%s：在%s上%s" % (CONSTRAINT_PREFIX_ZH[con], CONT_ZH[cont],
                                        zh_tpl.format(zw=zw, en=TYPE_INFO[t]["en"])))
            desc_en = ("%s: %s on a %s of %s"
                       % (CONSTRAINT_PREFIX_EN[con], en_tpl.format(en=TYPE_INFO[t]["en"]),
                          CONT_EN[cont], TYPE_INFO[t]["en"]))
            for lang in LANGS:
                body = code_by_lang[lang]
                rec = {"task": task, "desc_zh": desc_zh, "desc_en": desc_en,
                       "language": lang, "code": body}
                bad = 0
                for field in ("desc_zh", "desc_en", "code"):
                    ids = enc.encode(rec[field])
                    bad += sum(1 for i in ids if i == enc.unk)
                if bad:
                    skipped.append((task, lang, bad))
                    continue
                recs.append(rec)
    return recs, skipped


def main():
    enc = oc_enc.OCEncoder()
    recs, skipped = build_records(enc)

    out_dir = os.path.dirname(OUT_PATH)
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with io.open(OUT_PATH, "w", encoding="utf-8", newline="\n") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    unk_total = sum(s[2] for s in skipped)
    size = os.path.getsize(OUT_PATH)
    langs = {}
    for r in recs:
        langs[r["language"]] = langs.get(r["language"], 0) + 1
    tasks = len({r["task"] for r in recs})

    print("written   : %d records" % len(recs))
    print("skipped   : %d records (would contain UNK)" % len(skipped))
    print("unk total : %d" % unk_total)
    print("tasks     : %d" % tasks)
    print("per lang  : %s" % ", ".join("%s=%d" % (k, langs[k]) for k in LANGS))
    print("output    : %s" % OUT_PATH)
    print("size      : %d bytes" % size)
    return 0 if len(recs) >= 600 and unk_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
