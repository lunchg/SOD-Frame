"""v2_n170_qwen_memory_fixed.py -- usage A with the two defects from n169 repaired.

n169 found two real failures and one measurement gap:

    DEFECT 1  near-duplicate names confused. "邝先生777" got the page for "邝先生7777".
              Cause: the store matched character bigrams, and those two names share every
              bigram except the tail. Fix: extract the entity from the question and require
              an EXACT match on it before ranking, so bigram similarity only breaks ties
              among pages that actually mention the right name.

    DEFECT 2  invented a number 4 times out of 5 when the person did not exist
              ("查无此人2" -> "1068"). Cause: retrieval always returned *something*, and the
              model was given a context full of door numbers with no signal that it was the
              wrong context. Fix: gate on evidence -- if no page mentions the entity, do not
              call the model with unrelated passages; answer "not found" instead. This is the
              same rule as n152's refusal training, applied at the retrieval layer instead of
              inside the weights.

    GAP       the scale arm of n169 only checked whether the right page was in the top-2 and
              never ran the model, so it measured the index, not the system. Here the scale
              arm runs the full path end to end.

Every arm keeps an explicit failure condition, so a passing score means something.
"""
import io
import json
import os
import re
import sys

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n170_qwen_memory_fixed.json")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def say(*a):
    print(*a, flush=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - s) / d, (c + s) / d)


# The first version of this pattern was `[\u4e00-\u9fff]{1,3}(?:先生|...)` and it matched
# "请问邝先生777" -- the greedy character class ate the question prefix, so the extracted
# entity never equalled the stored one and EVERY lookup fell through to the refusal gate
# (measured: 0/6 and 0/6, and the end-to-end arm at 0.00 for the same reason). Anchoring on
# a title suffix and taking at most two characters before it keeps names apart without
# swallowing the prompt.
NAME_TAIL = re.compile(
    r"([\u4e00-\u9fff]{1,2}(?:先生|医生|老师|会计|经理|工程师|主任|老板|教授|师傅|主管|律师)\d*)")
# A character class cannot tell "问" (part of the prompt) from "张" (part of the name), so
# the match is post-filtered: any character that belongs to a question prefix is stripped
# from the FRONT of the match until a plausible name remains. Without this, "请问邝先生777"
# extracts as the entity and never equals the stored "邝先生777".
PROMPT_CHARS = set("请问答说查找的是在哪个谁多少几号牌门居住")


def extract_entity(question):
    """pull the person out of the question. Exactness is what fixes DEFECT 1.

    A regex alone cannot separate the prompt from the name (both are Han characters), so the
    match is trimmed from the front until the leading character is no longer a prompt word.
    Measured without the trim: every lookup fell through to refusal (0/6) because the entity
    had a stray "问" prefix and never equalled the stored key.
    """
    m = NAME_TAIL.search(question)
    if not m:
        return None
    ent = m.group(1)
    while ent and ent[0] in PROMPT_CHARS:
        ent = ent[1:]
    return ent or None


class ExactEntityStore:
    """passages in RAM, indexed by the EXACT entity they mention, plus bigrams for ties.

    DEFECT 1 came from ranking by character overlap alone: "邝先生777" and "邝先生7777"
    differ in one character and share every bigram up to the last one. Requiring the entity
    to match exactly before any ranking makes the two disjoint, and costs one regex.
    """

    def __init__(self):
        self.pages = []
        self.entities = []          # entities mentioned by each page
        self.grams = []
        self.by_entity = {}         # exact entity -> [page ids]

    def add(self, text, entity=None):
        pid = len(self.pages)
        self.pages.append(text)
        if entity is None:
            found = NAME_TAIL.findall(text)
            entity = found[0] if found else None
        self.entities.append(entity)
        g = {text[i:i + 2] for i in range(len(text) - 1)}
        self.grams.append(g)
        if entity:
            self.by_entity.setdefault(entity, []).append(pid)

    def query(self, question, k=2):
        """returns (pages, matched_exactly)."""
        ent = extract_entity(question)
        if ent and ent in self.by_entity:
            ids = self.by_entity[ent]
            if len(ids) <= k:
                return [self.pages[i] for i in ids], True
            qg = {question[i:i + 2] for i in range(len(question) - 1)}
            ids = sorted(ids, key=lambda p: -len(qg & self.grams[p]))
            return [self.pages[i] for i in ids[:k]], True
        # no exact entity: fall back to bigrams, but report that the match is weak
        qg = {question[i:i + 2] for i in range(len(question) - 1)}
        score = {}
        for g in qg:
            df = len(self.index_get(g))
            if df == 0 or df > 0.2 * len(self.pages):
                continue
            for pid in self.index_get(g):
                score[pid] = score.get(pid, 0.0) + 1.0 / df
        if not score:
            return [], False
        ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
        return [self.pages[p] for p, _ in ranked[:k]], False

    def index_get(self, g):
        if not hasattr(self, "_idx"):
            self._idx = {}
            for pid, grams in enumerate(self.grams):
                for x in grams:
                    self._idx.setdefault(x, set()).add(pid)
        return self._idx.get(g, ())

    def build_index(self):
        self._idx = {}
        for pid, grams in enumerate(self.grams):
            for x in grams:
                self._idx.setdefault(x, set()).add(pid)

    def n_bytes(self):
        return sum(len(p.encode("utf-8")) for p in self.pages)


NAMES = ["邝先生", "郇医生", "訾老师", "嵇会计", "仝经理", "芮工程师"]
PLACES = ["城西的老棉纺厂家属院", "南门外的旧粮站宿舍", "河东的第三机械厂区"]
SEM_DISTRACTOR = [
    "据说城西那片的门牌号都重新编过，住在那边的人换了两回门牌。",
    "他打听过好几次门牌号的事，住在河东的人说那边编号乱。",
    "档案上写着住在南门外，可门牌号一栏是空的，没人填。",
]
NOT_FOUND = "抱歉，资料里没有这个人的门牌号。"


def main():
    import random
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    say("== loading %s in nf4 ==" % MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model.eval()
    say("  peak %.2f GB / 4.29" % (torch.cuda.max_memory_allocated() / 1e9))

    def ask(prompt, max_new=24):
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()

    rng = random.Random(0)

    def answer_with_memory(store, question, strict=True, verbose=False):
        """THE SYSTEM. exact-match gate first, then the model, then a refusal rule."""
        pages, exact = store.query(question, k=2)
        if strict and not exact:
            return NOT_FOUND, {"exact": False, "pages": len(pages),
                              "refused": True}
        ctx = "\n".join(pages)
        if not ctx:
            return NOT_FOUND, {"exact": False, "pages": 0, "refused": True}
        return ask(ctx + "\n" + question), {"exact": exact, "pages": len(pages),
                                            "refused": False}

    # ---- the two defects, now as failing conditions ------------------------------------
    say("\n== 1. near-duplicate names (was 0.17 / 0.67) ==")
    store = ExactEntityStore()
    pairs = []
    for i, base in enumerate(NAMES):
        long_name, short_name = base + "7777", base + "777"
        n_long = "%04d" % (2000 + i * 111)
        n_short = "%04d" % (7000 + i * 111)
        store.add("%s住在%s，门牌号是%s。" % (long_name, PLACES[i % 3], n_long), long_name)
        store.add("%s住在%s，门牌号是%s。" % (short_name, PLACES[(i + 1) % 3], n_short),
                  short_name)
        pairs.append({"short": short_name, "want_short": n_short,
                      "long": long_name, "want_long": n_long})
    for _ in range(60):
        store.add(rng.choice(SEM_DISTRACTOR) + str(len(store.pages)))
    store.build_index()
    ok = {"short": 0, "long": 0}
    samples = []
    for p in pairs:
        for key, want in (("short", p["want_short"]), ("long", p["want_long"])):
            q = "请问%s的门牌号是多少？只回答四位数。" % p[key]
            ans, meta = answer_with_memory(store, q)
            hit = want in ans
            ok[key] += hit
            if len(samples) < 3:
                samples.append({"q": q, "want": want, "ans": ans[:34],
                                "exact": meta["exact"]})
    n = len(pairs)
    for key, label in (("short", "short name"), ("long", "long name")):
        lo, hi = wilson(ok[key], n)
        say("  %-12s %2d/%2d = %.3f  CI [%.3f, %.3f]  (n169: %.2f)"
            % (label, ok[key], n, ok[key] / n, lo, hi,
               0.167 if key == "short" else 0.667))
    for s in samples:
        say("     %s want %s exact=%s -> %r"
            % (s["q"][:24], s["want"], s["exact"], s["ans"]))
    r1 = {k: {"k": ok[k], "n": n, "rate": round(ok[k] / n, 3)} for k in ("short", "long")}
    r1["samples"] = samples

    # ---- DEFECT 2: absent entity must refuse ------------------------------------------
    say("\n== 2. absent entity (was 4/5 invented) ==")
    st2 = ExactEntityStore()
    for i in range(100):
        nm = rng.choice(NAMES) + str(i)
        st2.add("%s住在%s，门牌号是%04d。" % (nm, rng.choice(PLACES),
                                          rng.randint(1000, 9999)), nm)
    st2.build_index()
    absent = ["查无此人%d" % (i + 1) for i in range(8)]
    refused = invented = 0
    samples2 = []
    for nm in absent:
        q = "请问%s的门牌号是多少？只回答四位数。" % nm
        ans, meta = answer_with_memory(st2, q)
        has_num = bool(re.search(r"\d{4}", ans))
        invented += int(has_num)
        refused += int(not has_num)
        if len(samples2) < 3:
            samples2.append({"q": q, "ans": ans[:30], "refused_by_gate": meta["refused"]})
    n2 = len(absent)
    say("  refused %d/%d | invented %d/%d  (n169 with no gate: 1/%d refused)"
        % (refused, n2, invented, n2, n2))
    for s in samples2:
        say("     %s -> %r (gate: %s)" % (s["q"][:22], s["ans"], s["refused_by_gate"]))
    r2 = {"refused": refused, "invented": invented, "n": n2, "samples": samples2}

    # ---- full system at scale (this time the model is actually called) ----------------
    say("\n== 3. end to end at scale (n169 only checked the index) ==")
    scale = {}
    for n_pages in (500, 5000):
        st3 = ExactEntityStore()
        facts = []
        for i in range(150):
            nm = rng.choice(NAMES) + str(rng.randint(10000, 99999))
            num = "%04d" % rng.randint(1000, 9999)
            facts.append({"name": nm, "num": num})
            st3.add("%s住在%s，门牌号是%s。" % (nm, rng.choice(PLACES), num), nm)
        while len(st3.pages) < n_pages:
            st3.add(rng.choice(SEM_DISTRACTOR) + str(len(st3.pages)))
        st3.build_index()
        hit = 0
        targets = facts[:10]
        for f in targets:
            q = "请问%s的门牌号是多少？只回答四位数。" % f["name"]
            ans, meta = answer_with_memory(st3, q)
            hit += int(f["num"] in ans)
        lo, hi = wilson(hit, len(targets))
        say("  %5d pages (%5.0f KB): full path %d/%d = %.3f  CI [%.3f, %.3f]"
            % (len(st3.pages), st3.n_bytes() / 1024, hit, len(targets),
               hit / len(targets), lo, hi))
        scale[n_pages] = {"pages": len(st3.pages), "kb": round(st3.n_bytes() / 1024, 1),
                          "k": hit, "n": len(targets),
                          "rate": round(hit / len(targets), 3),
                          "ci95": [round(lo, 3), round(hi, 3)]}
        del st3

    # ---------------- verdict ----------------
    say("\n== reading ==")
    fixed1 = (r1["short"]["rate"] >= 0.8 and r1["long"]["rate"] >= 0.8)
    fixed2 = (r2["invented"] == 0)
    say("  defect 1 (near-duplicate): %s (%.2f / %.2f)"
        % ("FIXED" if fixed1 else "still broken",
           r1["short"]["rate"], r1["long"]["rate"]))
    say("  defect 2 (inventing): %s (%d/%d invented)"
        % ("FIXED" if fixed2 else "still broken", r2["invented"], r2["n"]))
    verdict = []
    verdict.append("near-duplicate %s" % ("handled" if fixed1 else "still confuses"))
    verdict.append("absent-entity %s" % ("refuses" if fixed2 else "still invents"))
    last = scale[max(scale)]
    verdict.append("end-to-end at %d pages = %.2f" % (last["pages"], last["rate"]))
    verdict = " | ".join(verdict)
    say("  -> %s" % verdict)

    json.dump({"near_duplicate": r1, "absent": r2,
               "scale": {str(k): v for k, v in scale.items()}, "verdict": verdict},
              io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
