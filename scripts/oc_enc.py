"""oc_enc.py -- connect the 10,000-entry BPEmb Chinese BPE vocab that has been sitting
on disk unused while the model ran on a 108-character vocab.

Why this exists (measured, not assumed):
  The model ran with vocab_size=108, built from the characters that happen to appear in
  this project's own task strings. Consequence measured today:

      "键 55 的值。只输出数字。"   -> 14 tokens, "键" becomes <UNK>
      "k 55 = ?"                ->  8 tokens, 3 of 8 are <UNK>

  So the prompt the model receives does not even contain the word "键". Every key was
  encoded as an UNK followed by digits, which is one reason 1500 keys would not train
  (train exact = 0.000, loss stuck at 7.83) while 16 keys did.

The vocab file: data/zh/zh.wiki.bpe.vs10000.d300.w2v.txt
  line 1 header "10000 300", then 10,000 BPE entries.
  Verified content: 7,689 single CJK characters (including 键 值 项 槽 排 名 之 和 加 计 算),
  the rest are subwords and byte pieces.

Design choice: character-level mapping over the 10,000 entries, no BPE merge.
  * every task character is a single entry, so no merge is needed to cover the tasks
  * merging would shorten sequences further, but it would also make the key encoding
    depend on which merges apply, which is a new variable this step does not need
  * unknown characters fall back to <UNK> and are COUNTED, so coverage is reported
    rather than silently degrading

Special ids follow the file order, which keeps <unk>/<s>/</s> at 0/1/2 as the model's
existing code expects (PAD/BOS/EOS/UNK sit in the same slots).
"""
from __future__ import annotations

import io
import os

VOCAB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "zh", "zh.wiki.bpe.vs10000.d300.w2v.txt")


def load_bpe_tokens(path=VOCAB_PATH):
    """Return the 10,000 entry list, header stripped."""
    toks = []
    with io.open(path, encoding="utf-8") as f:
        header = f.readline().split()
        if len(header) != 2:
            raise ValueError("unexpected header in %s: %r" % (path, header))
        for line in f:
            parts = line.rstrip("\n").split(" ")
            if parts and parts[0]:
                toks.append(parts[0])
    return toks


def build_char_vocab(path=VOCAB_PATH, extra_specials=(), corpus_append=True):
    """Map every single-character entry to an id, keeping BPE order.

    Multi-character subwords are skipped on purpose: the model is character-level, so
    an id for "0000" would never be produced by encode() and would only waste an
    embedding row.

    Measured gaps this closes, in the order they were found:

    (a) BPEmb carries the CJK characters a task needs (键 值 项 槽 排 名 加 计 算 ...)
        but NOT the ASCII space and five fullwidth punctuation marks. That left 14 UNKs
        in six short prompts. They are appended below.

    (b) n36 measured something worse: FOUR of eight script pairs collapse to one id.
            'A' -> 0 and 'B' -> 0      (every uppercase ASCII letter)
            'П' -> 0 and 'Д' -> 0      (every Cyrillic character)
            '😀' -> 0 and '🎉' -> 0     (every emoji)
            '∑' -> 0 and '∏' -> 0      (every math symbol)
        Two different characters that share id 0 are ONE IDENTICAL INPUT to the model.
        No amount of context or training can separate them -- the information is lost at
        the encoder. That is not a learning limit, it is a hole in the vocabulary.

    (c) FIX for (b): append the full printable ASCII range (32..126) so uppercase and
        every ASCII symbol gets its own row. A script with a small alphabet (Cyrillic
        33+33, Greek, Arabic) is also appended, because those are cheap and real.

    Appending, never inserting: every existing id keeps its value, so any state written
    under the old vocabulary stays valid and no stored logit index shifts.
    """
    raw = load_bpe_tokens(path)
    specials = ["<unk>", "<s>", "</s>", "<pad>", "<bos>", "<eos>", "<unk_extra>"]
    # (a) task symbols the BPEmb file lacks but our prompts use (measured, not guessed)
    TASK_SYMBOLS = [" ", "，", "；", "？", "！", "：", "（", "）", "\u3000"]
    file_specials = [t for t in raw if t.startswith("<") and t.endswith(">")]
    tokens = []
    seen = set()
    for t in file_specials:
        if t not in seen:
            seen.add(t)
            tokens.append(t)
    for t in specials:
        if t not in seen:
            seen.add(t)
            tokens.append(t)
    # NOTE: extra_specials used to be appended HERE, before the single characters. That is
    # an INSERTION in disguise: passing anything made every later id shift, which would
    # silently invalidate every stored checkpoint. Measured: two extra specials moved 8614
    # ids by two positions (id 7 went from '0' to '<ask>'). They are appended at the very
    # end of this function instead.

    n_single = n_multi = 0
    for t in raw:
        if t in seen or len(t) != 1:
            if len(t) != 1 and t not in seen:
                n_multi += 1
            continue
        seen.add(t)
        tokens.append(t)
        n_single += 1

    n_symbols = 0
    for t in TASK_SYMBOLS:
        if t not in seen:
            seen.add(t)
            tokens.append(t)
            n_symbols += 1

    # (c) printable ASCII: this is what n36 found missing (uppercase, symbols)
    n_ascii = 0
    for cp in range(32, 127):
        ch = chr(cp)
        if ch not in seen:
            seen.add(ch)
            tokens.append(ch)
            n_ascii += 1

    # (c2) WHITESPACE CONTROL characters. n94 measured that these were absent, and the
    # consequence is not cosmetic: a code line "\tif x:\n\t\treturn y\n" encoded to 18
    # tokens of which 5 were <unk>, because the newline and tab were dropped. For Python
    # indentation IS syntax, so this makes code untrainable. Added before the corpus work.
    n_control = 0
    for ch in ("\n", "\t", "\r"):
        if ch not in seen:
            seen.add(ch)
            tokens.append(ch)
            n_control += 1

    # (c) small-alphabet scripts, appended as single characters
    n_script = 0
    extra_scripts = (
        # Cyrillic, both cases
        [chr(c) for c in range(0x0410, 0x0430)] + [chr(c) for c in range(0x0430, 0x0450)] +
        [chr(0x0401), chr(0x0451)] +
        # Greek, both cases
        [chr(c) for c in range(0x0391, 0x03A2)] + [chr(c) for c in range(0x03B1, 0x03CA)] +
        # common math
        list("∑∏∫√∞≈≠≤≥±×÷∂∇∈∉⊂⊃∪∩∀∃")
    )
    for ch in extra_scripts:
        if ch not in seen:
            seen.add(ch)
            tokens.append(ch)
            n_script += 1

    # ---- caller-supplied specials go LAST, which is the only place that is a true append.
    # Putting them earlier shifts every later id, and a shifted vocabulary silently
    # misinterprets every stored checkpoint.
    n_extra = 0
    for t in extra_specials:
        if t not in seen:
            seen.add(t)
            tokens.append(t)
            n_extra += 1

    # (d) CJK characters the corpus actually uses and the BPE file does not carry.
    #
    # Measured before this was added, on a 102 MB sample of data/corpus/_work/train.txt:
    #     coverage 0.9955 | 2,580 distinct unknown characters | 460,700 unknown occurrences
    # and the list below (178 characters) takes that same sample to 0.99953.
    #
    # The two characters that matter most are not the most frequent ones, which is why a
    # frequency-only list would have missed them. NAMES in mixed_corpus.py contains 眭主管
    # (眭 U+772D) and 訾老师 (訾 U+8A3E); neither is in the BPE file, so encode() returned
    #     '眭主管' -> [0, 71, 339]      '訾老师' -> [0, 585, 725]
    # TWO DIFFERENT NAMES THAT SHARE ID 0 ARE ONE IDENTICAL INPUT. That is the same failure
    # mode n36 found for uppercase ASCII: the information is gone at the encoder, before the
    # model sees it, and no amount of training separates them. In prose a missing character
    # costs one token; in the QA templates it is multiplied by every window that draws it.
    #
    # … (U+2026) is the most frequent one: 15,007 occurrences in the probe sample, an order of
    # magnitude above anything else, because it is the normal ellipsis in this corpus.
    #
    # The list is generated, not hand-written: scripts/_gen_vocab_append.py takes (1) every
    # character in the QA generator's template constants, (2) the corpus characters needed to
    # reach 99.9% coverage, (3) 100 more by frequency for headroom, (4) a fixed CJK
    # punctuation set. Private-use / unassigned / control characters are screened out -- a
    # mojibake remnant like U+E5E5 would otherwise consume an embedding row forever (it is
    # screened here, but it still appears in the corpus, so it remains the single most
    # frequent residual unknown character; see the coverage report at training start).
    #
    # APPENDED LAST, after the caller's specials, so every existing id keeps its value.
    # scripts/_check_vocab_append.py enforces that with "ids whose token changed: 0".
    CORPUS_APPEND = (
        '訾眭…愣眯怔狞捂搂狰拎蹭蝼憋抿嗖诧蓦狈嗦啧嗷娆蹙瞅嚓噼叽倏妩攥魇嘭嘀唰喳．蹿哧晌－缰瘪哒～哟呃跄踉吭萦呓漉簌咦跺偌偎睨抡呛袅讪忐忑瞟唠嘤蔫癞剜茬惬撅耷呲囔搀噎鹌觑氲汩挲氤噔婵粼伫鬓飕剐呸婠摁呗诶撵喽晸'
        '噙缈斓踱鹂馋缥绔瞠怅哐裆滟潋苒睥抠靥蹑咂咛皑偻踮啕婳咣婀镚砣捋惴悻佝鸷嘣谄颀龇＂旎掂吆盅嗑骋噤颔屉涔忖撂啵辘栀〃‛‟﹏＃＄％＆＇＊＋／＜＝＞＠［］＿｛｜｝￥'
    )
    n_corpus = 0
    for t in (CORPUS_APPEND if corpus_append else ()):
        if t not in seen:
            seen.add(t)
            tokens.append(t)
            n_corpus += 1

    stoi = {t: i for i, t in enumerate(tokens)}
    meta = {"source": path, "raw_entries": len(raw), "file_specials": file_specials,
            "single_char_added": n_single, "multi_char_skipped": n_multi,
            "task_symbols_added": n_symbols, "ascii_added": n_ascii,
            "extra_script_added": n_script, "extra_specials_added": n_extra,
            "corpus_chars_added": n_corpus,
            "final_size": len(tokens),
            "has_jian": "键" in stoi, "has_zhi": "值" in stoi,
            "has_space": " " in stoi,
            "has_upper_A": "A" in stoi, "has_cyrillic": "П" in stoi,
            "has_guang": "眭" in stoi, "has_zi": "訾" in stoi, "has_ellipsis": "…" in stoi,
            "appended_only": True}
    return tokens, stoi, meta


class OCEncoder:
    """Character-level encoder over the connected vocab, with explicit UNK accounting."""

    # Instruction markers for the QA path. They are APPENDED to the vocabulary, never
    # inserted, so every previously stored id keeps its value (the project's rule). n149
    # showed why they are needed: with a verbatim training prompt the true answer token
    # reached top-5 63% of the time but the full answer was produced 0% of the time,
    # because nothing in the input marks "now output the fact" rather than "keep writing".
    INSTRUCTION_SPECIALS = ("<ask>", "<ans>")

    def __init__(self, path=VOCAB_PATH):
        self.tokens, self.stoi, self.meta = build_char_vocab(
            path, extra_specials=self.INSTRUCTION_SPECIALS)
        self.unk = self.stoi.get("<unk>", 0)
        self._last_unk = 0

    def __len__(self):
        return len(self.tokens)

    def encode(self, text):
        ids = [self.stoi.get(ch, self.unk) for ch in text]
        self._last_unk = sum(1 for i in ids if i == self.unk)
        return ids

    def decode(self, ids):
        return "".join(self.tokens[i] for i in ids
                       if 0 <= i < len(self.tokens) and i != self.unk)

    def unk_count(self, text):
        return sum(1 for ch in text if ch not in self.stoi)

    def coverage(self, texts):
        """Fraction of characters in `texts` that are in the vocab."""
        tot = unk = 0
        for t in texts:
            tot += len(t)
            unk += self.unk_count(t)
        return {"chars": tot, "unk": unk,
                "coverage": round(1.0 - unk / tot, 4) if tot else 1.0}


if __name__ == "__main__":
    enc = OCEncoder()
    print("final vocab size:", len(enc))
    for k, v in enc.meta.items():
        print("  %-20s %s" % (k, v))
    probes = ["键 55 的值。只输出数字。", "键 1847 的值。只输出数字。",
              "计算 7 + 8。只输出数字。", "排名 2 对应哪一项。只输出数字。"]
    print("\nencoding under the connected vocab:")
    for p in probes:
        ids = enc.encode(p)
        print("  %-26s %2d tokens  UNK %d" % (p, len(ids), enc._last_unk))
    print("\ncoverage:", enc.coverage(probes))
