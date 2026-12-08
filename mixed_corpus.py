"""mixed_corpus.py -- a corpus source that teaches instruction-following without
throwing away the prose ability.

Where this comes from. n147 showed the split of duties failing at exactly one seam:

    OC found the right page            1.000
    the model produced the fact        0.000, in every arm

and the sample output made the reason obvious: given "...她原本是一个车模，不" followed by
"门牌号是", the model wrote "一个人，一个人都" -- it ignored the question and continued the
novel. A char-level model trained only on prose has never seen a question, so it does the
only thing it knows.

That is a training gap, not an architecture gap. Fixing it needs data where the answer
appears in the text and the model is asked to produce it, which is also precisely the shape
of the OC-first pipeline: the fact is placed in front of the model, and the model's job is
to continue from the fact rather than to recall it.

Design of the samples, chosen so they teach the right thing:

    FIELD      a short passage containing a name and a number
    ASK        a question about it
    ANSWER     the value, then a short natural continuation

Two sample shapes are mixed, because the pipeline needs both:

    WITH-FACT   field + question + answer + continuation       (the fact is in the context)
    NO-FACT     question + answer + continuation               (answer must come from pattern,
                                                                NOT from memory -- these are
                                                                kept few, and only for the
                                                                most common templates, so the
                                                                model does not learn to guess)

The ratio is 80% with-fact, 20% no-fact, and the no-fact samples use different numbers from
the with-fact ones so a model that guesses gets them wrong -- a small guard against the
model learning "just emit a 4-digit number".

------------------------------------------------------------------------------
WHY THIS FILE NO LONGER USES A STATEFUL `random.Random`

Two audits, both real:

  (1) REPRODUCIBILITY. The sampler used one `random.Random(seed)` and drew from it in call
      order, so the content of step N depended on how many samples had been drawn before it.
      A single sample that returned None (a prose read that decoded too short) made the
      training loop `continue`, which shifted every later QA window by one draw. Nothing
      detected it: the resumed run simply trained on different data than the run it claimed
      to continue, and no loss curve can show that.

  (2) VARIETY. `seed=start_step` meant step 700 of run A and step 700 of run B always got the
      SAME QA sample. The QA space is small (16 names x 6 places x 8 questions x 4 field
      phrasings), so "the same window at the same step in every run" is not a theoretical
      concern -- it is the whole space being re-used across every comparison this project
      runs.

Fix for both: every window is a pure function of (seed, step, slot, attempt). No accumulator
is read or written, so a skipped step cannot shift any other step, and --seed makes two runs
with the same hyperparameters draw different data.

    window(step, slot) = qa_rng(seed, step, slot) -> {prose | qa} -> content

There is no RNG state to checkpoint at all. The cheapest correct thing is to remove the
state, not to serialise it.

------------------------------------------------------------------------------
WHY THE QA WINDOWS NO LONGER PAD WITH THE SAME 8 SENTENCES

The QA head (field + ask + answer) is ~52-70 characters; a training window is T+1 = 129.
The old code padded the remainder by appending `rng.choice(CONT_TAIL)` from a list of EIGHT
sentences until the window was full. Measured on the old code, per window at T=128: 6.27
tail sentences, worst single sentence repeated up to 6 times -- and at 160 chars, 9.07 per
window. So of 129 tokens, roughly a third were the same eight sentences in some order.

That is not a neutral filler. It teaches the model that this particular text is extremely
frequent, it drags the reported training loss toward a value that reflects those eight
sentences rather than the task, and at qa_ratio=0.5 it accounts for about 30% of all
training tokens. A loss curve dominated by it hides whether the model can actually answer.

Fix: CONT_TAIL grows to 100 sentences, and padding continues with FRESH blocks of 100
shuffled sentences instead of redrawing one sentence at a time -- so repetition inside a
129-token window drops from ~6.3 tail sentences to ~6.7 sentences that are all DISTINCT.
"""
from __future__ import annotations

import io
import os
import random

ASK_MARK = "<ask>"
ANS_MARK = "<ans>"
# the refusal phrase. n151 measured that with no fact in the context the model emitted a
# digit 100% of the time, because every <ans> it ever saw during training was followed by a
# number. Refusal samples teach that <ans> can also be followed by "I do not know", which is
# the only defence against confident invention when retrieval misses.
REFUSE = "这个我不清楚"
# these two are appended to the vocabulary (see oc_enc.build_char_vocab's extra_specials).
# Appending never shifts an existing id, which is the project's vocabulary rule.
#
# NOTE ON THE NAMES: 眭 (U+772D) and 訾 (U+8A3E) were NOT in the vocabulary. Measured:
# encode('眭主管') -> [0, 71, 339] and encode('訾老师') -> [0, 585, 725], i.e. two different
# names arrived at the model as the same first token (<unk>). They now have their own ids
# (see CORPUS_APPEND in oc_enc.py, verified by scripts/_check_vocab_append.py). Any name
# added here in future must be checked the same way.

NAMES = ["邝先生", "郇医生", "訾老师", "嵇会计", "仝经理", "芮工程师", "贲主任", "逄老板",
         "郗教授", "隗师傅", "眭主管", "蒯律师", "酆老板", "郦会计", "靳医生", "翟老师"]
PLACES = ["城西的老棉纺厂家属院", "南门外的旧粮站宿舍", "河东的第三机械厂区",
          "北关的邮电所后院", "桥头的新华书店楼上", "西街的副食店二楼"]

# ------------------------------------------------------------------------------
# THE ASK TEMPLATES, and the two things n162/n163 measured about them.
#
# n162 changed ONE dimension at a time away from the training configuration and found:
#
#     ask   training phrasing           1.000
#     ask   words never trained, still ending in 门牌号是   1.000   (4 phrasings)
#     ask   words never trained, new final cue               1.000   (4 phrasings)
#     field training phrasing           1.000
#     field words never trained         0.000 .. 0.667  (mean 0.23)   <- THE BOTTLENECK
#
# So the audit's group B ("0.000 on a new sentence frame") was NOT caused by the question:
# with the field untouched, eight never-trained question phrasings all copied at 1.000. What
# the model needs is to recognise "a fact is being STATED here", and it only recognised the
# four FIELD wordings it was trained on.
#
# The list below therefore keeps the property that matters -- every entry ends with the cue
# "门牌号是", immediately before <ans> -- and adds phrasing variety only where n162 proved
# variety is free. The free variation is what keeps the model from needing the exact string.
ASK_TEMPLATES = [
    "请问{n}住在哪里，门牌号是",
    "{n}住哪儿来着，门牌号是",
    "查一下{n}的地址，门牌号是",
    "你记得{n}住哪吗，门牌号是",
    "{n}家的门牌号是",
    "那个{n}住哪儿，门牌号是",
    "帮我看看{n}住哪，门牌号是",
    "{n}的住址是哪里，门牌号是",
    # added by n162/n163: never trained before, measured at 1.000 with the field unchanged
    "问一下{n}住哪条街，门牌号是",
    "麻烦查{n}，门牌号是",
    "{n}家那户，门牌号是",
    "喂，{n}的，门牌号是",
]

# 100 sentences (1,043 characters), all short and in the same register as the prose the
# model already sees.
#
# Why 100 and not 30: the audit asked for "at least 30", which already takes the per-window
# repeat count from 6.27 to ~1.5. But a 129-token window that needs ~55 padding characters
# only ever samples about 2-3 sentences, so the cost of a bigger pool is zero at run time
# and it removes the risk of a small pool creating its own frequency effect across steps
# (at 30 sentences a specific sentence recurs every ~30 windows, i.e. every few steps).
# Grouped 8 per line so the list is auditable rather than a wall of text.
CONT_TAIL = [
    "他就住在那儿。", "院子不大，收拾得很整齐。", "门口总停着一辆旧自行车。",
    "那地方现在拆了一半。", "巷子很窄，两个人要侧身过。",
    "楼上是住户，楼下是铺面。", "屋里常年飘着一股煤炉味。",
    "院墙根下种着两排葱。",

    "楼梯是木头的，踩上去吱嘎响。", "窗户朝北，冬天进不来太阳。",
    "隔壁住着一对老夫妻。", "走廊尽头的灯坏了很久。",
    "门前有一道矮矮的水泥坎。", "墙面刷过一遍白灰，已经泛黄。",
    "屋里摆着一张八仙桌。", "天井里晾着刚洗的衣裳。",

    "他上个月刚从老家回来。", "这院子原来归厂里管。",
    "胡同口有个修鞋的摊子。", "早市就在两条街外。",
    "街对面是一家小卖部。", "晚上路灯亮得很晚。",
    "夏天人们都把凳子搬到外头。", "冬天炉子一直烧到半夜。",

    "水管子冻过一次，后来包了棉布。", "电表装在一进门的地方。",
    "屋檐下挂着一串红辣椒。", "窗台上摆着几盆花草。",
    "门口贴的春联还没揭。", "地是水泥的，扫得很干净。",

    "他做了一辈子手艺活。", "孩子都到外地去了。",
    "逢年过节才回来一趟。", "邻居之间来往不多。",
    "谁家做了好吃的，会送一碗过来。", "巷子里总能听见收音机的声音。",

    "他说话很慢，嗓门不高。", "遇上熟人会站住聊几句。",
    "那天他正好在家。", "下午三点多，院子里没什么人。",
    "太阳斜过来，把影子拉得很长。", "风一吹，晾着的布就晃。",

    "这楼是七十年代盖的。", "砖缝里长出了草。",
    "门框上还留着旧门牌。", "锁是后来换的。",
    "信箱锈得打不开了。", "楼道里堆着几辆旧车。",

    "他不太爱出门。", "买菜都赶最早那一趟。",
    "中午习惯睡一会儿。", "晚上听评书。",
    "雨天膝盖会疼。", "他有一把用了很多年的椅子。",

    "院子里有棵石榴树。", "秋后结了满满一树。",
    "树底下放着一只搪瓷盆。", "盆里泡着几件衣服。",
    "晾衣绳是铁丝拉的。", "上头挂着一块洗得发白的布。",

    "这条巷子两头都能出去。", "往东走两百米就是大路。",
    "路修过一次，铺了沥青。", "下雨的时候还是积水。",

    "他记得住每一家的情况。", "谁搬走了谁搬进来，他都清楚。",
    "新来的人他也能叫上名字。", "说起从前的事，他能讲上半天。",

    "煤炉子生起来要一阵子。", "烟先往上冲，再慢慢散开。",
    "水开了，壶盖一下一下地响。", "桌上摊着当天的报纸。",

    "墙角的柜子是自己打的。", "抽屉的拉手换过两回。",
    "柜门上贴着一张年画。", "画上的人已经褪色了。",

    "他每天早上扫一遍院子。", "扫完就坐在门口歇着。",
    "有人路过就点点头。", "一坐能坐到晌午。",

    "那间屋子朝阳。", "上午的光一直照到床沿。",
    "床是旧的，木头很沉。", "被子叠得方方正正。",

    "厨房在院子西边。", "灶台上扣着一口铁锅。",
    "案板边上立着菜刀。", "碗筷都码在架子上。",

    "街口的路牌换成了新的。", "旧牌子还有人认。",
    "坐车要到马路对面。", "末班车九点半。",

    "附近有个小学。", "放学的时候巷子挤得很。",
    "孩子们跑着过去。", "一会儿就散了。",

    "他把钥匙挂在门后的钉子上。", "那钉子原来是挂帽子的。",
    "帽子早就不见了。", "门上还留着一块磨亮的地方。",
]
# a second family: the fact is stated in a different frame, so the model does not learn one
# surface pattern. Same (name, number) pairing, different wording.
#
# THIS IS THE SET THAT MATTERS. n162 held everything else at the training value and changed
# only the field wording; copy fell to 0.000 / 0.000 / 0.250 / 0.667 on four never-trained
# frames (mean 0.23) while eight never-trained QUESTION phrasings scored 1.000. The model
# had learned to recognise four exact sentences, not "this is a fact".
#
# The 12 frames below are ordered so that the axes that n163 showed to be brittle are the
# ones being varied:
#
#   number position   after the name (1-6), before the name (7-12)
#   who names the fact the speaker / a register / a note / a form line (2,3,4,5,9,10,11)
#   verb             是 / 记作 / 写着 / 填的是 / 登记为 / 一栏填了
#   sentence count    one clause (1,4,6,8) vs two clauses (2,3,5,7,9,10,11,12)
#
# Every one of them still puts the number IMMEDIATELY before the <ask> marker, which is the
# property n162 found the model depends on: 52 characters of filler between the fact and the
# question cost nothing, but moving the number away from the end of the field does (n163
# measured "name-last" = 0.17, where the NAME rather than the number is adjacent).
FIELD_TEMPLATES = [
    "{n}住在{p}，门牌号是{v}。",
    "{p}住着一户人家，主人叫{n}，门牌号是{v}。",
    "说到{n}，他住在{p}，门牌号是{v}。",
    "{n}的那间房在{p}，门牌号是{v}。",
    # added by n162/n163: never trained before, and the group-B failure was exactly this
    "{n}的住处登记在{p}，门牌号记作{v}。",
    "住户名册上有{n}，地址是{p}，门牌号一栏写着{v}。",
    "{n}报的住址是{p}，门牌号填的是{v}。",
    "登记表上写着，{n}住在{p}，门牌号{v}。",
    "{p}有一户姓{n}的，门口钉着门牌号{v}。",
    "查了户籍，{n}在{p}，门牌号登记为{v}。",
    "{n}的地址一栏是{p}，门牌号{v}。",
    "问过居委会，{n}住在{p}，门牌号一栏填了{v}。",
]

# ------------------------------------------------------------------------------
# NUMBERS. This used to be one line: "%04d" % rng.randrange(1000, 9000).
#
# Measured consequence (n163, same field, same ask, same position, only the value changes):
#
#     first digit 1..8   1.000 each        digits copied 4.00
#     first digit 9      0.083             digits copied 0.33
#     2-digit answer     1.000              3-digit 0.917      4-digit 0.917
#     5-digit answer     0.000              6-digit 0.000
#
# The first is not a capacity limit, it is a coverage hole: randrange(1000, 9000) means the
# model saw first digit 1-8 roughly 1000 times each and 9 exactly ZERO times. It reproduces
# the last three characters and predicts the leading one from that prior. The second is the
# same mechanism at the level of length: the model emits four characters because every run it
# ever saw was four characters long.
#
# So the number is now a real category with five shapes, and the 4-digit shape includes the
# values below 1000 written with a leading zero (measured 1.000 -- 4 characters with a 0 in
# front is fine, the model keys on "four characters", not on "starts with 1..8").
NUM_SHAPES = (
    ("2digit", 2), ("3digit", 3), ("4digit", 4), ("4digit0", 4), ("5digit", 5),
)
NUM_SHAPE_WEIGHTS = (1, 2, 3, 1, 2)      # 4-digit values stay the most common shape


def make_number(rng):
    """one fact value, with a shape drawn from NUM_SHAPE_WEIGHTS.

    Uniform over every value of the chosen shape, NOT truncated to a 1000..8999 band: that
    band is precisely what left first-digit 9 unrepresented at n163. For the 4-digit shape
    the range is 1000..9999 so every first digit appears equally often.
    """
    shape = rng.choices([s[0] for s in NUM_SHAPES],
                        weights=NUM_SHAPE_WEIGHTS, k=1)[0]
    if shape == "2digit":
        return "%02d" % rng.randrange(10, 100)
    if shape == "3digit":
        return "%03d" % rng.randrange(100, 1000)
    if shape == "4digit":
        return "%04d" % rng.randrange(1000, 10000)
    if shape == "4digit0":
        return "%04d" % rng.randrange(0, 1000)      # leading zero, 4 characters
    return "%05d" % rng.randrange(10000, 100000)

# a fresh padding block is a shuffle of the whole pool; TAIL_BLOCK is that pool as a tuple
TAIL_BLOCK = tuple(CONT_TAIL)
# tag constants for the per-purpose RNG streams. They are fixed integers, not hash() of a
# string: Python randomises str hashes per process, which would make "deterministic by
# seed" false across runs.
_TAG_MODE, _TAG_QA, _TAG_TAIL, _TAG_PROSE = 11, 12, 13, 14

_M64 = 0xFFFFFFFFFFFFFFFF

# conservative bytes-per-character for Chinese UTF-8 (3 bytes typical, 4 for rarer planes).
# The corpus window is sized in BYTES from a CHARACTER budget, so this has to be an upper
# bound: a read shorter than requested returns None and burns an attempt.
BYTES_PER_CHAR = 3.2


def mix_key(*parts):
    """a 64-bit integer that depends only on its arguments.

    Used as an RNG seed. Deliberately not `hash((a, b, ...))`: Python randomises string
    hashing per process, so a hash-based seed is stable within a run and different across
    runs, which is exactly the property this file has to avoid.
    """
    mix = 0
    for i, p in enumerate(parts):
        mix ^= (int(p) & _M64) * ((0x9E3779B97F4A7C15 + 2 * i) & _M64)
        mix = (mix * 0x100000001B3) & _M64
        mix ^= mix >> 29
    return mix & _M64


def make_answer_sample(rng, enc, field_text, name, number, place, ask, with_fact):
    """one training window: [field] [ask] [number] [continuation]"""
    if with_fact:
        head = field_text
    else:
        head = ""
    body = "%s%s。%s" % (ask, number, rng.choice(CONT_TAIL))
    text = head + body
    ids = enc.encode(text)
    return ids


class CorpusWindow:
    """random windows from a byte range of the corpus, addressed by (seed, step, slot).

    This used to hold a torch.Generator and draw offsets from it in call order, seeded with
    `start_step` at resume. Both halves of that were wrong:

      * the generator was never saved, so `--resume` rebuilt it from a guess and the data
        order after the resume was not the data order the run would have had;
      * `seed=start_step` made "the corpus window at step N" identical in every run.

    Now the offset is a pure function of the key the caller already knows. No offset is
    stored anywhere, so there is nothing to checkpoint and nothing that a skipped sample can
    desynchronise. A read that lands badly (a partial UTF-8 sequence at the tail, a window
    that decodes short) simply makes the caller try the next `attempt`, which is a different
    key and therefore a different offset -- the other attempts keep the offsets they had.
    """

    def __init__(self, enc, path, start_mb, end_mb, chars_per_window, seed=0):
        self.enc = enc
        self.path = path
        self.start = int(start_mb * 1e6)
        self.end = int(end_mb * 1e6)
        size = os.path.getsize(path)
        self.end = min(self.end, size)
        self.nbytes = int(chars_per_window * BYTES_PER_CHAR) + 16
        self.seed = int(seed)
        self._auto = 0
        if self.end - self.start < self.nbytes * 4:
            raise ValueError("corpus range too small: %d..%d" % (self.start, self.end))
        self.span = max(1, self.end - self.start - self.nbytes)

    def _offset(self, key, attempt):
        rng = random.Random(mix_key(*(tuple(key) + (attempt, _TAG_PROSE))))
        return self.start + rng.randrange(self.span)

    def _decode_at(self, off):
        with io.open(self.path, "rb") as fh:
            fh.seek(off)
            raw = fh.read(self.nbytes)
        # BOTH ENDS can land mid-character, and cutting only the front rejects 64% of reads
        # (measured: 178/500 accepted). `errors="ignore"` drops the partial bytes at either
        # end and accepts everything; the alternative -- trimming the front and keeping a
        # 3-byte tail margin -- needs the read length and the offset range changed together
        # and is easier to get subtly wrong.
        return self.enc.encode(raw.decode("utf-8", errors="ignore"))

    def sample_block(self, n_chars, key):
        """one window for this key. Deterministic: the same key always gives the same ids.

        `attempt` only advances when the key produced an unusable window, and each attempt
        has its own key, so the failure of one sample cannot shift any other sample.
        """
        for attempt in range(16):
            ids = self._decode_at(self._offset(key, attempt))
            if len(ids) >= n_chars:
                return ids[:n_chars]
        return None

    def sample(self, n_chars):
        """draw in order -- kept for diagnostic scripts that do not track a step"""
        self._auto += 1
        return self.sample_block(n_chars, key=(self.seed, self._auto, 0))


class MixedQASource:
    """produces windows that alternate prose and question-answering text.

    The prose half comes from a caller-supplied sampler (so this class does not need to
    know about the corpus file), the QA half is generated here with a fixed vocabulary of
    names, places and templates so the format is learnable at this model size.

    Every sample is a pure function of (seed, step, slot): `sample(n_chars, step=s, slot=i)`
    always returns the same window, no matter what was sampled before it, in this process or
    another. Callers that do not pass a step get an internal counter, which keeps the old
    "draw in order" behaviour for one-off diagnostic scripts.
    """

    def __init__(self, enc, prose_sampler, qa_ratio=0.5, no_fact_ratio=0.05, seed=0):
        self.enc = enc
        self.prose = prose_sampler
        self.qa_ratio = float(qa_ratio)
        # NO-FACT samples teach "emit a plausible number", which is the opposite of what
        # the pipeline needs. They are kept only so the model does not collapse when a
        # question arrives without its fact; 20% was enough to teach guessing, so 5%.
        self.no_fact_ratio = float(no_fact_ratio)
        # decoupled from the step, so run A and run B at the same step see different data.
        # The old code passed seed=start_step, which made "same step" mean "same window".
        self.seed = int(seed)
        self._auto_step = 0
        # counters, so the mix can be verified from real training rather than assumed
        self.n_windows = 0
        self.n_qa = 0
        self.n_qa_nofact = 0

    # ---------------------------------------------------------------- rng
    def _rng(self, step, slot, tag, attempt=0):
        """a Random that depends only on (seed, step, slot, tag, attempt).

        Multipliers are 64-bit odd constants; the mask keeps this inside Python's int
        domain so the value is identical on every machine and every process. Deliberately
        NOT `hash((seed, step, ...))`: str/bytes hashing is randomised per process.
        """
        return random.Random(mix_key(self.seed, step, slot, tag, attempt))

    def _tail(self, rng, need_chars, exclude=()):
        """fresh sentences from a shuffled block, never the same sentence twice in a row.

        Why a shuffle rather than `rng.choice` per sentence: the pool has 100 entries and a
        window needs ~2-3 of them, so with choice a window can repeat one sentence; with a
        shuffled block that is impossible until the block is exhausted, which takes many
        windows. This is the measured fix for "6.27 tails per window, worst repeated 6x".

        `exclude` carries the sentences already placed in this window (the QA head draws one
        itself); the first QA windows measured a worst-repeat of 2 until this was added.
        """
        out, used, block = [], 0, None
        excl = set(exclude)
        while used < need_chars:
            if block is None or not block:
                block = list(TAIL_BLOCK)
                rng.shuffle(block)
            s = block.pop()
            if s in excl:
                continue
            out.append(s)
            used += len(s)
        return "".join(out)

    # ---------------------------------------------------------------- qa
    def _qa_window(self, n_chars, step, slot):
        """one QA window; fresh padding, so nothing repeats inside it"""
        rng = self._rng(step, slot, _TAG_QA)
        name = rng.choice(NAMES)
        place = rng.choice(PLACES)
        ask = rng.choice(ASK_TEMPLATES).format(n=name)
        r = rng.random()
        if r < self.no_fact_ratio:
            # NO FACT: the right behaviour is to say so, not to invent a number. n151
            # measured that without these samples the model emitted a digit 100% of the
            # time when no fact was present -- the seed of hallucination.
            window = (ASK_MARK + ask + ANS_MARK + REFUSE + "。")
            ids = self.enc.encode(window)
            short = n_chars - len(ids)
            if short > 0:
                ids = ids + self.enc.encode(self._tail(self._rng(step, slot, _TAG_TAIL),
                                                       short, exclude=(REFUSE,)))
            return ids[:n_chars], False

        number = make_number(rng)
        # the fact is stated, then asked, then answered, then continued. n145 measured that
        # 32 characters of unrelated text between a fact and its use destroys the ability
        # entirely, so the fact sits immediately before the question.
        #
        # n149 measured why that alone is not enough: with a verbatim prompt the true answer
        # token reached top-5 63% of the time but the whole 4-digit answer was produced 0%
        # of the time. The model half-recognised the shape and reverted to prose, because
        # nothing marked where the question ended. ASK_MARK/ANS_MARK are that marker.
        #
        # n162/n163 measured the remaining two gaps and this is where they are closed:
        #   (1) the FIELD wording was the only thing whose variety the model could not
        #       absorb (4/4 unseen field frames scored 0.00..0.67, while 8/8 unseen ASK
        #       phrasings scored 1.000). FIELD_TEMPLATES grew from 4 to 12.
        #   (2) the NUMBER was one shape in one band, which left first-digit 9 and every
        #       length other than 4 unrepresented. make_number() draws 2..5 characters with
        #       the full value range of each.
        field = rng.choice(FIELD_TEMPLATES).format(n=name, p=place, v=number)
        head = field + ASK_MARK + ask + ANS_MARK + number + "。"
        first_tail = rng.choice(TAIL_BLOCK)
        ids = self.enc.encode(head + first_tail)
        short = n_chars - len(ids)
        if short > 0:
            ids = ids + self.enc.encode(
                self._tail(self._rng(step, slot, _TAG_TAIL), short, exclude=(first_tail,)))
        return ids[:n_chars], True

    # ---------------------------------------------------------------- public
    def sample(self, n_chars, step=None, slot=0):
        """one window. `step` makes the content reproducible; omit it to draw in order.

        #6: this used to be a second implementation that consumed self.rng differently from
        sample_tagged(), so a self-check that used sample_tagged() was measuring a data
        stream the trainer never saw. There is now one implementation.
        """
        ids, _ = self.sample_tagged(n_chars, step=step, slot=slot)
        return ids

    def sample_tagged(self, n_chars, step=None, slot=0):
        """same as sample() but reports whether the window carries its fact -- needed to
        verify the mix, not to train"""
        if step is None:
            self._auto_step += 1
            step = self._auto_step
        # the prose/QA decision gets its own stream, so it is drawn exactly once per window
        # whether the window turns out to be QA or prose. One stream per purpose means a
        # change in one branch cannot shift the other.
        mode_rng = self._rng(step, slot, _TAG_MODE)
        self.n_windows += 1
        if mode_rng.random() < self.qa_ratio:
            ids, with_fact = self._qa_window(n_chars, step, slot)
            self.n_qa += 1
            if not with_fact:
                self.n_qa_nofact += 1
            return ids, with_fact
        return self._prose(n_chars, step, slot), False

    def _prose(self, n_chars, step, slot):
        """delegate to the prose sampler, forwarding the (step, slot) key when it accepts
        one so the prose half is reproducible by the same rule"""
        if hasattr(self.prose, "sample_block"):
            return self.prose.sample_block(n_chars, key=(self.seed, int(step), int(slot)))
        return self.prose.sample(n_chars)

    def mix_report(self):
        """what the mix actually was, counted over the windows really produced"""
        return {"windows": self.n_windows, "qa": self.n_qa,
                "qa_ratio_actual": round(self.n_qa / self.n_windows, 4)
                if self.n_windows else None,
                "qa_nofact": self.n_qa_nofact}


# ---------------------------------------------------------------- self-test
if __name__ == "__main__":
    import re
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
    import collections
    import oc_enc

    enc = oc_enc.OCEncoder()

    class FakeProse:
        def sample(self, n):
            return enc.encode("他抬起头，看着远处的山影。" * 40)[:n]

    src = MixedQASource(enc, FakeProse(), qa_ratio=1.0, seed=0)
    print("=" * 78)
    for i in range(8):
        ids, with_fact = src.sample_tagged(110, step=i + 1, slot=0)
        print(("[FACT] " if with_fact else "[none] ") + repr(enc.decode(ids)[:78]))
    print("=" * 78)

    # the properties that must hold for the data to teach the right thing:
    #   1  a with-fact window contains the value TWICE (stated, then answered)
    #   2  no-fact windows contain the refusal and NO digit run
    #   3  every number shape in NUM_SHAPES actually occurs
    #   4  the first digit is uniform over 1..9 for 4-digit values -- the n163 hole
    #   5  every FIELD_TEMPLATE and every ASK_TEMPLATE actually occurs
    #   6  same (seed, step, slot) -> same window; different seed/step -> different
    #   7  no tail sentence repeats inside a window
    DIGITS = re.compile(r"\d{2,6}")

    def template_regex(t):
        """a template -> a regex that matches ONLY the string it formats to.

        The first version of this check looked for a 6-character substring of the template in
        the decoded window, which is a heuristic and reported 3/12 when all 12 were in fact
        being produced. Each {n}/{p}/{v} slot becomes a lazy wildcard, the literal text around
        it is escaped, and the pattern is anchored, so a match means "this template produced
        exactly this text".
        """
        parts = re.split(r"(\{[npv]\})", t)
        return re.compile("^" + "".join(
            "[^，。<]{1,40}" if p in ("{n}", "{p}", "{v}") else re.escape(p)
            for p in parts if p) + "$")

    FIELD_RX = [(t, template_regex(t)) for t in FIELD_TEMPLATES]
    ASK_RX = [(t, template_regex(t)) for t in ASK_TEMPLATES]

    twice = failed_fact = refuse_ok = 0
    n_fact = n_nofact = 0
    fail_examples = []
    shape_hist = collections.Counter()
    lead_hist = collections.Counter()
    field_hist = collections.Counter()
    ask_hist = collections.Counter()
    N = 600
    for step in range(1, N + 1):
        ids, with_fact = src.sample_tagged(200, step=step, slot=0)
        txt = enc.decode(ids)
        runs = DIGITS.findall(txt)
        if with_fact:
            n_fact += 1
            if len(runs) >= 2 and runs[0] == runs[1]:
                twice += 1
                v = runs[0]
                shape_hist[len(v)] += 1
                if len(v) == 4 and v[0] != "0":
                    lead_hist[v[0]] += 1
            else:
                failed_fact += 1
                if len(fail_examples) < 3:
                    fail_examples.append(txt)
            field_txt, _, rest = txt.partition("<ask>")
            ask_txt = rest.partition("<ans>")[0]
            for t, rx in FIELD_RX:
                if rx.match(field_txt):
                    field_hist[t] += 1
            for t, rx in ASK_RX:
                if rx.match(ask_txt):
                    ask_hist[t] += 1
        else:
            n_nofact += 1
            if REFUSE in txt and not runs:
                refuse_ok += 1
    total = n_fact + n_nofact
    print("with-fact %d | no-fact %d  (no-fact ratio %.3f, wanted %.2f)"
          % (n_fact, n_nofact, n_nofact / max(1, total), src.no_fact_ratio))
    print("with-fact windows where the value appears twice (stated, then answered): %d/%d"
          % (twice, n_fact))
    print("no-fact windows that refuse and contain NO digit run: %d/%d"
          % (refuse_ok, n_nofact))
    print("with-fact windows where the fact was missing or cut off: %d" % failed_fact)
    print("number shapes seen: %s"
          % dict(sorted(shape_hist.items())))
    print("first digit of 4-digit values, 1..9: %s"
          % ["%s:%d" % (d, lead_hist[d]) for d in "123456789"])
    print("field templates that occurred: %d/%d%s"
          % (len(field_hist), len(FIELD_TEMPLATES),
             "" if len(field_hist) == len(FIELD_TEMPLATES) else
             "  missed: %s" % [t for t in FIELD_TEMPLATES if t not in field_hist]))
    print("ask templates that occurred:   %d/%d%s"
          % (len(ask_hist), len(ASK_TEMPLATES),
             "" if len(ask_hist) == len(ASK_TEMPLATES) else
             "  missed: %s" % [t for t in ASK_TEMPLATES if t not in ask_hist]))

    # reproducibility: same key -> same window; different seed -> different window
    a = src.sample(160, step=42, slot=3)
    b = src.sample(160, step=42, slot=3)
    other_seed = MixedQASource(enc, FakeProse(), qa_ratio=1.0, seed=1)
    c = other_seed.sample(160, step=42, slot=3)
    d = src.sample(160, step=43, slot=3)
    print("same (seed,step,slot) identical: %s" % (a == b))
    print("seed 0 vs seed 1 differ at step 42: %s" % (a != c))
    print("step 42 vs step 43 differ: %s" % (a != d))

    # repetition: how often does any single tail sentence appear in one window?
    reps = []
    for step in range(1, 401):
        txt = enc.decode(src.sample(129, step=step, slot=0))
        c2 = collections.Counter()
        for s in CONT_TAIL:
            n = txt.count(s)
            if n:
                c2[s] = n
        reps.append(max(c2.values()) if c2 else 0)
    print("worst tail-sentence repeat per window at n_chars=129: mean %.2f max %d"
          % (sum(reps) / len(reps), max(reps)))

    for t in fail_examples:
        print("   BAD: %r" % t[:100])

    checks = {
        "every with-fact window carries its value twice": twice == n_fact,
        "no window lost its fact": failed_fact == 0,
        "refusals carry no number": n_nofact == 0 or refuse_ok == n_nofact,
        "all 5 number shapes occur": set(shape_hist) >= {2, 3, 4, 5},
        "every first digit 1..9 occurs": all(lead_hist[d] > 0 for d in "123456789"),
        "all field templates occur": len(field_hist) == len(FIELD_TEMPLATES),
        "all ask templates occur": len(ask_hist) == len(ASK_TEMPLATES),
        "reproducible per (seed,step,slot)": a == b,
        "seed changes the data": a != c,
        "step changes the data": a != d,
        "no tail sentence repeats": max(reps) <= 1,
    }
    print("\n== checks ==")
    for k, v in checks.items():
        print("   %-46s %s" % (k, "OK" if v else "FAIL"))
    print("-> %s" % ("PASS: facts copyable at every shape, refusals empty, templates and "
                    "digit values all covered, windows reproducible and fresh"
                    if all(checks.values()) else "FAIL: the mix does not teach the right thing"))
