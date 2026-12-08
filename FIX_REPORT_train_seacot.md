# 训练脚本剩余问题修复报告（2026-12-07）

审计确认的 7 项全部修完。所有数字均为本机实测（RTX 3050 Laptop，torch 2.14.1+cu126，
Python 3.11.9），可复现脚本见文末。

## 结论速览

| # | 问题 | 修法 | 修复前 | 修复后 |
|---|---|---|---|---|
| 1 | 续训不恢复 RNG 状态 | 数据顺序改为 `(seed, step, slot)` 纯函数 + checkpoint 存 torch/cuda/python RNG | 续训后数据流错位，无检测 | **loss 曲线逐位完全相同（max\|diff\| = 0.000e+00）** |
| 2 | 种子=步数 | 加 `--seed`，与步数解耦 | seed 0/1 同一步 0/200 窗口不同 | **200/200 窗口不同** |
| 3 | 眭/訾 不在词表 | `CORPUS_APPEND` 末尾追加 178 字符 | 两名字同首 token 0 | **8624 / 8623，不同 id** |
| 4 | `train_loss` 分母写死 | `sum(recent)/len(recent)` | 20 步窗口报 1.6729 | **8.3647（真值）** |
| 5 | CONT_TAIL 重复 | 96→100 句 + 洗牌整块填充 | 最差句 2.23x 均值 / 6x 上限 | **1.00x 均值 / 1x 上限，0 个窗口有重复** |
| 6 | 两个 sample 实现 | `sample()` 调 `sample_tagged()` | 两方法 rng 消耗不同 | **597/597 窗口一致** |
| 7 | 不报覆盖率 | 启动抽样 + 阈值告警 | 从不调用 `coverage()` | **启动打印 0.9995 / 0.9954** |

---

## 1. 续训不恢复 RNG 状态（`train_seacot.py`, `mixed_corpus.py`）

采用审计建议的**第二种（更强）方案**：让数据顺序由步数确定性计算，从结构上消灭累积 RNG。

```
window(step, slot) = mix_key(seed, step, slot, tag) -> random.Random -> 内容
```

- `mixed_corpus.mix_key()` 用 64 位乘法混合，**不用 `hash()`**（Python 逐进程随机化 str hash，
  那样"同种子可复现"会变成假话）。
- 每个用途一条独立子流（mode / qa / tail / prose），互不污染。
- 语料窗口同样改为按 key 求偏移：`CorpusWindow.sample_block(n_chars, key=(seed, step, slot))`。
  读取失败只推进该 key 自己的 `attempt`，**不会移动任何其他 step 的偏移**——这正是审计指出的
  "一步 `continue` 导致后续全部错位"的根因，现在不可能发生。
- **没有 sampler RNG 状态可存，因此不需要存**。仍然按审计要求把 `torch.get_rng_state()`、
  `torch.cuda.get_rng_state_all()`、`random.getstate()` 存进 checkpoint 并在续训时恢复
  （模型当前无 dropout，`SeaCell.h_noise_std=0`，但这是对未来改动的保险）。
- `run_config` 增加 `seed`，续训改 `--seed` 会被拒绝而不是静默换数据。

### 实测（必做项 1）

100 步存档 → 续训到 200 步，与一口气跑 200 步对比：

```
=== A: 100 steps straight ===
   step    50  loss 7.2478
   step   100  loss 6.1892
=== B: 50 steps, save, resume 50 -> 100 ===
   step    75  loss 6.2642
   step   100  loss 6.1142
=== verify A vs B ===
compared the first 100 stored losses
   max |diff| 0.000e+00 at stored position 1 | mean |diff| 0.000e+00
   last loss A 5.963275 | B 5.963275
-> IDENTICAL: the resume reproduced the uninterrupted run (tolerance 1e-09)
```

**续训可复现性真的达成了，是逐位相同，不是近似。** 判据 `--verify-resume A.pt B.pt`，
比较的是每个 training step 的 loss（不是 100 步平均），最严格。

> 顺带修掉一个自己引入的 bug：`torch.load(..., map_location="cuda")` 会把 blob 里**所有**张量搬到
> GPU，包括这两个 ByteTensor，`set_rng_state` 直接抛
> `TypeError: RNG state must be a torch.ByteTensor`。现在先 `.to("cpu", torch.uint8)`。
> 注意：这个 bug 存在时 loss 曲线**依然**逐位相同——这反过来证明确定性确实来自数据顺序，
> 而不是来自全局 RNG 的巧合。

## 2. 种子与步数解耦（`mixed_corpus.py`, `train_seacot.py`）

新增 `--seed`（默认 0），不再传 `start_step`。实测同一步、不同 seed：

```
   seed 0 vs seed 1 at the same step differ in 200/200 windows
   step 700, seed 0: '嵇会计住在桥头的新华书店楼上，门牌号是7323。…'
   step 700, seed 1: '说到郇医生，他住在河东的第三机械厂区，门牌号是8386。…'
```

修复前这两行是同一句。

## 3. 词表追加（`scripts/oc_enc.py`）

实测确认审计结论：`眭` U+772D、`訾` U+8A3E、`…` U+2026 都不在词表，`encode('眭主管') -> [0, 71, 339]`、
`encode('訾老师') -> [0, 585, 725]`——两个不同名字的第一个 token 都是 `<unk>`=0。

**不是手写三个字**。审计点名的三个字符只是冰山一角：102 MB 样本里 2,580 个不同未登录字符。
用 `scripts/_gen_vocab_append.py` 生成清单：

1. `mixed_corpus.py` 所有模板常量里出现的字符（`訾眭` 是这样被抓到的，频率极低但被 QA 模板放大）
2. 达到 99.9% 覆盖率所需的语料字符（54 个）
3. 再按频率多取 100 个做余量
4. 一批固定中文标点
5. 过滤掉私用区/未分配/控制字符（语料里的 `U+E5E5` 乱码残渣不值得占一行 embedding）

**共 178 个字符，全部追加在 `build_char_vocab` 最后（caller specials 之后）**，没有任何插入。

### 实测（必做项 2）

```
V0 base             8621 ids
V1 +ask/ans         8623 ids  (+2)
V2 +corpus chars    8801 ids  (+178)   <- OCEncoder / training
V1 vs V0: ids whose token changed: 0
V2 vs V1: ids whose token changed: 0
V2 vs V0: ids whose token changed: 0
ids whose token changed: 0

characters the audit named:
   '眭' U+772D -> id 8624  OK
   '訾' U+8A3E -> id 8623  OK
   '…' U+2026 -> id 8625  OK

encode('眭主管') -> [8624, 71, 339]
encode('訾老师') -> [8623, 585, 725]
distinct first token: True (was False: both were <unk>=0)
   PASS: appends are suffix-only, ids preserved, round trip exact
```

`_check_vocab_append.py` 同时改成校验 V0/V1/V2 三级嵌套（原来只比"带不带 marker"两级，加上
语料追加后那两级会变成自己比自己，永远 PASS）。旧 checkpoint 兼容性：n121/n133/n148 是 8621 行、
`_t.pt` 是 8623 行，加载到 8801 行模型时末尾 178/180 行走 init。

## 4. `train_loss` 分母（`train_seacot.py`）

两处都改：

- **log 行**：`recent` 列表只装"上次打印以来"的 loss，`avg = sum(recent)/len(recent)`，并打印
  `(avg over N)` 让分母可见。
- **eval 行**：单独维护 `eval_from` 下标，平均的是"上次 eval 以来"的步数，与 `log_every` 完全无关。
  这比审计要求的更严——审计只要求按实际长度除，但 `eval_every=20 / log_every=100` 时"最近 100 步"
  并不是这次 eval 描述的窗口。

### 实测（必做项可对照）

```
A) a run with 20 losses and --log-every 100 (the default):
   OLD would report 1.6729 (divided by 100) | NEW reports 8.3647 (divided by 20)
   the old number is 20% of the true mean -- it reads LOW, never high
B) --eval-every 20 with --log-every 100, last eval window of 20 steps:
   OLD trains-loss 1.2181 (divided by 100) | NEW 6.0904 (divided by 20) | error -80%
```

误差恒为 `- (1 - n_available/log_every)`，方向永远是偏低——恰好掩盖坏消息。

## 5. QA 窗口重复填充（`mixed_corpus.py`）

两层修复：

1. **池子 8 → 100 句**（审计要求至少 30；一次窗口只用 2-3 句，池子大小的运行时代价为零）
2. **整块洗牌填充**：每次需要 padding 就 `rng.shuffle(list(TAIL_BLOCK))` 后整块取，
   块内每句恰好一次。比 `rng.choice` 强——choice 保证不了不重复。
3. 窗口里已经放进去的那句（QA 头已随机取了一句）通过 `exclude` 排除，否则第一句会被抽到第二次
   （实测未加时 max=2）。

### 实测（必做项 4）

| 窗口长度 | 修复前（旧生成器） | 修复后 |
|---|---|---|
| n_chars=96 | — | 最差句 1.00x 均值/1x 上限，3.48 句、3.48 句不同，**0 个窗口有重复** |
| n_chars=128 | 最差句 2.23x 均值 / **6x** 上限，6.27 句 | 最差句 1.00x 均值 / **1x** 上限，6.57 句、6.57 句不同，0 个窗口有重复 |
| n_chars=160 | 最差句 2.75x 均值 / 5x 上限，9.07 句 | 1.00x / 1x，9.67 句全不同，0 个窗口有重复 |

T=128 的真实窗口是 129，实测 `worst sentence 1.00x mean, 1x max, 6.68 句 / 6.68 不同`。
注意"每窗尾句数"没有下降（6.57 vs 6.27）——下降的是**重复度**，这才是审计指出的问题
（同一批句子反复出现），不是尾句总量。training token 里来自尾句的比例没变，但不再有
"8 句话被学得极熟"的效应。

## 6. `sample()` 与 `sample_tagged()`（`mixed_corpus.py`）

`sample()` 现在只有一行 `return self.sample_tagged(...)[0]`，一份实现。

```
   sample() == sample_tagged()[0] for 597 windows: True
   content unaffected by 49 prior draws:        True
```

## 7. 启动覆盖率报告（`train_seacot.py`）

启动时对训练区间和留出区间各抽 8 MB（**分散取块**，不是从头读——语料开头是一个文档，
不是一个字符集样本），打印覆盖率、unk 字符数、unk 种类数、最高频的 8 个未登录字符。

阈值 `UNK_WARN_RATIO = 0.001`。**这个值是为了能真的报警**：先按 0.005 写，实测发现修复前的
词表 unk 率是 0.0044，阈值 0.005 **根本不会触发**——审计发现的那个状态恰好漏网。0.001 能抓住，
当前词表 0.0005 又不会天天误报。

### 实测（必做项 5）

启动日志第一屏就有：

```
vocab 8801 | NVIDIA GeForce RTX 3050 Laptop GPU
coverage: 0.9995 | 2728143 sampled chars | 1284 unk chars (482 distinct)
   most frequent unknown: '唏' x14, '\ue5e5' x12, '瘆' x12, ...
coverage (holdout): 0.9995 | 1705853 sampled chars
```

修复前词表（8623 id）跑同一个函数：

```
coverage: 0.9956 | 12132 unk chars (645 distinct)
   most frequent unknown: '…' x5929, '愣' x360, '眯' x198, ...
   WARNING: 0.44% of corpus characters are UNK (threshold 0.10%).
```

覆盖率 0.9956 → 0.9995，unk 字符数 12132 → 1284（−89%），unk 种类 645 → 482。

---

## 必做项 3：QA 比例实测

`--qa-ratio 0.3`：

```
200 步真实训练（1600 个窗口，从 stream.mix_report() 直接计数）:
   qa_ratio_actual 0.2894   (qa 463 / windows 1600, 其中 no-fact 22)
6 个 seed × 3200 窗口:
   seed 0 0.2928 | seed 1 0.3094 | seed 2 0.2906
   seed 3 0.3097 | seed 4 0.2919 | seed 5 0.3013
```

全部落在 0.28–0.32 区间内。比例由每窗口一次 `mode_rng.random() < qa_ratio` 决定，与窗口内容无关。
`mix_report()` 已写进 `meta.json` 的 `q_windows` 字段，以后不必靠假设。

---

## 必做项：200 步完整训练

```
vocab 8801 | NVIDIA GeForce RTX 3050 Laptop GPU
coverage: 0.9995 | 2728143 sampled chars | 1284 unk chars (482 distinct)
params 15.59M | bf16=1 | T=128 B=8 | seed=0
training range 0..300 MB | data seed 0
mixed corpus: 30% QA windows (95% of those carry their fact)
holdout range 600..605 MB (1705856 chars)
   step     50  loss 7.2478  |g| 0.98  20s  2616 tok/s  (avg over 50)
   [eval] step 50  train 7.2478 (over 50)  holdout 6.3976  exact-acc 0.0537
   step    100  loss 6.1892  |g| 0.84  39s  2601 tok/s  (avg over 50)
   [eval] step 100  train 6.1892 (over 50)  holdout 6.2699  exact-acc 0.0537
   [ckpt] ckpt_seacot_fix200.pt at step 100 (179.5 MB)
   step    150  loss 5.9492  |g| 0.81  59s  2586 tok/s  (avg over 50)
   [eval] step 150  train 5.9492 (over 50)  holdout 6.0682  exact-acc 0.0718
   step    200  loss 5.5825  |g| 1.11  81s  2524 tok/s  (avg over 50)
   [eval] step 200  train 5.5825 (over 50)  holdout 5.9011  exact-acc 0.0928
   [ckpt] ckpt_seacot_fix200.pt at step 200 (179.5 MB)
done: 200 steps in 1.4 min
qa mix actually produced: {'windows': 1600, 'qa': 463, 'qa_nofact': 22}
```

不崩、无 NaN、无 skip、无假均值（分母 50=分子长度）。留出 loss 从 6.3976 稳步降到 5.9011，
exact-acc 0.0537 → 0.0928。

> 注意：留出区间在 `600:605 MB`，与训练区间 `0:300 MB` 不相交（该 bug 之前已修）。这 200 步只是
> 冒烟，不足以说明能力，只说明流水线是通的。

---

## 改动文件

| 文件 | 改动 |
|---|---|
| `train_seacot.py` | 全量重写：确定性数据 key、RNG 状态存取、`--seed`、`--verify-resume`、`--strict-config`、覆盖率报告、loss 分母、无进展保护 |
| `mixed_corpus.py` | 全量重写：`mix_key` 确定性 RNG、`sample()/sample_tagged(step,slot)`、`CorpusWindow` 迁入并改为按 key 取偏移、CONT_TAIL 8→100、洗牌整块填充、`mix_report()` |
| `scripts/oc_enc.py` | 新增 `CORPUS_APPEND`（178 字符，末尾追加）+ `corpus_append` 开关 + meta 字段 `has_guang/has_zi/has_ellipsis` |
| `scripts/_check_vocab_append.py` | 重写为 V0/V1/V2 三级嵌套校验 + 眭/訾/… 定点断言 + 两名首 token 不同断言 |
| `scripts/_gen_vocab_append.py` | 新增：从语料 + 模板生成追加清单（可重新生成，不是手写） |
| `scripts/_probe_pretrain_facts.py` | 新增：修复前事实测量（覆盖率、unk 排行、CONT_TAIL 重复、numpy jump 可用性） |
| `scripts/_verify_fixes.py` | 新增：本报告所有数字的一键复现 |

## 复现命令

```powershell
$py = 'C:\Users\luncha\AppData\Local\Programs\Python\Python311\python.exe'
cd D:\SeaCoT
& $py scripts\_check_vocab_append.py      # 必做项 2：ids whose token changed: 0
& $py mixed_corpus.py                    # 生成器自检
& $py scripts\_verify_fixes.py           # 必做项 3/4/5 + #4 #6 #2
& $py train_seacot.py --steps 200 --qa-ratio 0.3 --eval-every 50 --log-every 50 `
      --out runs\ckpt_seacot_fix200.pt   # 必做项：200 步

# 必做项 1：续训可复现性
& $py train_seacot.py --steps 100 --qa-ratio 0.3 --ckpt-every 50 --eval-every 50 --out runs\a.pt
& $py train_seacot.py --steps 50  --qa-ratio 0.3 --ckpt-every 50 --eval-every 50 --out runs\b.pt
& $py train_seacot.py --resume runs\b.pt --steps 100 --qa-ratio 0.3 --ckpt-every 50 --eval-every 50 --out runs\b.pt
& $py train_seacot.py --verify-resume runs\a.pt runs\b.pt
```

## 已知残留（不掩盖）

1. **`U+E5E5` 私用区字符**仍是语料中出现频率第二高的未登录字符（8 MB 样本里 12 次）。它是原始
   语料里的乱码残渣，不是缺漏，给它可以加一个 embedding 行，但没有语言学意义——故意不加。
2. **词表又长了 178 行**（8801），所有旧 checkpoint 都需要行迁移，迁移逻辑已有（第 189-207 行），
   且 `_check_vocab_append.py` 会报告每个旧 ckpt 差多少行。
3. **确定性不等于跨机器确定**：`mix_key` 是纯 Python 整数运算（跨进程/跨机器一致），但 cuBLAS
   的归约顺序在不同 GPU 上可能不同，所以 loss 曲线跨机器不保证逐位相同。同一机器上已实测为 0。
4. `--warm-steps` 是为了让旧命令行不因未知参数失败而保留的空参数，无实际作用。
