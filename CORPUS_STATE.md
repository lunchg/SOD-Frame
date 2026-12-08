# 语料状态（2026-12-06 07:0x）

## 已就绪

| 语料 | 路径 | 大小 | 状态 |
|---|---|---|---|
| 中文·新闻 | `data/corpus/_work/THUCNews.zip` | 1.56 GB（836,075 文件） | ✅ UTF-8 已验证 |
| 中文·小说 | `data/corpus/_work/train.txt` | 1.145 GB | ✅ UTF-8 已验证 |
| Python 代码 | `data/corpus/github_python_decoded.txt` | 120 MB / 596,804 行 | ⚠️ 缩进有 bug，agent 在修 |
| 多语言代码 | `data/corpus/generated_code_big.jsonl` | 30 条 | ⚠️ agent 在扩到 600+ |

## 词表状态

`scripts/oc_enc.py`，8,618 token，已修两轮：

| 轮次 | 修复 | 依据 |
|---|---|---|
| n36 | 加 ASCII 可打印 + 西里尔 + 希腊 + 数学符号 | 4/8 字符对坍缩到 id 0 |
| n94 | 加 `\n` `\t` `\r` | 代码行 5/18 是 UNK，缩进全丢 |

**验证过：C/C++/C#/Java/Python 五种语言字符覆盖 100%。**

## 关键的未做项

| 项 | 为什么重要 |
|---|---|
| **`lm_head` 门测试** | n31 实测 emit via model = 0.000。若结构性，预训练无意义。**这是最该先测的** |
| 语料 tokenize | 3.34 GB 中文 + 120 MB 代码都还没编码过 |
| 预训练 | 未开始。n37: 100k 步 ≈ 5.6 小时 |
| DSH 接口 | 未写。应先过 lm_head 门 |

## 数据格式决策

- **开源格式：safetensors + 模型代码**（n93）。GGUF 不行：无 KV cache、状态前向写入、K 步递推
- 代码语料的反向解码是**有损**的：字符串→`""`、数字→`0`、缩进→统一 4 空格

## 多语言语料的来源判断（n99）

搜索了 12 个候选仓库：
- **MCMD 49.89 GB** —— 唯一真多语言，超 10 GB 上限 5 倍
- CodeXGLUE 0.59 GB —— 任务格式（克隆检测/翻译对），非原始代码
- CodeParrot / The_Stack / CodeSearchNet / OpenCoder / BigCodeBench / MultiPL-E / HumanEval / MBPP / StackSmol —— **全部无可下载大文件**

**结论：10 GB 以内的多语言代码语料不存在，必须自己生成。**
