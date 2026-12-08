# SeaCoT 状态总览

> 2026-12-07 · 本文件是**索引**，具体数字见各自的 FINDINGS

## 1 · 我们到底有什么

| 项 | 值 |
|---|---|
| 模型 | `SODModel`，15,519,594 参数（15.5M） |
| 词表 | 字符级 8801（原 8623，追加 178 个语料字符） |
| 结构 | d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3 |
| 状态 | 每 block `[4,64,64]` × 6 block = 98,304 float = **384 KB** |
| 语料 | **0.70B token**（699,164,838 实测）· 中文小说 390.6M / 代码 248.3M / wiki 60.3M |
| 硬件 | RTX 3050 4096 MiB · i7-12650H · RAM 31.7 GB |
| 全量训练峰值 | **1701 MB**（T=128 B=8，bf16） |

## 2 · 已确认为真（有实测）

| 结论 | 数字 | 出处 |
|---|---|---|
| 1M token 流进 384 KB 状态 | 217.7 s | n107–n134 |
| 分页无损 | `max\|diff\| = 0.0`，0.336 ms 页入 | n114 / n157 |
| 分页存储的对抗检查 | 5 项全过（含 stale cache 已修） | n157 |
| 压缩：7-bit 码本 | COPY 1.000，**32.3% 字节** | measure-fix |
| 压缩：zlib 无损 | COPY 1.000 | measure-fix |
| 压缩：query-aware 截断 | COPY 1.000，36% 字节 | n155 |
| 专家门限有判别力 | +0.02/+0.04 拒绝，+0.10 保留 | n159 |
| 专家在未见项泛化 | 0.247 → 0.415（+0.168） | n159 |
| 续训逐位可复现 | `max\|diff\| = 0.000e+00` | fix-train |
| 任务向量近似正交 | 加权 -0.075（待 n164 复测） | n163/n164 |
| 主机→显存带宽 | **12.2 GB/s** | n162 |
| 专家换入成本 | 128 MB → 10.3 ms（8.5 s 请求的 0.12%） | n162 |
| 无依据时拒答 | 0.861–1.000 | n151 / n160 |

## 3 · 已确认为假（有实测）

| 结论 | 数字 | 出处 |
|---|---|---|
| **推理能力** | **全 0/20，各类任务** | n160 / n161 |
| **指令通道泛化** | 训练句式 1.000，**新句式 0.000** | n151 |
| **状态承载可寻址内容** | 多组独立测量 → 无 | n120/n121/n131/n135/n153 |
| 状态替代 token | COPY 0.000（但 n158 CONTROL DEAD，存疑） | n153 / n158 |

## 4 · 最关键的一条：模型在做什么

**n160 提供决定性证据**（逐位分析）：

```
want 9796  →  got 4796。院
want 9533  →  got 4533。院
逐位准确率：0.00 / 1.00 / 1.00 / 1.00
```

**后三位全对，首位退化成常量 `4`。**

**它不是在读数字，是在按模板的字面形状续写。**

最简对照：

```
R1 「请问{n}住在哪里，门牌号是」→ 1.000
E5 「门牌号是多少」            → 0.000
   事实同样紧邻 <ans>
```

**唯一差别是问法。**

## 5 · 架构方向（用户提出）

```
第1层  底座（预训练对话+代码能力）  冻结，永不更新
   ↑
第2层  可增长参数（专家精炼而来）  存硬盘，稀疏调入  ← 分享的单位
   ↑
专家层  从上下文知识训练          按需激活
```

**三条支撑证据**：
1. **正交性**：n163 加权 -0.075（需 n164 复测修正 tied 权重后）
2. **换入可行**：12.2 GB/s，128 MB 专家 10.3 ms
3. **底座冻结 → 无模型崩溃风险**：没有移动 teacher 的递归

## 6 · 推理原语方案（用户提出，待实现）

```
分解 → 检索 → 类比 → 约束满足 → 验证
```

**统一接口**：`(问题, 状态) → (结果, 新状态)`

**路由三阶段**：链式 → 条件链 → 搜索

**文献对应**：
- [13 个通用原语](https://zenodo.org/records/18500585/files/universal-primitives-arxiv-v2.1.pdf?download=1#1#2#1)
- [Neural Module Networks](https://www.cse.iitd.ac.in/~mausam/courses/col873/spring2020/slides/13-nmn.pdf#1#3#1) — 模块 + layout predictor
- [Recursive Routing Networks](https://nlp.stanford.edu/pubs/cases2019recursiverouting.pdf#1#1#1) — 联合优化 router 和模块
- [Agent Distillation](https://dl.acm.org/doi/10.52202/085713-3553#1) — 纯 CoT 在精确计算上失败
- [X-Router](https://aclanthology.org/2026.findings-acl.994.pdf#1#6#1) — 证据需求 ≠ 推理深度

**一个反证必须面对**：[El Haddad 对照实验](https://aclanthology.org/people/kevin-el-haddad/) 发现**匹配 FLOPs 时 IFT 在 Pareto 前沿**，而推理轨迹长 5–20 倍。

## 7 · 分享第 2 层的安全风险（有实证）

[TrojanMerge](https://github.com/seahop/ai-threat-atlas/blob/main/docs/techniques/trojanmerge-model-merging-safety-bypass.md#1)：

> 攻击者嵌入 ΔUᵢ，满足三个约束：
> 1. 余弦相似度约束 → 安全分数与基线**无法区分**
> 2. **Frobenius 正交性** → 保持通用能力
> 3. **Σ ΔUᵢ = n × 预计算攻击向量**
> 任何标准合并算法（Task Arithmetic/DARE/TIES）都会**重组出攻击向量**

**注意第 2 条**：它用正交性做掩护——**而正交性正是我们架构依赖的性质**。

[LoRATK](https://aclanthology.org/2025.findings-emnlp.1253/#citeBibtex)：用户**更愿意尝试无背书资产**，这是新的攻击面。

**防护前提**：**禁止线性合并**，隔离加载。

## 8 · 当前进行中

| 任务 | 状态 |
|---|---|
| n164 加权正交性（修正 tied 权重后） | ⏳ 运行中 |
| n165 推理链最小原型 | ⏳ agent 在建 |

## 9 · 文档索引

| 文件 | 内容 |
|---|---|
| `FINDINGS_AUDIT_FIXES.md` | 三个审计 + 四个修复 agent 的全部结果 |
| `FINDINGS_n160_reasoning.md` | 推理能力的系统测量 |
| `FINDINGS_INSTRUCTION_CHANNEL.md` | 指令通道 n147–n152 |
| `FINDINGS_CONTEXT.md` | 上下文 n107–n134 |
| `FINDINGS_LITERATURE_CONV.md` | 文献对照 |
| `STATUS_AND_TODO.md` | 早期状态 |
| `DESIGN_merged_memory.md` | 记忆架构设计 |
| `FIX_REPORT_train_seacot.md` | 训练脚本修复细节 |

## 10 · 19 次量具错误的教训

**反复出现的形态**（每次都是这类）：

1. 判据**不可能失败**（由被测代码自身强制）
2. 对照组**连被测物都不含**（blind 截断把答案切掉）
3. 两个"轴"**是同一个变量**（grounded ≡ copy）
4. 为了让判据通过**削弱基准**（把泛化失败误诊为 harness bug）
5. 用**小模型实测**外推到大模型（15.5M 的 24% → 1.5B 的 87%，方向完全不同）
6. **标量的余弦**天然是 ±1，被当成"最对齐"
7. **tied 权重**被算两次，占加权均值 62%

**现在每次测量必须附**：随机基线、等长对照、n + 95% CI、3 次重复、实际生成样本。
