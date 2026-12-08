# 代码与模型逻辑全景（接手后第一轮梳理）

> 2026-12-06 · 接手会话后的静态代码审阅 + 实测复核

## 0 · 先说结论：两个测量工具问题已确认

### n31 的 `emit via model = 0.000` 是无效测量

`scripts/v2_n31_real_model_integration.py`：

```python
L88:  model = SL.SODModel(cfg).cuda().eval()      # 从头随机初始化，一次都没训练
L199: S[0, s] = vhat.expand(S.shape[2], -1)       # 广播 -> rank-1 状态矩阵
L206: st = [S.clone() for _ in sp]
L210: lg, st2 = model(ids, None, state_in=st2, return_state=True)
L212: return int(last[0].argmax())
```

它测的是「**随机初始化的模型**能否把任意 **rank-1** 状态解码成 token」。
按构造就不可能成功：随机 lm_head 没有学会任何状态→token 映射，且 rank-1 状态
抹掉了全部矩阵信息（所有槽、所有行都是同一个向量）。

**所以 `0.000` 不是「lm_head 结构性坏了」的证据。** 交接文档把它当作
「预训练前必须解决发射问题」的依据，这个推断不成立。

### n106 的 `random = 1/8618` 不是正确的下限

n106 的判据是 `acc > 0.10` PASS。但 0.10 这个阈值没有对照：

| 基线 | 数值 | 说明 |
|---|---|---|
| n106 用的随机基线 | 0.0001 | 1/8618 |
| **「最高频单 token」基线** | **0.044 – 0.054** | 中文里 `的` 一类字占 5% |

「永远输出训练集最高频 token」就已经能得 0.05。所以任何准确率必须对照 0.05，
而不是 1/8618。n106 的 0.1487 仍是对照基线的 2.8×，结论不变，但**下限报错了 400 倍**。

### 这是今天的第 6 次测量工具问题

| 轮次 | 错误 | 后果 |
|---|---|---|
| n51 | MLP 未训练够就判梯度不行 | 结论作废 |
| n52 | 测试集是外推区 | 门禁假失败 |
| n76 | `unit(k)` 两分支 | 全 0/32 |
| n88 | 规则标签近常数 | 低于随机 |
| n104 | 按物理行解析多行程序 | 误判 v2 更差 |
| **n107(本轮)** | **n106 训练集=测试集；n31 用随机模型测发射** | **本轮补测** |

## 1 · n107 实测：门是真的过了

脚本：`scripts/v2_n107_heldout_gate.py`（本轮新写）
产物：`runs/v2_n107_heldout_gate.json`

**物理隔离**：训练区取文件偏移 0（20 万字符）；留出 A 取偏移 30 MB；
留出 B 取偏移 600 MB。三段字节不重叠，是不同的故事。
**必要修正**：按 UTF-8 边界取，否则 `.encode()` 会被截断成 68134 字符（本轮踩过）。

| 步数 | 训练集内 acc | 留出 A acc | 留出 B acc | unigram 基线 | 训练 loss |
|---|---|---|---|---|---|
| 0 | 0.0002 | 0.0002 | 0.0000 | 0.044–0.054 | 9.14 |
| 1000 | 0.1248 | 0.1344 | 0.1267 | 同上 | 5.739 |
| 2000 | 0.1523 | 0.1468 | 0.1419 | 同上 | 5.421 |
| 4000 | **0.1778** | **0.1696** | **0.1669** | 0.0439 | 4.935 |

**判读：**
- 训练集内与两个留出集的曲线**平行且几乎重合**（4000 步时 0.1778 vs 0.1696/0.1669）。
  如果再记忆，训练集内会远离留出集。**这是泛化。**
- 留出集相对 unigram 基线的提升：+0.126 / +0.113（**2.9×–3.8×**）
- 1000 步时留出集**高于**训练集内 —— 分布波动，不是记忆的标志
- loss 单调下降 9.14 → 4.93，无尖峰无发散

**结论：`acc_after = 0.17 @ 4000 步`，训练区与测试区物理隔离，显著高于正确基线。
预训练值得做。**

## 2 · 模型代码逻辑（`scripts/sod_layer.py` 964 行）

### 2.1 骨架 `SODModel`

```
emb(ids) -> [B,T,384]
  for each of 6 SODLayer:
      x = x + att(n1(x))              # 因果自注意力，无位置编码（rope_theta=0 默认）
      x = x + ffn(n2(x))              # GELU 4x
      if this layer has sea: x = sea(x)
  norm(x) -> lm_head([384, 8618])     # weight tied to emb
```

参数量实测 **15,519,594**（1,551 万），不是文档里写的 12M。差异来自
vocab 从 108 扩到 8618 后的 embedding 规模。`lm_head` 与 `emb` 共享权重（tied）。

### 2.2 SeaCell —— 一层的完整数据流

```
输入 H [B,T,384]
  ├── write 阶段（两条路）
  │     causal_write=True  : hseq = 逐 token 因果均值 mean(H[0..t])
  │     causal_write=False : hbar = mean(H) 整段均值（会泄漏未来）
  │
  ├── affine 闭式路径（矩阵海，n106/n107 用的就是这条）
  │     v_t = W_w(hseq)                              [B,T,64]
  │     角色表 R (±1) [slots,64]，v_i = v_t ⊙ R_i    -> 四个槽内容不同
  │     键   = W_k(hseq) 或 固定 Hadamard 行（readout=orth）
  │     M_t = Σ_{s≤t} a^(t-s) · (v_s ⊗ k_s)          <- 因果加权和，闭式，无递推
  │     这里 a^(t-s) 是衰减，a∈(0,1) 由 a_logit 学出来
  │
  ├── K 步递推路径（affine_state=False 时）
  │     S0 = write(H)   [B,slots,64]
  │     K 次: S = norm(S + rotate(g⊙U, θ) + e_id) ⊙ (1+tanh(e_id))
  │     其中 Q=S·wq_slot, Kk=S·wk_slot, V=S·wv_slot, E=softmax(QKᵀ·scale), U=E·V
  │     即「状态自己对自己做一次注意力」，全带宽无剪枝
  │
  └── readout：R = rmsnorm(wo_r((A_r ⊙ wv_r(S)) - running_mean)) * s_R
        然后 H_out = H + sigmoid(alpha_r) · R
        alpha_r 初值 0 -> 门控 0.5（注释记录了初值 -4 会让整条海流分支等于不存在）
```

**关键设计点（注释里都有实测依据）：**
- `wo_r` 曾用零初始化做「泄漏门实验」，导致 R 恒等于 0、任何 state_in 都改不动 logit。
  现已改为 `normal(std=0.02)`
- `alpha_r_init` 从 -4 改为 0。注释记录：-4 时门控 0.018，海流分支对 logits 的
  贡献最多 0.035，**分支事实上不存在**
- 矩阵海必须配合角色表 R，否则四个槽是同一张外积
- P0.69 记了一次符号错误：`Wd` 写成 `"tsn"` 会把未来加权进来，且 t=s 权重恒 1
  → 状态里没有历史 token，**记忆容量 0**。现改为 `"stn"`

### 2.3 状态形状随配置变化（读代码时最容易搞错的地方）

| 配置 | S 形状 | 读出方式 |
|---|---|---|
| 默认 `affine_state=False` | `[B, slots, ds]` | 槽加权，与 H 无关 |
| `causal_write=True` | `[B, T, slots, ds]` | 每个位置取 S_t |
| `matrix_sea=True` | `[B, T, slots, ds, ds]` | `r = M @ q` |
| `persist_state=True` | 额外跨 chunk 传入 `_persist_in` | — |

## 3 · OC 记忆（`scripts/oc_mem.py`，独立于模型）

**这是我看到的模块里最干净的一个**——把实测边界写成了硬判据：

```python
L158: if n <= self.ds:        zone = "exact", 1.0
L160: elif n <= 2*self.ds:    zone = "overflow_ok" (diff) 0.75~0.91
L165: else:                   zone = "beyond_state"  -> 不静默降级
```

- **容量硬边界就是 ds**：K≤ds 精确 1.000，K=ds+1 开始掉（n5）
- **键必须正交**：`unit_code` 在 i<ds 时是单位 one-hot。超过 ds 会折叠
  `v[i%ds] += 0.5/(1+i//(ds*ds))` 并重新归一化 —— 唯一的退化是正交性
- **写出用 DIFF 模式**（存 `v_t - v_{t-1}`），n8 实测是唯一在 ds~2ds 区间
  保住 0.9 的模式
- **读出用 Gram 闭式** `V_all = (M Kᵀ)G⁻¹`，n7 实测在所有 K 上不劣于其他候选
- **墙是 rank(M) ≤ ds，不是读出技巧**（n7：gram / pinv / L1 稀疏三者相差 <0.04）

## 4 · 三个子系统拼起来是什么

```
        ┌─────────────┐
输入 ──>│ router(96d) │──> 动作分类（读位置/最大值/求和…）
        └─────────────┘
                │
        ┌───────▼────────┐
        │  OCPipeline    │──> answer / ask / needs_external / noop
        └───────┬────────┘
                │ answer
        ┌───────▼────────┐
        │ OCMemory       │──> 从 d×d 矩阵状态取出值
        │ (+Verified)    │     n31 实测 127/128 = 0.992
        └───────┬────────┘
                │ 一个值（token id）
        ┌───────▼────────┐
        │ 发射            │   token 侧 cosine：0.800（n31）
        │                │   lm_head 路径：n31 的 0.000 无效，n107 实测可训练
        └────────────────┘
```

## 5 · 需要你拍板的两件事

### (1) n106/n107 训出来的模型没保存

两个脚本都在 `main()` 里建模、训练、测量、返回 dict，**没有 `torch.save`**。
4000 步训完即丢。如果接下来的预训练要从零开始，这 8 分钟的成果就浪费了。

### (2) 「100k 步 / 5.6 小时」这个估算的分母要重算

n37 的 202.2 ms/step 是**某个特定配置**下测的。n107 的实测是：

```
4000 步 / 494 秒 = 123.5 ms/step   （chunk=64, batch=1, 同一配置）
```

若沿用 100k 步：`100000 × 0.1235s = 3.4 小时`，不是 5.6 小时。
但 100k 步只覆盖 `100000 × 65 = 650 万 token`，而 3.34 GB 语料约 **3.3 亿 token**
（字符级）。**100k 步只够扫过语料的 2%。**

所以「100k 步 ≈ 5.6 小时」这个计划本身对不上：要么它不是「扫一遍语料」，
要么需要 150 万步（约 51 小时）。这个必须先对齐，不能糊过去。

## 6 · 文件地图

| 路径 | 作用 |
|---|---|
| `scripts/sod_layer.py` | **主模型** 964 行，SeaCell + SODLayer + SODModel |
| `scripts/sod_v1_config.py` | 配置 dataclass + 三个预设（0.25/0.5/1.0oc_lite） |
| `scripts/oc_enc.py` | 8618 token 字符级词表（BPEmb 10k 连通），已修两轮 |
| `scripts/oc_mem.py` | OC 矩阵记忆，容量边界硬编码 |
| `scripts/oc_pipeline.py` | router + 记忆 + 动作判定的整条链 |
| `scripts/oc_grow.py` | 固化触发器 Grower：容量满→训专家→held-out 胜出才保留 |
| `scripts/oc_rule.py` | 交叉验证路由器（闭式 vs MLP） |
| `seacot/` | **另一条线**：把海流块插进冻结的 Qwen2.5-0.5B（`SeaQwen`）。与 `sod_layer` 是两套独立实现，README 明确说不复用 |
| `runs/` | 2019 个文件：939 result JSON + 659 .pt + 166 log |
| `data/corpus/` | 3.34 GB 中文 + 128 MB Python + 1,425 条多语言 |

**注意 `seacot/` 与 `scripts/sod_layer.py` 是两套平行实现**，不要混用。
n106/n107 用的全是 `scripts/sod_layer.py` 这条线。

## 7 · 实测环境事实

```
python : C:\Users\luncha\AppData\Local\Programs\Python\Python311\python.exe
torch  : 2.14.1+cu126   cuda True
GPU    : 4096 MiB
模型   : 15,519,594 参数
词表   : 8618
```
