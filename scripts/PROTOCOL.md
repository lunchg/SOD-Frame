# SOD V2.0 · 协议层说明（PROTOCOL.md）

覆盖 `sod_server.py`（FastAPI，OpenAI 兼容 + Anthropic 基础层）与 `test_protocol.py`
（L0–L5 + L7 自动化验收）。本篇只谈**协议层**，与模型质量无关。

## 0. 验收结论

| 层级 | 动作 | 结果 | 证据 |
|---|---|:--:|---|
| L0 | `curl /v1/chat/completions` 非流式 | **PASS** | 200、`choices[0].message.content="4"`、usage 18/1 |
| L1 | `stream=true` SSE | **PASS** | 4 条 chunk（role → content → finish → `[DONE]`），逐条合法 JSON |
| L2 | 3 轮 messages 历史 | **PASS** | prompt_tokens 33 → 99 → 195（重算策略的线性增长），第 3 轮正常返回 |
| L3 | 超长输入 / temperature=5 / max_tokens=0 | **PASS** | 三者均 400，`error.type="invalid_request_error"`，`error.code` 分别 `context_length_exceeded` / `invalid_temperature` / `invalid_max_tokens` |
| L4 | usage + `X-Tokenizer` | **PASS** | `prompt_tokens=33`、`completion_tokens=2`，响应头 `x-tokenizer: sod-char-108` |
| L5 | `stop=["\n"]` | **PASS** | 输出无 `\n`、`finish_reason="stop"` |
| L7 | 4 路并发 | **PASS** | 4 路输出与逐一单跑**逐字相同**（`-1 / 14,14 / 1,4 / 4`），无串扰 |
| L6 | tool calling | **mock** | 返回合法 `tool_calls` 结构 + `x_sod_mock` 标注，无语义（V2.0 不要求） |
| — | Anthropic `/v1/messages` | 基础可用 | 非流式 + 流式事件序列；**L3–L7 明确不覆盖（V2.5 补）** |

机器可读证据：`runs/v2_protocol_acceptance.json`；curl 原始记录：`runs/v2_curl_*.json|txt`、
`runs/v2_server.log`。

## 1. 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/v1/models`、`/v1/models/{id}` | 模型列表；metadata 带 tokenizer / checkpoint / train_step / vocab / d_model / d_state / K / slots |
| POST | `/v1/chat/completions` | OpenAI Chat Completions；支持 `stream`、`stop`、`max_tokens`、`temperature`、`tools`（mock） |
| POST | `/v1/messages` | Anthropic Messages 兼容层（基础）：`system`、`max_tokens`、`stream`、`stop_sequences` |
| GET | `/healthz` | 存活探针 |

所有响应（含错误）都带 `X-Tokenizer: sod-char-108`。

## 2. 三个必须明确的策略

### 2.1 多轮对话状态：重算策略（无缓存）

V2.0 **不缓存任何跨请求状态**。每一轮都把 `messages` 全量拼成序列后重新 prefill：

```
[user1 text] <EOS> [assistant1 text] <EOS> [user2 text] <EOS> ... <EOS> -> 生成
```

- 拼接规则与训练格式一致（`prompt <EOS> answer <EOS>`，字符级编码）。
- 因此 **首 token 延迟随对话轮数线性增长**（每轮都要重跑全部前缀）：实测
  第 1/2/3 轮的 `prompt_tokens` = 33 / 99 / 195，prefill 时间同比例上升。
- 好处是请求之间零耦合——这正是 L7（4 路并发无串扰）能用一个进程串行队列实现的前提。
- 代价：长对话的延迟与算力随轮数平方级累积（V2.5 可引入 prompt cache）。

### 2.2 token 计数口径：字符级 108 词表

- 服务端用模型自己的词表计数：`<PAD> <BOS> <EOS> <UNK>` + 10 个数字 + 94 个字符 = **108**。
- 响应头 `X-Tokenizer: sod-char-108`；`usage.prompt_tokens / completion_tokens / total_tokens`
  都是**该词表下的 token 数**，即"字符数（特殊符除外）"。
- **不假装和 tiktoken 一致**：

| | sod-char-108 | tiktoken (cl100k/o200k) |
|---|---|---|
| 单位 | 1 字符 ≈ 1 token（含中文、数字逐位） | BPE 子词，1 token ≈ 0.75 英文词 / 1–2 汉字 |
| 中文一句 30 字 | ≈ 30 tokens | 通常 15–25 tokens |
| 用途 | 计费口径只对本服务有效 | 不能用来给本服务估预算 |
| 数字 | `1`、`2` 各算 1 token | 可能多位合并 |

  结论：**任何按 tiktoken 估算的 token 预算、上下文上限、费用计算对本服务都不适用**；
  跨服务比较时必须以 `X-Tokenizer` 为准。词表外字符编码为 `<UNK>`（解码时显示为 `?`）。

### 2.3 首 token 延迟：分开记 prefill 与 first token

服务端日志对每个请求分别记录：

```
2026-11-30 18:10:50 INFO sod-server chat.completions prompt=18 completion=1 \
    prefill_ms=280.6 first_token_ms=284.8 finish=stop
```

- `prefill_ms`：一次前向跑完整个 prompt 的时间（含所有层的 K 步海流循环）。
- `first_token_ms`：从进入生成函数到**第一个 token 产出**的时间。
- 非流式响应体里另有 `x_sod_timing: {prefill_ms, first_token_ms, total_ms}`，便于客户端对齐。
- **SOD 的首 token 延迟包含 K 步循环**：每个海流块在 `forward` 内做 K=4 次状态更新
  （slot 专属 QKV + RMSNorm + 旋转 + 门控），所以 prefill 不是"一个普通 Transformer 层"的成本；
  实测 `first_token_ms - prefill_ms ≈ 4 ms`，而 prefill 本身包含了全部 K 步。
- 由于没有 KV cache，**每生成一个 token 都要重跑一次完整 forward**（0.05–0.3 s/token 视序列长度），
  `total_ms` 因此近似线性于输出长度。V2.0 接受这一点（不做 batching / paged attention）。

## 3. 错误模型

统一返回 HTTP 400/404 + OpenAI 风格错误体：

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": "temperature", "code": "invalid_temperature"}}
```

| 触发 | status | type | code |
|---|---:|---|---|
| `messages` 为空 | 400 | invalid_request_error | `empty_messages` |
| `temperature` ∉ [0,2] | 400 | invalid_request_error | `invalid_temperature` |
| `max_tokens` < 1 | 400 | invalid_request_error | `invalid_max_tokens` |
| `max_tokens` > 512 | 400 | invalid_request_error | `invalid_max_tokens` |
| prompt > 768 tokens | 400 | invalid_request_error | `context_length_exceeded` |
| `n != 1` / 非法 role / JSON 结构错误 | 400 | invalid_request_error | `unsupported_n` / `invalid_role` / `invalid_request` |
| 未知模型 id（`GET /v1/models/{id}`） | 404 | invalid_request_error | `model_not_found` |

注意：Pydantic 的默认 422 已被统一改写为 400，保证调用方只需处理一类错误码。

## 4. 并发与状态（L7 的实现依据）

- 进程内只有**一个**模型实例，且 `model.eval()` + `torch.no_grad()`。
- 所有推理走 `asyncio.Lock` 串行：4 路并发请求在队列里排队，
  **不共享任何可变状态**（不接受 KV cache、`_saved` 只在单次 forward 内使用）。
- `r_mean_ema` 是只读 buffer（eval 下不更新），因此没有跨请求污染。
- 验收方式很硬：先**串行**跑 4 个 prompt 记录答案，再**并发**跑同样 4 个，
  要求逐字相同（`temperature=0` 下 greedy 确定性）。实测 4/4 完全一致。
- 代价：吞吐 = 1（串行）。V2.5 才在推理引擎层做 continuous batching / paged attention。

## 5. 不做的事（V2.0 边界）

- **不做 tool calling 语义**：请求带 `tools` 时返回结构合法的 `tool_calls`（`finish_reason="tool_calls"`）
  并附 `x_sod_mock: tool_calling_semantics_not_implemented`，L6 只验格式。
- **不做 Anthropic 的 L3–L7**：`/v1/messages` 只保证基本请求/响应与流式事件序列，V2.5 补齐。
- **不做 paged attention / continuous batching / KV cache**：每个 token 一次完整 forward。
- 不做采样参数的全集（`top_p`、`presence_penalty`、`logit_bias` 等接受但忽略；`n>1` 直接拒绝）。

## 6. 运行与验收

```powershell
cd D:\SeaCoT
$env:TEMP='D:\SeaCoT\runs\_tmp'; $env:TMP=$env:TEMP
$env:PYTHONDONTWRITEBYTECODE='1'; $env:PYTHONIOENCODING='utf-8'

# 起服务（默认加载 G·4800 权重）
python scripts\sod_server.py --port 8766 --ckpt runs\ckpt_p5d3c10_G4800.pt

# L0：非流式
curl -s -D - -H "Content-Type: application/json" -d '{\"model\":\"sod-0.25oc-v2\",\"messages\":[{\"role\":\"user\",\"content\":\"计算 43 - 31。只输出数字。\"}],\"max_tokens\":16,\"temperature\":0}' http://127.0.0.1:8766/v1/chat/completions

# L1：流式
curl -s -N -H "Content-Type: application/json" -d '{\"model\":\"sod-0.25oc-v2\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"计算 43 - 31。\"}]}' http://127.0.0.1:8766/v1/chat/completions

# 全量验收（自动起停服务，每条一个 assert）
python scripts\test_protocol.py --evidence runs\v2_protocol_acceptance.json
```

`temperature=0` 为 greedy；`>0` 时按温度采样（未做 top_p 截断）。`max_tokens` 默认 64、上限 512；
prompt 上限 768 token（训练时最长 384，留了余量）。

## 6.5 模板层：greeting（**不是模型能力**）

`POST /v1/chat/completions` 里有一条**模板分支**，在调用模型之前拦截：

- 触发条件：最后一条 user 消息满足 `any(g in content.lower() for g in ["你好","hi","hello","在吗","嗨"])`
  且 `len(content) < 10`；
- 命中后直接返回固定文本（"你好，我是 SOD V1.0 DT，一个正在验证中的代码辅助模型。…"），
  **不经过模型**、不占 prefill、没有 `x_sod_timing`；
- 标注：响应头与响应体都有 `x_sod_template: greeting`，`system_fingerprint` 为
  `sod-0.25oc-template`（模型输出的正常值是 `sod-0.25oc-<step>`），便于区分；
- 目的只有一个：demo 时不被问"它怎么不说话"。**它不是模型能力，也不代表模型会说中文寒暄**；
- 流式同样适用（3 条 chunk + `[DONE]`，最后一个 chunk 带 `x_sod_template`）；
- 边界：长度 ≥10 的句子即使含"你好"也照常走模型（已实测）。

## 7. 已知偏差（读代码/对接时需要注意）
1. `<UNK>` 解码为 `?`：字符级词表外字符（以及极端情况下模型生成的 UNK）在输出里显示成 `?`，
   不是原始字节。这样保证"生成了一定有可见内容"。
2. 当前 108 词表**不含换行符**，所以模型永远不会输出 `\n`；L5 的 `stop=["\n"]` 断言因此
   同时覆盖"没有触发截断"和"触发截断"两种路径，截断函数本身另有合成串单测
   （`abc\ndef` → `abc`，见验收证据里的 `synthetic_truncation`）。
3. `min_new_tokens=1`：第一个 token 抑制 EOS，避免模型习惯性立刻结束导致空回复；
   这是协议层的健壮性措施，不影响 `finish_reason` 语义。
4. 流式响应的最后一个 chunk 才带 `usage`（OpenAI 在 `stream_options.include_usage` 下的行为），
   本服务始终附带，避免客户端拿不到计数。
