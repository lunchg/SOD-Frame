# 交付：GPT-oss 20B 服务端点（4 GB 显存机器）

> 2026-12-08 · 全部实测，可直接接入

## 接入信息

```
Base URL     http://127.0.0.1:8080/v1
Model        gpt-oss-20b
API Key      不需要（本地服务）
协议         OpenAI chat/completions（完全兼容）
```

**任何说 OpenAI 协议的客户端都能直接用：DSH、openai SDK、curl、LangChain、LlamaIndex。**

### 已验证

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-oss-20b",
       "messages":[{"role":"user","content":"用一句话解释重力"}],
       "max_tokens":512,"temperature":0}'
```

实测响应：

```
17.3 tok/s | 138 completion tokens | 8.0 s | finish_reason: stop

reasoning_content : "The user: 用一句话解释什么是重力。... Should be concise..."
content           : "重力是物体因质量而产生的相互吸引力，使它们相互靠近并沿着引力场方向运动。"
```

## 启动方式

```bash
D:\models\llamacpp\..\..\SeaCoT>python serve_gptoss.py --port 8080
```

或直接：

```bash
D:\models\llamacpp\llama-server.exe -m D:\models\gpt-oss-20b-MXFP4.gguf \
  -ngl 99 --n-cpu-moe 21 -t 8 -c 8192 -np 1 --temp 0 --jinja \
  --host 127.0.0.1 --port 8080
```

加载约 18 秒，就绪后立即可用。

## 实测资源占用

| 资源 | 峰值 | 占总量 |
|---|---|---|
| **内存（工作集）** | **11.43 GB** | 34% of 34.0 GB |
| **显存** | **3189 MiB** | 78% of 4095 MiB |
| CPU | 8 线程 | — |
| 剩余显存 | 906 MiB | 够跑 1M 记忆层（30 MB） |

**显存修正说明**：早先一次测量报 202 MiB，是因为只在进程启动前后各采样一次，漏掉了运行峰值。持续采样得到的真实峰值是 **3189 MiB**。任何基于"剩 3.4 GB"的规划都是错的。

## 实测性能

| 指标 | 值 |
|---|---|
| 生成速度 | **17.3 tok/s**（服务模式） |
| 14.4 tok/s（CLI 模式） | |
| 首字延迟 | 约 8-14 s（含推理阶段） |
| prompt 处理 | 8.0 tok/s |
| 上下文 | 8192 tokens |

## 重要：这是推理模型，max_tokens 必须给够

**响应分两个字段：**

| 字段 | 内容 | 长度 |
|---|---|---|
| `reasoning_content` | 思考过程 | 约 240 字符 |
| `content` | 最终答案 | 约 36 字符 |

**`max_tokens=96` 会被思考过程吃光，`content` 返回空。**

**建议：`max_tokens` ≥ 512。**

如果接入方不支持 `reasoning_content` 字段（多数 OpenAI 客户端会忽略），那就只拿到 `content`，这通常是正确的。

## 为什么是 --n-cpu-moe 21

扫了 20 多个配置：

| 配置 | tok/s |
|---|---|
| **n-cpu-moe 21** | **14.4** ← 最优 |
| n-cpu-moe 18 | 14.2 |
| n-cpu-moe 19 | 14.1 |
| n-cpu-moe 24（全 CPU） | 13.6 |
| n-cpu-moe 12 | 9.8 ← 显存不够，反而更慢 |

其他杠杆全部无效：

| 杠杆 | 最佳 | 对比基线 |
|---|---|---|
| 线程 4→16 | 14.4（8-12） | +0.4 |
| 并行 2/4 | 13.5 / 12.1 | −0.5 / −1.9 |
| flash attention | 13.0 | −1.0 |
| 无 KV offload | 11.6 | −2.4 |

## 为什么停在 17 tok/s

```
每 token 读 1.8 GB（3.6B 激活 × 4bit）
1.8 GB × 14.4 = 26 GB/s ≈ 这台机器 DDR4 双通道带宽
```

**物理上限，不是配置问题。**

## 与 Qwen 1.5B 的取舍

| | GPT-oss 20B | Qwen 1.5B |
|---|---|---|
| 参数 | 20.9B（3.6B 激活） | 1.5B |
| 速度 | 17.3 tok/s | 约 40 tok/s |
| 显存 | 3189 MiB | 1170 MiB |
| 内存 | 11.43 GB | 约 3 GB |
| 能力 | 20B 级 + 内置推理链 | 1.5B 级 |

**GPT-oss 自带 `reasoning_content`——这是免费的思维链，不用训练、不用提示工程。**

## 停止服务

```bash
taskkill /PID 5308 /F
```

PID 记录在 `runs/gptoss_server.json`。

## 相关文件

| 文件 | 内容 |
|---|---|
| `serve_gptoss.py` | 启动脚本（含自检） |
| `runs/gptoss_server.json` | 运行时信息（pid、端口、配置） |
| `runs/gptoss_server.log` | 服务日志 |
| `scripts/v2_n200_gptoss_offload_sweep.py` | offload 配置扫描 |
| `scripts/v2_n201_bottleneck.py` | 瓶颈归因 |
| `scripts/v2_n202_resource_usage.py` | 资源占用实测 |
| `runs/v2_n20*.json` | 原始数据 |

## 想更快（未实测，仅列依据）

| 方法 | 预期 | 依据 |
|---|---|---|
| 换 DDR5 6000 | +50-80% | 带宽翻倍 |
| 换 12 GB+ 显卡 | 2-3× | 专家能上 GPU |
| 2-bit 量化 | +30% | 读的字节减半（现有 GGUF 无此版本） |
