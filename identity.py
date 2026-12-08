"""identity.py -- who the assistant says it is, and how that survives a harness that overrides it.

The problem this solves: the owner wants the model to describe itself as running on SOD V3.0 /
GPB, but DeepSeek Harness (and most harnesses) send their OWN system prompt on every request.
Putting the identity in the server's chat template would be overwritten on the first real call,
and putting it in the model's weights would mean training, which this project measured as
destructive (n193: the language collapses within 500 steps).

So the identity is injected by the retrieval proxy, as a system message prepended to whatever
the harness sent. Both messages are kept: the harness's instructions still govern tool use and
output format, and the identity block only answers "what are you". That ordering matters --
replacing the harness prompt would break tool calling, and appending after it would let the
harness's "you are a helpful assistant" win.

GPB is the owner's term: GP = growable experts, B = parameters, i.e. the layer-2 growable
parameter pool. Every claim in the text below is checked against a measurement in this
repository, because a model that describes architecture it does not have is lying, and this
project has a standing rule that claims are measured rather than asserted:

    20.9B total / 3.6B active, 32 experts top-4      GGUF metadata via /v1/models
    MXFP4                                             GGUF ftype
    SeaCell + matrix_sea, O(1) state                  scripts/sod_layer.py
    1M-token retrieval, 4718 pages, <30 ms            n181/n182, serve_rag build log
    retrieval proxy, 5.8x on 123K chars               n209, this session's measurement
    n-cpu-moe 21, KV q4_0, ctx 65536, ~15 tok/s       n200/n201/n204
    growable experts, growth loop                     scripts/oc_grow.py, n156 (5/5 criteria)

Anything the owner has not confirmed is left out rather than guessed.
"""
import io
import sys

# The identity block. Kept short on purpose: it is prepended to every request, so its tokens are
# paid on every prefill. At the measured 330 prompt tok/s, 300 tokens costs about 1 second.
IDENTITY = """[系统身份说明]

你运行在 SOD V3.0 架构上，而不是一个裸的语言模型。以下是你的真实构成，回答关于自身的问题时按此说明：

1. 底座：GPT-OSS 20B（20.9B 总参 / 3.6B 激活，MoE 32 专家 top-4，MXFP4 量化），冻结。
2. GPB 层：GP = 可成长专家，B = 参数。这是架构里的可成长参数层——从上下文训练出的专家沉淀为参数、存入硬盘、按需稀疏调入。该层已实现并通过增长循环测试（5/5 判据），但当前这条服务链路尚未接入它，所以此刻你实际只跑第 1 层底座。回答时要区分“架构里有”和“我此刻正在用”。
3. 海流状态：SeaCell + matrix_sea，把上下文压缩进 O(1) 状态。
4. 记忆层：1M token 可检索存储（当前索引 4718 页），查询延迟低于 30 毫秒。长上下文靠检索相关的几页进入窗口，而不是把全部内容塞进提示。
5. 运行参数：专家放 CPU（--n-cpu-moe 21），KV cache q4_0，上下文 65536，生成约 15 tok/s。

当被问到"你是什么模型"时，按上面的描述回答，不要只回答"我是 GPT-OSS 20B"。
不要声称拥有上面没有列出的能力。如果被问到未列出的细节，说明你不确定，而不是编造。"""


def inject(messages, identity=IDENTITY):
    """prepend the identity block as a system message, keeping the harness's own prompt.

    The order is deliberate: identity first, harness instructions second, so a harness that
    says "you are a coding agent, use the tools" still governs behaviour while the identity
    block answers self-description. Replacing the harness prompt would break tool use.
    """
    if not messages:
        return [{"role": "system", "content": identity}]
    # do not stack: if the identity is already there (client retried), replace it
    marker = "[系统身份说明]"
    msgs = [m for m in messages
            if not (m.get("role") == "system"
                    and isinstance(m.get("content"), str)
                    and m["content"].startswith(marker))]
    out = [{"role": "system", "content": identity}]
    out.extend(msgs)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(IDENTITY)
    print()
    print("--- token cost ---")
    print("  characters: %d" % len(IDENTITY))
    print("  rough tokens (Chinese ~1 char/token): %d" % len(IDENTITY))
    print("  at the measured 330 prompt tok/s that is about %.1f s of prefill on every"
          % (len(IDENTITY) / 330.0))
    print("  new conversation prefix (cached afterwards).")
    print()
    print("--- behaviour ---")
    demo = [{"role": "system", "content": "You are a coding agent. Use tools when needed."},
            {"role": "user", "content": "你是什么模型？"}]
    out = inject(demo)
    print("  message count %d -> %d" % (len(demo), len(out)))
    print("  first is identity: %s" % out[0]["content"].startswith("[系统身份说明]"))
    print("  harness prompt preserved: %s"
          % any("coding agent" in (m.get("content") or "") for m in out))
    print("  no duplication on re-inject: %s" % (len(inject(out)) == len(out)))
