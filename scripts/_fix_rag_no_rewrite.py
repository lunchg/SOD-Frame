"""_fix_rag_no_rewrite.py -- stop rewriting the user's message; append context instead.

The trace the owner pasted shows the model reasoning about a question that does not exist:

    "We need to answer: '请只根据上面的资料回答问题：' but no question is explicitly stated."

That string is MY template, not the user's words. The proxy did this:

    new_user = ("以下是从代码库中检索到的相关资料…\n\n"
                "请只根据上面的资料回答问题：\n%s" % q)

and replaced the last user message with it. Three things go wrong with that:

    1  In an agent loop the last user message is often a tool result or a one-word nudge
       ("continue"), not a question. Wrapping it produces a prompt that asks the model to
       answer something that was never asked.
    2  Even when it IS a question, the rewrite puts my framing between the model and the user's
       exact words. The model then treats my instruction as the question, which is what the
       trace shows.
    3  It destroys the conversation's shape: a follow-up that depended on the previous turn now
       looks like a fresh retrieval prompt.

So the rewrite is replaced by an APPEND. The user's message stays byte-identical, and the
retrieved pages arrive as a separate message immediately before it, labelled as reference
material rather than as a question. Nothing is ever substituted.

Agentic requests (those carrying tools, tool calls, or tool results) get retrieval too, but the
appended block is explicitly marked as background so it cannot be mistaken for the task.
"""
import io
import sys

PATH = r"D:\SeaCoT\serve_rag.py"

OLD = '''        new_user = ("以下是从代码库中检索到的相关资料（共 %d 段）：\\n\\n%s\\n\\n"
                    "请只根据上面的资料回答问题：\\n%s" % (len(ctx_parts), ctx, q))
        out = []
        for m in msgs:
            if m is last_user:
                out.append({"role": "user", "content": new_user})
            else:
                out.append(m)
        meta = {"pages": [self.corpus.sources[pid] for pid, _ in hits],
                "ctx_chars": used, "query_chars": len(q)}
        return out, meta'''

NEW = '''        # APPEND, do not rewrite. The user's message stays byte-identical so the model still
        # sees the actual question; the retrieved pages come in their own message just before
        # it. Replacing the message is what produced a trace where the model reasoned about
        # "请只根据上面的资料回答问题：" as though that were the question.
        block = ("[参考资料：从代码库检索到的 %d 段内容，仅作为背景，不要当作问题]\\n\\n%s"
                 % (len(ctx_parts), ctx))
        out = []
        placed = False
        for m in msgs:
            if m is last_user and not placed:
                out.append({"role": "user", "content": block})
                placed = True
            out.append(m)
        if not placed:
            out.append({"role": "user", "content": block})
        meta = {"pages": [self.corpus.sources[pid] for pid, _ in hits],
                "ctx_chars": used, "query_chars": len(q)}
        return out, meta'''

if __name__ == "__main__":
    src = io.open(PATH, encoding="utf-8").read()
    if OLD not in src:
        print("rewrite block not found -- file unchanged")
        sys.exit(1)
    src = src.replace(OLD, NEW, 1)
    io.open(PATH, "w", encoding="utf-8", newline="\n").write(src)
    import ast
    ast.parse(src)
    print("retrieval now appends a reference message instead of rewriting the question")
