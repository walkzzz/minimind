"""
命令行聊天客户端：通过 OpenAI 兼容接口与本地部署的 MiniMind 对话。

典型用法：先用 scripts/serve_openai_api.py（或 Ollama 等）把模型跑成 HTTP 服务，
再把下面的 base_url / model 改成本地服务的实际地址与模型名，然后 `python scripts/chat_api.py`。

功能要点：
    - 支持流式输出：思考内容（reasoning_content）用灰色显示，正文正常显示；
    - 支持多轮记忆：conversation_history 累积对话，history_messages_num 控制实际带多少条历史；
    - 通过 extra_body 传入 chat_template_kwargs 开关「思考模式」。
"""
from openai import OpenAI

# 指向本地 OpenAI 兼容服务；api_key 只是占位，本地服务一般不校验
client = OpenAI(
    api_key="sk-123",
    base_url="http://localhost:11434/v1"
)
# True=流式逐字返回（体验好），False=一次性返回完整结果
stream = True
# 留一份「空对话」模板，方便随时重置上下文
conversation_history_origin = []
conversation_history = conversation_history_origin.copy()
history_messages_num = 0  # 必须设置为偶数（Q+A），为0则不携带历史对话
while True:
    query = input('[Q]: ')
    # 先把用户问题放进历史，保证「历史 + 本次问题」是一份完整上下文
    conversation_history.append({"role": "user", "content": query})
    response = client.chat.completions.create(
        model="minimind-local:latest",
        # 只取最近 history_messages_num 条 + 本次问题；-1 是因为 query 已追加进历史
        messages=conversation_history[-(history_messages_num + 1):],
        stream=stream,
        temperature=0.8,
        max_tokens=2048,
        top_p=0.8,
        extra_body={"chat_template_kwargs": {"open_thinking": True}, "reasoning_effort": "medium"} # 思考开关
    )
    if not stream:
        # 非流式：返回体可能为空（被安全过滤），需要显式判断
        if not response.choices or response.choices[0].message is None:
            raise ValueError("LLM returned empty or filtered response")
        assistant_res = response.choices[0].message.content
        print('[A]: ', assistant_res)
    else:
        print('[A]: ', end='', flush=True)
        assistant_res = ''
        for chunk in response:
            # 流式分片里 choices 可能为空（例如只带 usage 的尾包），跳过
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta is None:
                continue
            # reasoning_content 是思考段落，可缺省；content 是最终回答
            r = getattr(delta, 'reasoning_content', None) or ""
            c = delta.content or ""
            if r:
                # \033[90m...\033[0m 是终端里的灰色，用来区分思考与正文
                print(f'\033[90m{r}\033[0m', end="", flush=True)
            if c:
                print(c, end="", flush=True)
            # 只把正文写回历史，思考内容不进上下文（避免历史膨胀）
            assistant_res += c

    conversation_history.append({"role": "assistant", "content": assistant_res})
    print('\n\n')
