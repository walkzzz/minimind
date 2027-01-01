"""
OpenAI 兼容的本地推理服务：把 MiniMind 包成 /v1/chat/completions 接口，
让 OpenAI SDK、Ollama 风格客户端、LangChain 等现成工具可以直接调用。

协议对齐的三个要点：
    1. 流式返回必须走 SSE（text/event-stream），每条以 "data: {json}\\n\\n" 的形式推送，
       因此这里在 StreamingResponse 外面套了一层字符串格式化；
    2. 思考内容不进 content，而是放在 reasoning_content 字段（DeepSeek 风格），
       客户端可以据此单独渲染思考过程；
    3. 工具调用要按 OpenAI 的 tool_calls 结构下发（含 index / id / function.arguments），
       流式下还能做到「解析出一个完整 <tool_call> 就立刻推一片 tool_calls」。

为什么需要一个后台线程 + Queue（见 generate_stream_response）：
    HF 的 model.generate 是阻塞调用，而 FastAPI 的 StreamingResponse 需要边生成边 yield；
    于是把生成放到子线程，用 TextStreamer 把文本片段塞进 Queue，主线程从 Queue 里取并解析。
"""
import argparse
import json
import re
import os
import sys

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import time
import torch
import warnings
import uvicorn

from threading import Thread
from queue import Queue
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, load_lora

warnings.filterwarnings('ignore')

app = FastAPI()


def init_model(args):
    """
    加载模型与分词器；device / model / tokenizer 这三个名字在 __main__ 里是全局量，
    后面的请求处理函数直接引用它们（单进程单模型的设计，不做多模型路由）。
    """
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    if os.path.basename(os.path.normpath(args.load_from)) == 'model':
        # 原生权重：路径拼成 ../{save_dir}/{weight}_{hidden}{_moe}.pth
        moe_suffix = '_moe' if args.use_moe else ''
        ckp = os.path.join('..', args.save_dir, f'{args.weight}_{args.hidden_size}{moe_suffix}.pth')
        model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_hidden_layers,
            max_seq_len=args.max_seq_len,
            use_moe=bool(args.use_moe),
            inference_rope_scaling=args.inference_rope_scaling
        ))
        model.load_state_dict(torch.load(ckp, map_location=device), strict=True)
        if args.lora_weight != 'None':
            apply_lora(model, rank=args.lora_rank)
            load_lora(model, os.path.join('..', args.save_dir, f'{args.lora_weight}_{args.hidden_size}{moe_suffix}.pth'))
    else:
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    print(f'MiniMind模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M(illion)')
    if torch.device(device).type == 'cuda': model = model.half()
    return model.eval().to(device), tokenizer


class ChatRequest(BaseModel):
    """
    请求体模型。字段名与取值范围刻意贴近 OpenAI 官方协议，
    这样绝大多数客户端不用改代码就能对接（多出来的 tools / open_thinking 是本服务扩展）。
    """
    model: str
    messages: list
    # ge=0.0 拒绝负温度；allow_inf_nan=False 防止客户端传 NaN 导致采样崩溃
    temperature: float = Field(default=0.7, ge=0.0, allow_inf_nan=False)
    top_p: float = 0.92
    max_tokens: int = 8192
    stream: bool = True
    tools: list = Field(default_factory=list)
    open_thinking: bool = False
    chat_template_kwargs: dict = None
    
    def get_open_thinking(self) -> bool:
        """兼容多种方式开启 thinking"""
        # 三种写法都认：顶层字段、chat_template_kwargs 里的 open_thinking / enable_thinking
        if self.open_thinking:
            return True
        if self.chat_template_kwargs:
            return self.chat_template_kwargs.get('open_thinking', False) or \
                   self.chat_template_kwargs.get('enable_thinking', False)
        return False


class CustomStreamer(TextStreamer):
    """
    把 generate 产生的文本片段转成队列消息的 Streamer。

    on_finalized_text 是 TextStreamer 的钩子：每当内部缓冲凑成一段可输出文本就被调用；
    stream_end=True 表示生成结束，此时压入 None 作为「队列结束哨兵」。
    """
    def __init__(self, tokenizer, queue):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.queue = queue
        self.tokenizer = tokenizer

    def on_finalized_text(self, text: str, stream_end: bool = False):
        self.queue.put(text)
        if stream_end:
            self.queue.put(None)


def parse_response(text):
    """
    把一段完整输出拆成 (正文, 思考内容, 工具调用列表)。

    思考段两种形态都要兼容：
        完整 <think>...</think>：正则取出内部内容，再把整块从正文里删掉；
        只有 </think>（开头缺标签，模型常这样吐）：把 </think> 之前的内容当思考，之后当正文。
    工具调用：逐个 <tool_call> 解析成 OpenAI 结构，解析成功后把这些块从正文里剔除，
        避免客户端既看到文本又看到结构化调用（重复）。
    """
    reasoning_content = None
    think_match = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
    if think_match:
        reasoning_content = think_match.group(1).strip()
        text = re.sub(r'<think>.*?</think>\s*', '', text, flags=re.DOTALL)
    elif '</think>' in text:
        parts = text.split('</think>', 1)
        reasoning_content = parts[0].strip()
        text = parts[1].strip() if len(parts) > 1 else ''
    tool_calls = []
    for i, m in enumerate(re.findall(r'<tool_call>(.*?)</tool_call>', text, re.DOTALL)):
        try:
            call = json.loads(m.strip())
            # arguments 按协议要求是「JSON 字符串」而不是对象
            tool_calls.append({"id": f"call_{int(time.time())}_{i}", "type": "function", "function": {"name": call.get("name", ""), "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False)}})
        except Exception:
            pass
    if tool_calls:
        text = re.sub(r'<tool_call>.*?</tool_call>', '', text, flags=re.DOTALL)
    return text.strip(), reasoning_content, tool_calls or None


def generate_stream_response(messages, temperature, top_p, max_tokens, tools=None, open_thinking=False):
    """
    流式生成器：产出一条条 SSE 数据体（不含 "data: " 前缀，由外层包装）。

    这里是整个服务最绕的地方，本质是一个「增量文本 → 增量协议字段」的状态机：
        pending：还没决定归属的文本缓冲（因为它可能正好卡在 <tool_call> 或 </think> 的中间）
        in_tool_call：当前是否已进入一个 <tool_call> 块，需要等 </tool_call> 闭合
        thinking_ended：思考段是否已结束；False 时文本归 reasoning_content，True 时归 content
        strip_newlines：刚输出完 </think> 后要吃掉紧随的换行，避免正文以空行开头
        tool_count：已下发的工具调用个数，同时用作 index 与 id 后缀

    输出片段类型：
        {"choices":[{"delta":{"reasoning_content":...}}]}  思考段
        {"choices":[{"delta":{"content":...}}]}            正文
        {"choices":[{"delta":{"tool_calls":[...]}}]}       一个完整的工具调用
        {"choices":[{"delta":{},"finish_reason":...}}]}    结束标记
    """
    try:
        new_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, tools=tools or None, open_thinking=open_thinking)
        inputs = tokenizer(new_prompt, return_tensors="pt", truncation=True).to(device)

        # 子线程 → 队列：产生文本片段
        queue = Queue()
        streamer = CustomStreamer(tokenizer, queue)

        def _generate():
            try:
                model.generate(
                    inputs.input_ids,
                    max_new_tokens=max_tokens,
                    # temperature=0 视为贪心解码（do_sample=False）
                    do_sample=temperature > 0,
                    temperature=temperature,
                    top_p=top_p,
                    attention_mask=inputs.attention_mask,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    streamer=streamer
                )
            except Exception as e:
                # 生成线程里的异常没法往上抛，只能以字典形式塞回队列，由主线程转成 error 片段
                queue.put({"error": str(e)})
                queue.put(None)

        Thread(target=_generate).start()

        pending = ""
        in_tool_call = False
        tool_count = 0
        # 不开思考时，认为思考段「一开始就结束」，所有文本都按正文处理
        thinking_ended = not bool(open_thinking)
        strip_newlines = False

        while True:
            text = queue.get()
            # None 是生成结束哨兵
            if text is None:
                break
            # 字典只有可能是线程里捕获的错误
            if isinstance(text, dict):
                yield json.dumps(text, ensure_ascii=False)
                continue
            pending += text

            while pending:
                # 阶段 0：刚结束思考，吃掉开头的换行
                if strip_newlines:
                    pending = pending.lstrip('\n')
                    if not pending:
                        break
                    strip_newlines = False
                # 阶段 1：正在收集一个 <tool_call> 块，必须等到闭合标签才下发
                if in_tool_call:
                    end = pending.find('</tool_call>')
                    if end < 0:
                        break  # 块还没结束，继续等下一片文本
                    end += len('</tool_call>')
                    block, pending = pending[:end], pending[end:]
                    _, _, tool_calls = parse_response(block)
                    if tool_calls:
                        call = tool_calls[0]
                        # index 用于多调用排序，id 用于后续 tool 消息回填时的配对
                        call['index'] = tool_count
                        call['id'] = f"call_{int(time.time())}_{tool_count}"
                        tool_count += 1
                        yield json.dumps({"choices": [{"delta": {"tool_calls": [call]}}]}, ensure_ascii=False)
                    else:
                        # 解析失败（不是合法 JSON）→ 降级为普通正文下发，保证内容不丢
                        yield json.dumps({"choices": [{"delta": {"content": block}}]}, ensure_ascii=False)
                    in_tool_call = False
                    continue

                # 阶段 2：普通文本。marker 决定要「切分」哪个关键字：
                #   思考中 → 找 </think>；思考后 → 找 <tool_call>
                marker = '<tool_call>' if thinking_ended else '</think>'
                field = 'content' if thinking_ended else 'reasoning_content'
                pos = pending.find(marker)
                if pos < 0:
                    # 找不到 marker，但末尾可能是 marker 的前缀（被切在两片之间），
                    # 这些字符必须留在 pending 里等下一片拼完整，否则会把 "<tool_ca" 当正文发出去
                    keep = next((n for n in range(len(marker) - 1, 0, -1)
                                 if pending.endswith(marker[:n])), 0)
                    end = len(pending) - keep
                    if end:
                        yield json.dumps({"choices": [{"delta": {field: pending[:end]}}]}, ensure_ascii=False)
                        pending = pending[end:]
                    break
                # 找到 marker：先把它前面的部分按当前字段发出去
                if pos:
                    yield json.dumps({"choices": [{"delta": {field: pending[:pos]}}]}, ensure_ascii=False)
                pending = pending[pos:]
                if thinking_ended:
                    # 思考已结束，说明接下来是一个工具调用块
                    in_tool_call = True
                else:
                    # 思考刚结束：丢掉 </think> 本身，切换字段，并准备吃换行
                    pending = pending[len(marker):]
                    thinking_ended = True
                    strip_newlines = True

        # 收尾：生成结束时 pending 里可能还有残余文本，按当前阶段下发
        if pending:
            field = 'content' if thinking_ended else 'reasoning_content'
            yield json.dumps({"choices": [{"delta": {field: pending}}]}, ensure_ascii=False)
        # 结束帧：有工具调用就报 tool_calls，否则 stop（客户端据此决定是否继续跑下一轮）
        yield json.dumps({"choices": [{"delta": {}, "finish_reason": "tool_calls" if tool_count else "stop"}]}, ensure_ascii=False)

    except Exception as e:
        yield json.dumps({"error": str(e)})


@app.post("/v1/chat/completions")
def chat_completions(request: ChatRequest):
    """
    统一的对话入口，按 request.stream 分两条路径。

    返回结构严格对齐 OpenAI：
        流式 → SSE，每行 "data: <json>\\n\\n"；
        非流式 → 一个完整的 chat.completion 对象，思考段与工具调用作为 message 的附加字段。
    """
    try:
        if request.stream:
            # 注意这里没有结束用的 "data: [DONE]"，多数客户端靠 finish_reason 判断结束
            return StreamingResponse(
                (f"data: {chunk}\n\n" for chunk in generate_stream_response(
                    messages=request.messages,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    max_tokens=request.max_tokens,
                    tools=request.tools,
                    open_thinking=request.get_open_thinking()
                )),
                media_type="text/event-stream"
            )
        else:
            new_prompt = tokenizer.apply_chat_template(
                request.messages,
                tokenize=False,
                add_generation_prompt=True,
                tools=request.tools or None,
                open_thinking=request.get_open_thinking()
            )
            inputs = tokenizer(new_prompt, return_tensors="pt", truncation=True).to(device)
            with torch.no_grad():
                generated_ids = model.generate(
                    inputs["input_ids"],
                    max_new_tokens=request.max_tokens,
                    do_sample=request.temperature > 0,
                    attention_mask=inputs["attention_mask"],
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    top_p=request.top_p,
                    temperature=request.temperature
                )
                # 切掉 prompt 部分，只解码新生成的内容
                answer = tokenizer.decode(generated_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            content, reasoning_content, tool_calls = parse_response(answer)
            message = {"role": "assistant", "content": content}
            if reasoning_content:
                message["reasoning_content"] = reasoning_content
            if tool_calls:
                message["tool_calls"] = tool_calls
            return {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "minimind",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if tool_calls else "stop"
                    }
                ]
            }
    except Exception as e:
        # 任何未捕获异常都转成标准 HTTP 500，避免客户端拿到畸形响应
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Server for MiniMind")
    parser.add_argument('--load_from', default='../model', type=str, help="模型加载路径（model=原生torch权重，其他路径=transformers格式）")
    parser.add_argument('--save_dir', default='out', type=str, help="模型权重目录")
    parser.add_argument('--weight', default='full_sft', type=str, help="权重名称前缀（pretrain, full_sft, dpo, reason, ppo_actor, grpo, spo）")
    parser.add_argument('--lora_weight', default='None', type=str, help="LoRA权重名称（None表示不使用，可选：lora_identity, lora_medical）")
    parser.add_argument('--lora_rank', default=16, type=int, help="LoRA rank，需与训练时一致（默认16）")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=8192, type=int, help="最大序列长度")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument('--inference_rope_scaling', default=False, action='store_true', help="启用RoPE位置编码外推（4倍，仅解决位置编码问题）")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="运行设备")
    args = parser.parse_args()
    # device 在此定义，供 init_model 与各请求处理函数通过全局名引用
    device = args.device
    model, tokenizer = init_model(args)
    # host 固定 0.0.0.0：允许局域网/容器外访问；port 8998 需与客户端 base_url 对应
    uvicorn.run(app, host="0.0.0.0", port=8998)

