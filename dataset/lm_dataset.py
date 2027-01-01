"""
Minimind 的各个训练阶段对应的 Dataset 实现。

各阶段数据形态不同，因此这里按「阶段」而不是按「文件格式」来组织：
    PretrainDataset   —— 预训练：纯文本续写，整段文本都算损失
    SFTDataset        —— 全参/LoRA 微调：多轮对话，只对 assistant 回复算损失
    DPODataset        —— 偏好对齐：chosen / rejected 成对样本，带回复段掩码
    RLAIFDataset      —— 强化学习（GRPO/PPO）：只给提示，答案由模型采样
    AgentRLDataset    —— 智能体强化学习：多轮工具调用轨迹，附标准答案 gt

公共约定：
    - 输入一律右填充到固定 max_length，保证同一个 batch 内形状一致；
    - 监督信号用 -100 表示「不计损失」（交叉熵的 ignore_index）；
    - 所有样本返回 torch.long 张量，可直接 collate 成 batch。

文件结构（自上而下）：
    1. pre_processing_chat / post_processing_chat —— 对话级数据增强（加 system、去空思考）
    2. PretrainDataset / SFTDataset / DPODataset / RLAIFDataset / AgentRLDataset
"""
from torch.utils.data import Dataset
import torch
import json
import os
import random
from datasets import load_dataset, Features, Sequence, Value
# 关掉 HF tokenizers 的多进程并行，避免 DataLoader 多 worker 时出现 fork 警告/死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def pre_processing_chat(conversations, add_system_ratio=0.2):
    """
    对话预处理：按概率给没有 system 的样本补一条系统提示。

    补 system 是一种数据增强：让模型见过「有/无系统提示」两种形态，
    推理时无论调用方传不传 system 都能正常工作。

    参数：
        add_system_ratio  补 system 的概率（默认 20%）
    返回：
        处理后的 conversations 列表
    """
    # tool use 数据完整保留不做处理
    # 带工具定义的多轮轨迹对格式极敏感（工具描述必须原样保留），因此直接放行
    if any(conv.get('tools') for conv in conversations): return conversations

    # 中英文各若干条系统提示，随机挑选，避免模型只记住某一个固定前缀
    SYSTEM_PROMPTS = [
        "你是一个知识丰富的AI，尽力为用户提供准确的信息。",
        "你是minimind，一个小巧但有用的语言模型。",
        "你是一个专业的AI助手，请提供有价值的回答。",
        "你是minimind，请尽力帮助用户解决问题。",
        "你是一个可靠的AI，请给出准确的回答。",
        "You are a helpful AI assistant.",
        "You are minimind, a lightweight intelligent assistant.",
        "You are a friendly chatbot. Please answer the user's questions carefully.",
        "You are a knowledgeable AI. Try your best to provide accurate information.",
        "You are minimind, a small but useful language model."
    ]
    # 概率性添加system
    # 仅当首条消息不是 system 时才补，避免出现两个 system
    if conversations[0].get('role') != 'system':
        if random.random() < add_system_ratio:
            return [{'role': 'system', 'content': random.choice(SYSTEM_PROMPTS)}] + conversations
    return conversations

def post_processing_chat(prompt_content, empty_think_ratio=0.2, remove_empty_think=None):
    """
    后处理：以一定概率删掉「空的思考块」<think>\\n\\n</think>。

    空的思考块来自「模型输出过 thinking 格式但这次没思考」的样本，
    保留会让模型学到「先开思考标签再什么都不写」的坏习惯，所以随机丢弃一部分。

    参数：
        empty_think_ratio    保留空思考块的概率上限（默认 20%）
        remove_empty_think   显式指定删或不删；为 None 时才按概率随机决定
    """
    # 以80%概率移除空思考标签
    if '<think>\n\n</think>\n\n' in prompt_content:
        if remove_empty_think is None:
            # random.random() > 0.2 → 约 80% 概率删除
            remove_empty_think = random.random() > empty_think_ratio
        if remove_empty_think:
            prompt_content = prompt_content.replace('<think>\n\n</think>\n\n', '')
    return prompt_content

class PretrainDataset(Dataset):
    """
    预训练数据集：一行一个 JSON，字段 text 即原始语料。

    处理要点：
        - 不加特殊 token 直接分词（避免句中插入 BOS/EOS）；
        - 头尾各加一个 BOS/EOS，长度上限预留 2 个位置；
        - 填充位置的标签置 -100，不计入损失（否则模型会学着预测 padding）。
    """
    def __init__(self, data_path, tokenizer, max_length=512):
        """用 HF datasets 流式读取 json/jsonl，split='train' 即全部数据。"""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = load_dataset('json', data_files=data_path, split='train')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        """返回 (input_ids, labels)，两者同长；labels 在 padding 处为 -100。"""
        sample = self.samples[index]
        # 预留 2 个位置给 BOS/EOS，因此正文最长 max_length - 2
        tokens = self.tokenizer(str(sample['text']), add_special_tokens=False, max_length=self.max_length - 2, truncation=True).input_ids
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        real_len = len(tokens)
        # 右填充到固定长度
        input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        # 因果语言建模的标签就是输入本身（模型内部再左移一位对齐）
        labels = input_ids.clone()
        # 按「位置」掩码填充段，不能按「值」掩码：本 tokenizer 的 pad 与 unk 同为 <|endoftext|>（id 0），
        # 按值掩码会把词表外字符（生僻字/emoji）的标签一并抹掉，模型永远学不会这些 token
        labels[real_len:] = -100
        return input_ids, labels


class SFTDataset(Dataset):
    """
    监督微调数据集：多轮对话，只对 assistant 回复段计算损失。

    关键设计：
        - 用 tokenizer.apply_chat_template 渲染对话，保证训练与推理的模板完全一致；
        - 用「BOS + 'assistant\\n'」到「EOS + '\\n'」的 token 序列定位回复段，
          只把这些位置的标签保留，其余（用户提问、系统提示、填充）全为 -100；
        - 因为工具调用轨迹里 tool_calls 与 tools 可能是 JSON 字符串，先还原成对象再交给模板。
    """
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        """features 显式声明字段类型，避免 datasets 推断出嵌套结构导致报错。"""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        features = Features({'conversations': [{'role': Value('string'), 'content': Value('string'), 'reasoning_content': Value('string'), 'tools': Value('string'), 'tool_calls': Value('string')}]})
        self.samples = load_dataset('json', data_files=jsonl_path, split='train', features=features)
        # 回复段的起止标记：模板里 assistant 内容紧跟在 "<bos>assistant\n" 之后，以 "<eos>\n" 结束
        # 存成 token 序列（而非字符串）是为了在 token 层面精确切片，避免字符串边界误判
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        """把对话列表渲染成纯文本（不 tokenize），并恢复被序列化成字符串的 tools/tool_calls。"""
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            # tools 定义挂在 system 消息上，需要单独取出来交给模板的 tools 参数
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            # tool_calls 在 jsonl 里常被存成字符串，这里还原成结构后模板才能正确渲染
            if message.get("tool_calls") and isinstance(message["tool_calls"], str):
                message["tool_calls"] = json.loads(message["tool_calls"])
            messages.append(message)
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            # 训练时不需要「请回答」的生成前缀，因为回复本身就在序列里
            add_generation_prompt=False,
            tools=tools
        )

    def generate_labels(self, input_ids):
        """
        扫描整条 token 序列，把每个回复段的标签置为原文 token，其余置 -100。

        算法：找到 bos_id 的位置 → 从其后开始向后找 eos_id → 把 [start, end+len(eos)) 区间标记为有效标签
              → 跳过整个回复段继续找下一个，避免同一段被重复处理。
        """
        labels = [-100] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                # 向后找到本段回复结束位置（eos_id 的起点）
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                # 把回复正文连同结束符一起纳入监督，并裁剪到 max_length 以内
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    labels[j] = input_ids[j]
                # 跳到下一段（若已到末尾则直接结束循环）
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return labels

    def __getitem__(self, index):
        """完整流程：取样本 → 数据增强 → 渲染模板 → 截断填充 → 生成标签。"""
        sample = self.samples[index]
        conversations = pre_processing_chat(sample['conversations'])
        prompt = self.create_chat_prompt(conversations)
        prompt = post_processing_chat(prompt)
        # 截断到 max_length 后右填充
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        labels = self.generate_labels(input_ids)
        # # === 调试打印 ===
        # print(f"\n--- Sample {index} ---")
        # for i, (x, y) in enumerate(zip(input_ids[:-1], labels[1:])):
        #     print(f"{i:3d}: X={self.tokenizer.decode([x])!r:16s} ---> Y={self.tokenizer.decode([input_ids[i+1]])!r:16s} label={y}")
        # # ================
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


class DPODataset(Dataset):
    """
    偏好对齐（DPO）数据集：每条样本含 chosen / rejected 两条完整对话。

    与 SFTDataset 的差别：
        - 输出 6 个张量而不是 2 个，chosen 与 rejected 各自前移一位成 (x, y)，
          保证模型看到的是「前一个 token → 下一个 token」的预测任务；
        - 掩码用 0/1 的 loss_mask 而非 -100 标签，DPO 需要按回复段单独求 logprob。
    """
    def __init__(self, file_path, tokenizer, max_length=4096):
        """max_length 给到 4096，因为 DPO 样本通常包含较长对话与被拒回答。"""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        # 没有 pad token 时退化用 0，避免 tokenizer.pad_token_id 为 None 时报错
        self.padding = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids
        self.samples = load_dataset('json', data_files=file_path, split='train')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        """返回 chosen 与 rejected 两路的 (x, y, mask)，供 DPO 损失成对使用。"""
        sample = self.samples[index]
        chosen = sample['chosen']  # 是一个 list，里面包含若干 {role, content}
        rejected = sample['rejected']  # 同上
        # 两条对话都必须完整渲染（不追加生成前缀），才能与训练时的上下文对齐
        chosen_prompt = self.tokenizer.apply_chat_template(
            chosen, tokenize=False, add_generation_prompt=False
        )

        rejected_prompt = self.tokenizer.apply_chat_template(
            rejected, tokenize=False, add_generation_prompt=False
        )
        # 同一对样本共用同一个「是否删空思考」的决定，保证两条只差在回答内容本身，不引入无关噪声
        remove_empty_think = random.random() > 0.2
        chosen_prompt = post_processing_chat(chosen_prompt, remove_empty_think=remove_empty_think)
        rejected_prompt = post_processing_chat(rejected_prompt, remove_empty_think=remove_empty_think)
        # padding='max_length' 让两条都严格等长，方便后续逐位置相减
        chosen_encoding = self.tokenizer(
            chosen_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )
        rejected_encoding = self.tokenizer(
            rejected_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )

        chosen_input_ids = chosen_encoding['input_ids']
        chosen_loss_mask = self.generate_loss_mask(chosen_input_ids)

        rejected_input_ids = rejected_encoding['input_ids']
        rejected_loss_mask = self.generate_loss_mask(rejected_input_ids)
        # 输入与标签错开一位：x 是 [0:-1]，y 是 [1:]，掩码同步错开
        x_chosen = torch.tensor(chosen_input_ids[:-1], dtype=torch.long)
        y_chosen = torch.tensor(chosen_input_ids[1:], dtype=torch.long)
        mask_chosen = torch.tensor(chosen_loss_mask[1:], dtype=torch.long)
        x_rejected = torch.tensor(rejected_input_ids[:-1], dtype=torch.long)
        y_rejected = torch.tensor(rejected_input_ids[1:], dtype=torch.long)
        mask_rejected = torch.tensor(rejected_loss_mask[1:], dtype=torch.long)

        return {
            'x_chosen': x_chosen,
            'y_chosen': y_chosen,
            'mask_chosen': mask_chosen,
            'x_rejected': x_rejected,
            'y_rejected': y_rejected,
            'mask_rejected': mask_rejected
        }

    def generate_loss_mask(self, input_ids):
        """
        生成 0/1 掩码：回复段为 1，其余为 0。

        逻辑与 SFTDataset.generate_labels 完全一致，只是输出形态换成 0/1，
        因为 DPO 需要「按位置取 logprob 再求平均」，用 0/1 更适合做分母求和。
        """
        loss_mask = [0] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    loss_mask[j] = 1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask


class RLAIFDataset(Dataset):
    """
    强化学习数据集：只产出「提示」，answer 恒为空。

    原因：RL 阶段（GRPO/PPO）的答案由模型在线采样得到，数据集只负责提供输入上下文；
    这里返回空字符串是为了保持与 SFT 阶段相同的字段口径，便于复用同一条数据管线。
    """
    def __init__(self, jsonl_path, tokenizer, max_length=1024, thinking_ratio=0.5):
        """thinking_ratio 控制带思考前缀的采样比例，让模型同时见过两种模式。"""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.thinking_ratio = thinking_ratio  # 按概率开启 thinking
        self.samples = load_dataset('json', data_files=jsonl_path, split='train')
        # RL 阶段模板不同：assistant 后不带换行，因此起止标记也跟着调整
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        """
        只渲染「提示部分」：丢掉最后一条（即标准答案），并加上生成前缀，
        让模型从 assistant 的位置开始自己续写。
        """
        conversations = pre_processing_chat(conversations)
        # 按概率决定这次是否带 <think> 前缀
        use_thinking = random.random() < self.thinking_ratio
        return self.tokenizer.apply_chat_template(
            conversations[:-1],
            tokenize=False,
            open_thinking=use_thinking,
            add_generation_prompt=True
        )
    def __getitem__(self, index):
        """返回 {'prompt', 'answer'}，answer 固定为空串（由 rollout 现场生成）。"""
        sample = self.samples[index]
        prompt = self.create_chat_prompt(sample['conversations'])

        return {
            'prompt': prompt,
            'answer': ""
        }

class AgentRLDataset(Dataset):
    """
    智能体强化学习数据集：多轮「工具调用」轨迹。

    与 RLAIFDataset 的差别：
        - 不做 chat template 渲染，而是把原始 messages 与 tools 一起交给上层环境，
          由环境在每轮交互中动态构造提示（因为工具结果要回填到对话里）；
        - 额外提供 gt（标准答案/目标），供奖励函数判定轨迹是否达成目标。
    """
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        """逐行读取 jsonl（不用 datasets，保持字段原样，避免嵌套结构被强制转换）。"""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.samples.append(json.loads(line.strip()))

    def __len__(self):
        return len(self.samples)

    def parse_conversations(self, conversations):
        """
        把对话拆成 (提示消息, 工具定义)。

        去掉最后一条消息（通常是被模仿的目标回复），只保留需要模型接续的上下文；
        工具定义从 system 消息里取出，字符串形式则先反序列化。
        """
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            messages.append(message)
        return messages[:-1], tools

    def __getitem__(self, index):
        """返回 {'messages', 'tools', 'gt'}，交由 rollout 环境逐轮展开。"""
        sample = self.samples[index]
        messages, tools = self.parse_conversations(sample['conversations'])
        return {'messages': messages, 'tools': tools, 'gt': sample['gt']}


if __name__ == "__main__":
    # 本文件只提供数据集定义，不单独运行
    pass
