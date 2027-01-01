"""
模型格式转换工具集，覆盖四条常用转换链路：

    1. convert_torch2transformers_minimind :  MiniMind 原生 .pth  →  自定义架构的 HF 目录（trust_remote_code）
    2. convert_torch2transformers          :  MiniMind 原生 .pth  →  Qwen3 / Qwen3Moe 架构的 HF 目录（生态通用）
    3. convert_transformers2torch          :  HF 目录  →  MiniMind 原生 .pth（回转，便于继续用训练脚本）
    4. convert_merge_base_lora             :  基模 .pth + LoRA .pth  →  合并后的普通 .pth

为什么有两种 transformers 目标格式：
    自定义格式保留 MiniMind 的全部特性但需要 trust_remote_code；
    Qwen3 格式把权重映射到主流架构，可直接被 vLLM / Ollama 等推理框架无感加载，代价是 MoE 权重布局需要额外重排。
"""
import os
import sys
import json

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import transformers
import warnings
from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, merge_lora

warnings.filterwarnings('ignore', category=UserWarning)

def convert_torch2transformers_minimind(torch_path, transformers_path, dtype=torch.float16):
    """
    转成「自定义 MiniMind 架构」的 HF 目录。

    关键点：
        - register_for_auto_class 把自定义类注册进 auto_map，保存后目录里会写入
          "auto_map": {"AutoConfig": ..., "AutoModelForCausalLM": ...}，
          别人 from_pretrained(..., trust_remote_code=True) 就能直接加载；
        - load_state_dict(strict=False)：.pth 里可能缺 buffer 或多出训练期字段，宽松加载即可；
        - safe_serialization=False：不走 safetensors 分片，直接存 .bin，方便老环境读取。
    """
    MiniMindConfig.register_for_auto_class()
    MiniMindForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    lm_model = MiniMindForCausalLM(lm_config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_dict = torch.load(torch_path, map_location=device)
    lm_model.load_state_dict(state_dict, strict=False)
    lm_model = lm_model.to(dtype)  # 转换模型权重精度
    model_params = sum(p.numel() for p in lm_model.parameters() if p.requires_grad)
    print(f'模型参数: {model_params / 1e6} 百万 = {model_params / 1e9} B (Billion)')
    lm_model.save_pretrained(transformers_path, safe_serialization=False)
    tokenizer = AutoTokenizer.from_pretrained('../model/')
    tokenizer.save_pretrained(transformers_path)
    # ======= transformers-5.0的兼容低版本写法 =======
    # 5.x 会写出旧版无法识别的 tokenizer_class / rope_parameters 字段，这里手工改回兼容形态
    if int(transformers.__version__.split('.')[0]) >= 5:
        tokenizer_config_path, config_path = os.path.join(transformers_path, "tokenizer_config.json"), os.path.join(transformers_path, "config.json")
        json.dump({**json.load(open(tokenizer_config_path, 'r', encoding='utf-8')), "tokenizer_class": "PreTrainedTokenizerFast", "extra_special_tokens": {}}, open(tokenizer_config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
        config = json.load(open(config_path, 'r', encoding='utf-8'))
        # 旧版只认 rope_theta + rope_scaling，不认识 5.x 的 rope_parameters，因此平移后删除
        config['rope_theta'] = lm_config.rope_theta; config['rope_scaling'] = None; del config['rope_parameters']
        json.dump(config, open(config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f"模型已保存为 Transformers-MiniMind 格式: {transformers_path}")


# QwenForCausalLM/LlamaForCausalLM结构兼容生态
def convert_torch2transformers(torch_path, transformers_path, dtype=torch.float16):
    """
    转成「Qwen3 / Qwen3Moe 架构」的 HF 目录。

    strict=True 是刻意的：这一步本质是权重名逐个对齐，
    一旦 MiniMind 的层命名与 Qwen3 不一致，就要立刻失败而不是悄悄错位。

    MoE 的额外处理（transformers 5.x）：
        新版 Qwen3Moe 把逐专家的 gate_proj/up_proj/down_proj 合并成 experts.gate_up_proj 与 experts.down_proj，
        因此需要把 [num_experts, ...] 的逐专家权重 cat/stack 成合并张量。
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_dict = torch.load(torch_path, map_location=device)
    # 两套 config 共用的基础字段，保证同名同义
    common_config = {
        "vocab_size": lm_config.vocab_size,
        "bos_token_id": lm_config.bos_token_id,
        "eos_token_id": lm_config.eos_token_id,
        "hidden_size": lm_config.hidden_size,
        "intermediate_size": lm_config.intermediate_size,
        "num_hidden_layers": lm_config.num_hidden_layers,
        "num_attention_heads": lm_config.num_attention_heads,
        "num_key_value_heads": lm_config.num_key_value_heads,
        "head_dim": lm_config.hidden_size // lm_config.num_attention_heads,
        "max_position_embeddings": lm_config.max_position_embeddings,
        "rms_norm_eps": lm_config.rms_norm_eps,
        "rope_theta": lm_config.rope_theta,
        "tie_word_embeddings": lm_config.tie_word_embeddings
    }
    if not lm_config.use_moe:
        # 稠密模型：关掉滑动窗口，行为与 MiniMind 的全注意力一致
        qwen_config = Qwen3Config(
            **common_config, 
            use_sliding_window=False, 
            sliding_window=None
        )
        qwen_model = Qwen3ForCausalLM(qwen_config)
    else:
        # MoE 模型：把专家数量、路由 top-k、专家 FFN 宽度等一并写进 config
        qwen_config = Qwen3MoeConfig(
            **common_config,
            num_experts=lm_config.num_experts,
            num_experts_per_tok=lm_config.num_experts_per_tok,
            moe_intermediate_size=lm_config.moe_intermediate_size,
            norm_topk_prob=lm_config.norm_topk_prob
        )
        qwen_model = Qwen3MoeForCausalLM(qwen_config)
        # ======= transformers-5.0的兼容低版本写法 =======
        if int(transformers.__version__.split('.')[0]) >= 5:
            # 先丢掉旧的逐专家权重，但保留 router 的 gate.weight（新结构的门控仍然是单个 Linear）
            new_sd = {k: v for k, v in state_dict.items() if 'experts.' not in k or 'gate.weight' in k}
            for l in range(lm_config.num_hidden_layers):
                p = f'model.layers.{l}.mlp.experts'
                # gate_up_proj：把 gate 与 up 两个投影在输出维上拼接（dim=1），得到合并权重
                new_sd[f'{p}.gate_up_proj'] = torch.cat([torch.stack([state_dict[f'{p}.{e}.gate_proj.weight'] for e in range(lm_config.num_experts)]), torch.stack([state_dict[f'{p}.{e}.up_proj.weight'] for e in range(lm_config.num_experts)])], dim=1)
                # down_proj：只 stack 不拼接（每个专家一个独立降维矩阵）
                new_sd[f'{p}.down_proj'] = torch.stack([state_dict[f'{p}.{e}.down_proj.weight'] for e in range(lm_config.num_experts)])
            state_dict = new_sd

    qwen_model.load_state_dict(state_dict, strict=True)
    qwen_model = qwen_model.to(dtype)  # 转换模型权重精度
    qwen_model.save_pretrained(transformers_path)
    model_params = sum(p.numel() for p in qwen_model.parameters() if p.requires_grad)
    print(f'模型参数: {model_params / 1e6} 百万 = {model_params / 1e9} B (Billion)')
    tokenizer = AutoTokenizer.from_pretrained('../model/')
    tokenizer.save_pretrained(transformers_path)

    # ======= transformers-5.0的兼容低版本写法 =======
    # 与上一个函数同理：把 5.x 新字段改写成旧版可识别形态，方便老版本 transformers 加载
    if int(transformers.__version__.split('.')[0]) >= 5:
        tokenizer_config_path, config_path = os.path.join(transformers_path, "tokenizer_config.json"), os.path.join(transformers_path, "config.json")
        json.dump({**json.load(open(tokenizer_config_path, 'r', encoding='utf-8')), "tokenizer_class": "PreTrainedTokenizerFast", "extra_special_tokens": {}}, open(tokenizer_config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
        config = json.load(open(config_path, 'r', encoding='utf-8'))
        config['rope_theta'] = lm_config.rope_theta; config['rope_scaling'] = None; del config['rope_parameters']
        json.dump(config, open(config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f"模型已保存为 Transformers 格式: {transformers_path}")


def convert_transformers2torch(transformers_path, torch_path):
    """
    回转：HF 目录 → MiniMind 原生 .pth。

    统一转成 fp16 存盘：训练脚本加载时本就会按 args.dtype 转换，存 fp16 能省一半体积。
    """
    model = AutoModelForCausalLM.from_pretrained(transformers_path, trust_remote_code=True)
    torch.save({k: v.cpu().half() for k, v in model.state_dict().items()}, torch_path)
    print(f"模型已保存为 PyTorch 格式: {torch_path}")


def convert_merge_base_lora(base_torch_path, lora_path, merged_torch_path, lora_rank=16):
    """
    合并基模与 LoRA 增量，得到可以直接当普通模型用的 .pth。

    顺序很重要：先建基模 → 再 apply_lora 插入低秩旁路结构 →
    merge_lora 把 B@A 增量加回原权重并只保留主权重。rank 必须与训练时一致。
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lm_model = MiniMindForCausalLM(lm_config).to(device)
    state_dict = torch.load(base_torch_path, map_location=device)
    lm_model.load_state_dict(state_dict, strict=False)
    apply_lora(lm_model, rank=lora_rank)
    merge_lora(lm_model, lora_path, merged_torch_path)
    print(f"LoRA 已合并并保存为基模结构 PyTorch 格式: {merged_torch_path}")


def convert_jinja_to_json(jinja_path):
    """
    把独立的 .jinja 模板文件转成可粘进 tokenizer_config.json 的 JSON 字符串。

    json.dumps 会统一处理换行与引号转义，比手工拼接安全。
    """
    with open(jinja_path, 'r') as f: template = f.read()
    escaped = json.dumps(template)
    print(f'"chat_template": {escaped}')


def convert_json_to_jinja(json_file_path, output_path):
    """反方向：从 tokenizer_config.json 里取出 chat_template 存成独立的 .jinja 文件，便于阅读与编辑。"""
    with open(json_file_path, 'r') as f: config = json.load(f)
    template = config['chat_template']
    with open(output_path, 'w') as f: f.write(template)
    print(f"模板已保存为 jinja 文件: {output_path}")


if __name__ == '__main__':
    # 这里的 lm_config 必须与待转换权重完全一致（层数 / 维度 / 是否 MoE），否则 strict 加载会失败
    lm_config = MiniMindConfig(hidden_size=768, num_hidden_layers=8, max_seq_len=8192, use_moe=False)

    # convert torch to transformers
    torch_path = f"../out/full_sft_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth"
    transformers_path = '../minimind-3'
    convert_torch2transformers(torch_path, transformers_path)

    # 以下三种转换按需解除注释使用：
    # # merge lora
    # base_torch_path = f"../out/full_sft_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth"
    # lora_path = f"../out/lora_identity_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth"
    # merged_torch_path = f"../out/merge_identity_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth"
    # convert_merge_base_lora(base_torch_path, lora_path, merged_torch_path)

    # convert_transformers2torch(transformers_path, torch_path)
    # convert_json_to_jinja('../model/tokenizer_config.json', '../model/chat_template.jinja')
    # convert_jinja_to_json('../model/chat_template.jinja')

