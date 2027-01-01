"""
本地推理与对话脚本：加载训练好的权重，跑「自动测试」或「手动聊天」。

两种加载路径（由 --load_from 自动判断）：
    --load_from model（默认，目录名恰好是 model）→ 走 MiniMind 原生 .pth：
        用 --weight/--hidden_size/--num_hidden_layers/--use_moe 拼出权重文件名，
        strict=True 加载，可选再叠加一个 LoRA 权重；
    其它路径 → 当作文本已转换好的 HF 目录，trust_remote_code 方式加载。

其它值得注意的点：
    - --inference_rope_scaling 开启 4 倍 RoPE 外推，只解决「位置编码失效」，不等于模型真的会读长文；
    - --open_thinking 控制是否在 chat template 里插入思考开关；
    - 每轮随机播种（setup_seed），让同一问题多次运行有不同采样；
    - --historys 必须为偶数（一问一答成对），否则上下文里会出现角色错位。
"""
import os
import time
import argparse
import random
import warnings
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import *
from trainer.trainer_utils import setup_seed, get_model_params
warnings.filterwarnings('ignore')

def init_model(args):
    """
    按 args 加载模型与分词器，返回 (model, tokenizer)，模型已切到 eval 模式并放到目标设备。

    分支依据：如果 --load_from 的目录名就是 'model'，认为用户想加载仓库里的原生权重；
    否则认为该路径是已经转换好的 transformers 目录。
    """
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    if os.path.basename(os.path.normpath(args.load_from)) == 'model':
        # 原生权重：配置必须与训练时一致，否则 strict 加载会因为形状不匹配直接报错
        model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_hidden_layers,
            use_moe=bool(args.use_moe),
            inference_rope_scaling=args.inference_rope_scaling
        ))
        moe_suffix = '_moe' if args.use_moe else ''
        ckp = os.path.join(args.save_dir, f'{args.weight}_{args.hidden_size}{moe_suffix}.pth')
        model.load_state_dict(torch.load(ckp, map_location=args.device), strict=True)
        if args.lora_weight != 'None':
            # LoRA：先按训练时的 rank 插入旁路结构，再把增量权重灌进去
            apply_lora(model, rank=args.lora_rank)
            load_lora(model, os.path.join(args.save_dir, f'{args.lora_weight}_{args.hidden_size}{moe_suffix}.pth'))
    else:
        # HF 目录：自定义架构通过 auto_map 注册，需 trust_remote_code
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    get_model_params(model, model.config)
    # 只在 CUDA 上转 half：CPU 上 fp16 部分算子不支持，会变慢甚至报错
    if torch.device(args.device).type == 'cuda': model = model.half()
    return model.eval().to(args.device), tokenizer

def main():
    parser = argparse.ArgumentParser(description="MiniMind模型推理与对话")
    parser.add_argument('--load_from', default='model', type=str, help="模型加载路径（model=原生torch权重，其他路径=transformers格式）")
    parser.add_argument('--save_dir', default='out', type=str, help="模型权重目录")
    parser.add_argument('--weight', default='full_sft', type=str, help="权重名称前缀（pretrain, full_sft, rlhf, reason, ppo_actor, grpo, spo）")
    parser.add_argument('--lora_weight', default='None', type=str, help="LoRA权重名称（None表示不使用，可选：lora_identity, lora_medical）")
    parser.add_argument('--lora_rank', default=16, type=int, help="LoRA rank，需与训练时一致（默认16）")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument('--inference_rope_scaling', default=False, action='store_true', help="启用RoPE位置编码外推（4倍，仅解决位置编码问题）")
    parser.add_argument('--max_new_tokens', default=8192, type=int, help="最大生成长度（注意：并非模型实际长文本能力）")
    parser.add_argument('--temperature', default=0.85, type=float, help="生成温度，控制随机性（0-1，越大越随机）")
    parser.add_argument('--top_p', default=0.95, type=float, help="nucleus采样阈值（0-1）")
    parser.add_argument('--open_thinking', default=0, type=int, help="是否开启自适应思考（0=否，1=是）")
    parser.add_argument('--historys', default=0, type=int, help="携带历史对话轮数（需为偶数，0表示不携带历史）")
    parser.add_argument('--show_speed', default=1, type=int, help="显示decode速度（tokens/s）")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="运行设备")
    args = parser.parse_args()
    
    # 自动测试用的固定问题集：覆盖常识、代码、解释、建议、科普等多种题型
    prompts = [
        '你有什么特长？',
        '为什么天空是蓝色的',
        '请用Python写一个计算斐波那契数列的函数',
        '解释一下"光合作用"的基本过程',
        '如果明天下雨，我应该如何出门',
        '比较一下猫和狗作为宠物的优缺点',
        '解释什么是机器学习',
        '推荐一些中国的美食'
    ]
    
    conversation = []
    model, tokenizer = init_model(args)
    input_mode = int(input('[0] 自动测试\n[1] 手动输入\n'))
    # TextStreamer：边生成边打印；skip_prompt 只显示新内容，skip_special_tokens 过滤 <|im_end|> 之类的标记
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    # 自动模式遍历内置问题；手动模式下 iter(callable, sentinel) 会在读到空行时结束循环
    prompt_iter = prompts if input_mode == 0 else iter(lambda: input('💬: '), '')
    for prompt in prompt_iter:
        # 每轮换种子：避免同一问题在多次运行中得到完全一样的输出
        setup_seed(random.randint(0, 31415926))
        if input_mode == 0: print(f'💬: {prompt}')
        # 只保留最近 N 轮历史（N 按条计，因此需要是偶数），0 则完全不带历史
        conversation = conversation[-args.historys:] if args.historys else []
        conversation.append({"role": "user", "content": prompt})
        if 'pretrain' in args.weight:
            # 基座模型没学过对话模板，直接「bos + 原文」做续写式生成
            inputs = tokenizer.bos_token + prompt
        else:
            # 指令/对齐模型走标准 chat template；open_thinking 决定模板是否引导思考
            inputs = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True, open_thinking=bool(args.open_thinking))
        
        inputs = tokenizer(inputs, return_tensors="pt", truncation=True).to(args.device)

        print('🧠: ', end='')
        st = time.time()
        generated_ids = model.generate(
            inputs=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            max_new_tokens=args.max_new_tokens, do_sample=True, streamer=streamer,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            top_p=args.top_p, temperature=args.temperature, repetition_penalty=1
        )
        # 解码时切掉输入部分，只保留新生成的 token
        response = tokenizer.decode(generated_ids[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
        # 把回答写回历史，供下一轮携带（人工输入模式下就是多轮对话）
        conversation.append({"role": "assistant", "content": response})
        gen_tokens = len(generated_ids[0]) - len(inputs["input_ids"][0])
        print(f'\n[Speed]: {gen_tokens / (time.time() - st):.2f} tokens/s\n\n') if args.show_speed else print('\n\n')

if __name__ == "__main__":
    # Ctrl+C / 输入流结束都视为正常退出，不打印异常堆栈
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print()
