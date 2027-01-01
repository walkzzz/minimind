"""
# 如果使用sglang加速，需通过以下命令首先启动（transformers格式）模型：
python -m sglang.launch_server --model-path ./minimind-3 --attention-backend triton --host 0.0.0.0 --port 8998

采样（rollout）引擎层：把「给定 prompt 采样出若干回答并记录 logprob」这件事做成可插拔的接口。

为什么要抽象成引擎：
    GRPO/PPO 的训练循环只关心「拿到 RolloutResult」，不关心回答是本地生成还是外部服务生成。
    因此只要接口一致，就可以在「原生 torch 采样（简单但慢）」与「SGLang 服务采样（快但要起服务）」
    之间切换，训练代码一行都不用改。

两类实现的取舍：
    TorchRolloutEngine   —— 与训练共用同一张卡上的同一份权重，没有同步延迟，但采样速度慢；
    SGLangRolloutEngine  —— 通过 HTTP 调外部推理服务，采样快，代价是每次更新参数都要落盘并通知服务重载。

统一约定（见 RolloutResult）：
    output_ids       整条序列（prompt + 回答），[B*G, P+R]
    completion_ids   只有回答部分，[B*G, R]
    per_token_logps  回答段每个 token 的 logprob（采样时刻的值），[B*G, R]
    completions      回答的纯文本
    prompt_lens      每条序列的 prompt 长度（左填充后各序列不同，需逐条记录）
    completion_mask  回答段的有效位掩码（1 有效 / 0 填充）
"""
import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import requests
import torch
import torch.distributed as dist
from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass
from typing import List, Optional, Tuple
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer


# ===== 计算每个 token 的 logprob =====
def compute_per_token_logps(model, input_ids: Tensor, n_keep: int, attention_mask: Optional[Tensor] = None) -> Tensor:
    """
    取「最后 n_keep 个 token」的 logprob。

    参数：
        input_ids       整条序列 [B, P+R]
        n_keep          要取多少个 token（即回答段长度 R）
        attention_mask  完整序列的掩码（含回答段）
    返回：
        [B, n_keep] 的对数概率

    实现要点：
        - logits_to_keep=n_keep+1：只算最后 R+1 个位置的 logits，省显存；
        - 去掉最后一个 logits（[:, :-1]），使其与「预测下一个 token」的目标逐位对齐；
        - 逐行处理而不整体 gather：因为每条序列要取的 ids_row 不同（左填充导致起点不同），
          逐行写法更直观，代价是 B 次循环（B 通常很小）。
    """
    # 没有要取的 token 直接返回空张量，避免后续 stack 报错
    if n_keep <= 0:
        return input_ids.new_empty((input_ids.size(0), 0), dtype=torch.float32)
    # 剥掉 DDP 包装：采样阶段不需要梯度同步逻辑
    unwrapped = model.module if isinstance(model, DistributedDataParallel) else model
    # inference tensor 不能直接参与带梯度的计算，需要先 clone 成普通张量
    input_ids = input_ids.detach().clone() if input_ids.is_inference() else input_ids
    logits = unwrapped(input_ids, attention_mask=attention_mask, logits_to_keep=n_keep + 1).logits[:, :-1, :]
    per_token_logps = []
    # 逐条序列：用 gather 取出「实际生成的那个 token」的概率
    for logits_row, ids_row in zip(logits, input_ids[:, -n_keep:]):
        ids_row = ids_row.detach().clone() if ids_row.is_inference() else ids_row
        per_token_logps.append(
            torch.gather(logits_row.log_softmax(dim=-1), 1, ids_row.unsqueeze(1)).squeeze(1)
        )
    return torch.stack(per_token_logps)


# ===== Rollout 结果 =====
@dataclass
class RolloutResult:
    """
    一次采样的完整结果，是训练循环与引擎之间的唯一契约。

    字段含义见文件头注释。用 dataclass 而非字典，是为了让字段拼写错误在取用时立刻报错。
    """
    output_ids: Tensor
    completion_ids: Tensor
    per_token_logps: Tensor
    completions: List[str]
    prompt_lens: Tensor
    completion_mask: Tensor


# ===== Rollout 引擎抽象基类 =====
class RolloutEngine(ABC):
    """
    采样引擎接口：只要求两个能力。

        rollout       给定 prompt 采样 G 条回答，返回 RolloutResult
        update_policy 训练侧更新权重后，把新权重交给引擎（本地引擎只需换引用）

    子类必须实现这两个方法；tokenizer 由子类在构造时填充。
    """
    tokenizer = None
    
    @abstractmethod
    def rollout(self, prompt_ids: Tensor, attention_mask: Tensor, num_generations: int, max_new_tokens: int, temperature: float = 0.8) -> RolloutResult:
        pass
    
    @abstractmethod
    def update_policy(self, model: torch.nn.Module):
        pass


# ===== PyTorch 原生推理引擎 =====
class TorchRolloutEngine(RolloutEngine):
    """
    本地采样引擎：直接调用模型自带的 generate。

    优点：零额外进程、零参数同步延迟；缺点：采样与训练抢同一张卡，吞吐低。
    注意：这里用 repeat_interleave 而不是 repeat，保证「同一 prompt 的 G 条回答连续排列」，
          训练侧按 prompt 分组做优势归一化时依赖这个顺序。
    """
    def __init__(self, policy_model: torch.nn.Module, tokenizer, device: str = "cuda", autocast_ctx=None):
        self.policy_model = policy_model
        self.tokenizer = tokenizer
        self.device = device
        # 采样时沿用训练侧配置的混合精度上下文
        self.autocast_ctx = autocast_ctx
    
    def rollout(self, prompt_ids: Tensor, attention_mask: Tensor, num_generations: int, max_new_tokens: int, temperature: float = 0.8) -> RolloutResult:
        # 剥掉 DDP 外壳：采样不需要跨卡同步
        model = self.policy_model.module if isinstance(self.policy_model, DistributedDataParallel) else self.policy_model
        ctx = self.autocast_ctx if self.autocast_ctx else nullcontext()
        # 采样不需要梯度
        with torch.no_grad(), ctx:
            output_ids = model.generate(
                # 每个 prompt 复制 G 份，并保持「同组连续」
                input_ids=prompt_ids.repeat_interleave(num_generations, dim=0),
                attention_mask=attention_mask.repeat_interleave(num_generations, dim=0),
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                num_return_sequences=1,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            ).clone()  # [B*num_gen, P+R]
            # prompt 长度取「补位后」的宽度，这样按列切分就能拿到回答段
            prompt_len = prompt_ids.size(1)
            completion_ids = output_ids[:, prompt_len:]  # [B*num_gen, R]
            # 完整掩码 = prompt 的原始掩码 + 回答段全 1（回答段里真正的填充由 completion_mask 再处理）
            full_mask = torch.cat([attention_mask.repeat_interleave(num_generations, dim=0), attention_mask.new_ones(output_ids.size(0), completion_ids.size(1))], dim=1)
            # 记录采样时刻的 logprob：这是 PPO 比值里的「旧策略」项
            per_token_logps = compute_per_token_logps(self.policy_model, output_ids, completion_ids.size(1), attention_mask=full_mask)
        # skip_special_tokens=True：算奖励时只看正文，不含 eos 等标记
        completions = self.tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        return RolloutResult(output_ids, completion_ids, per_token_logps, completions,
                             prompt_ids.new_full((output_ids.size(0),), prompt_len),
                             # 本地引擎不裁剪 eos 之后的位，先全部视为有效（训练侧会按 eos 再收敛一次）
                             attention_mask.new_ones(output_ids.size(0), completion_ids.size(1)))
    
    def update_policy(self, model: torch.nn.Module):
        """本地引擎只需替换引用，下一次采样立刻用上新权重。"""
        self.policy_model = model


# ===== SGLang HTTP API 推理引擎 =====
class SGLangRolloutEngine(RolloutEngine):
    """
    外部 SGLang 服务采样引擎。

    工作方式：
        - 采样：把 token id 列表 POST 到 /generate，要求 return_logprob=True；
        - 同步：训练侧更新参数后，先把权重 save_pretrained 到共享目录，
                再调 /update_weights_from_disk 让服务重载（因此训练与推理必须是同一台/共享盘）。
    相比本地引擎，多了一层「磁盘落盘 + HTTP 调用」的故障面，所以 update_policy 里做了完整容错与多卡对齐。
    """
    def __init__(self, base_url: str, model_path: str, shared_ckpt_path: str = "./sglang_ckpt", timeout: int = 120):
        # 去掉结尾斜杠，避免拼出 //generate 这类路径
        self.base_url = base_url.rstrip('/')
        self.shared_ckpt_path = shared_ckpt_path
        self.timeout = timeout
        # 采样返回的是 token id，解码与特殊 token 判定都依赖训练侧同一个 tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.http = requests
    
    def rollout(self, prompt_ids: Tensor, attention_mask: Tensor, num_generations: int, max_new_tokens: int, temperature: float = 0.8) -> RolloutResult:
        # 去除左侧 padding tokens，只保留有效 token
        # 服务端不接受左填充：它按「给定 ids 续写」处理，填充会污染上下文
        input_ids_list = []
        for ids, mask in zip(prompt_ids, attention_mask):
            valid_ids = ids[mask.bool()].tolist()
            input_ids_list.append(valid_ids)
        # 每个 prompt 复制 G 份，保持同组连续
        all_input_ids = [ids for ids in input_ids_list for _ in range(num_generations)]
        
        payload = {
            "input_ids": all_input_ids,
            "sampling_params": {
                "temperature": temperature,
                "max_new_tokens": max_new_tokens,
                # 让服务在 eos 处停止，避免每个请求都跑满 max_new_tokens
                "stop_token_ids": [self.tokenizer.eos_token_id] if self.tokenizer.eos_token_id else [],
            },
            # 必须返回 logprob：PPO 比值需要「采样时策略」的对数概率
            "return_logprob": True,
        }
        
        resp = self.http.post(f"{self.base_url}/generate", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        
        results = resp.json()
        # 只请求一条时部分版本返回单个对象而非列表，这里统一成列表
        if not isinstance(results, list):
            results = [results]
        
        all_output_ids, all_completion_ids, all_logprobs = [], [], []
        completions = []
        
        for i, result in enumerate(results):
            meta = result.get("meta_info", {})
            # 兼容两种返回位置：老的顶级 output_ids 与新的 meta_info.output_ids
            completion_ids = meta.get("output_ids", result.get("output_ids", []))
            raw_logprobs = meta.get("output_token_logprobs", [])
            
            # 不同 sglang 版本里每个 logprob 可能是 [值, id] 二元组，也可能直接是数值，这里统一取数值
            logprobs = []
            for item in raw_logprobs:
                if isinstance(item, (list, tuple)) and len(item) >= 1:
                    logprobs.append(item[0])
                elif isinstance(item, (int, float)):
                    logprobs.append(item)
            
            # 长度对齐：服务端偶尔少给（前几个 token 无 logprob）或多给（含 prompt 尾部），
            # 少的用 0 在左侧补齐（等价于「无信息」），多的从左侧截断保留尾部
            if len(logprobs) < len(completion_ids):
                logprobs = [0.0] * (len(completion_ids) - len(logprobs)) + logprobs
            elif len(logprobs) > len(completion_ids):
                logprobs = logprobs[-len(completion_ids):] if completion_ids else []
            prompt = all_input_ids[i]
            full_output = prompt + completion_ids
            all_output_ids.append(full_output)
            all_completion_ids.append(completion_ids)
            all_logprobs.append(logprobs)
            completions.append(self.tokenizer.decode(completion_ids, skip_special_tokens=True))
        
        device = prompt_ids.device
        # 按本批次最长的一条对齐长度（变长 batch 必须右侧补齐成矩阵）
        max_comp_len = max(1, max(len(ids) for ids in all_completion_ids))
        max_out_len = max(len(ids) for ids in all_input_ids) + max_comp_len
        
        def pad_to_tensor(seqs, max_len, pad_val=0):
            """把变长 list 右侧补齐后转成张量，pad 值可按用途区分（id 用 pad_id，logprob 用 0.0）。"""
            return torch.tensor([s + [pad_val] * (max_len - len(s)) for s in seqs], device=device)
        
        pad_id = self.tokenizer.pad_token_id
        return RolloutResult(
            output_ids=pad_to_tensor(all_output_ids, max_out_len, pad_val=pad_id),
            completion_ids=pad_to_tensor(all_completion_ids, max_comp_len, pad_val=pad_id),
            # logprob 的填充值是 0.0（对数概率为 0 即概率为 1，配合 mask 不会被用到）
            per_token_logps=pad_to_tensor(all_logprobs, max_comp_len, pad_val=0.0),
            completions=completions,
            prompt_lens=torch.tensor([len(ids) for ids in all_input_ids], device=device),
            # 回答段的 1/0 掩码：真实长度内为 1，补齐部分为 0
            completion_mask=torch.tensor([[1] * len(ids) + [0] * (max_comp_len - len(ids)) for ids in all_completion_ids], device=device),
        )
    
    def update_policy(self, model: torch.nn.Module):
        """
        把训练侧最新权重同步给 SGLang 服务。

        步骤：主进程落盘权重 → POST /update_weights_from_disk → 广播成功与否 → 任一 rank 失败则抛错。
        """
        ok = True
        # 只让 rank 0 执行落盘与 HTTP 调用：多个进程同时写同一目录会互相破坏文件
        if not dist.is_initialized() or dist.get_rank() == 0:
            try:
                unwrapped = model.module if isinstance(model, DistributedDataParallel) else model
                unwrapped = getattr(unwrapped, '_orig_mod', unwrapped)
                abs_path = os.path.abspath(self.shared_ckpt_path)
                # 存 half 权重：服务端推理不需要 fp32，且体积减半能显著加快重载
                state_dict = {k: v.detach().half().cpu() for k, v in unwrapped.state_dict().items()}
                # safe_serialization=False：走老式 pickle 格式，兼容更多 sglang 版本
                unwrapped.save_pretrained(abs_path, state_dict=state_dict, safe_serialization=False)
                # tokenizer 一起写：服务重载时会重新读取该目录
                self.tokenizer.save_pretrained(abs_path)
                resp = self.http.post(f"{self.base_url}/update_weights_from_disk", json={"model_path": abs_path}, timeout=self.timeout)
                if resp.status_code != 200: print(f"[SGLANG WARNING] update_weights 失败: {resp.status_code}, {resp.text}")
                ok = resp.status_code == 200
            except Exception as e:
                print(f"[SGLANG WARNING] update_weights 异常: {e}"); ok = False
        # 多卡时把 rank 0 的结果广播出去，保证所有 rank 对「是否同步成功」判断一致
        if dist.is_initialized():
            ok_t = torch.tensor(int(ok), device=next(model.parameters()).device)
            dist.broadcast(ok_t, src=0); dist.barrier(); ok = bool(ok_t.item())
        # 同步失败必须立刻停：否则后续采样用的是旧权重，训练数据与策略不一致，损失会莫名发散
        if not ok: raise RuntimeError("SGLang update_policy failed")
        return ok
    
    def flush_cache(self) -> bool:
        """清空服务端 KV 缓存（换权重后清一次可避免读到旧前缀缓存）。"""
        resp = self.http.post(f"{self.base_url}/flush_cache", timeout=30)
        return resp.status_code == 200
    
    def health(self) -> bool:
        """探活：服务没起来时返回 False，而不是抛异常，便于训练脚本做前置检查。"""
        try:
            resp = self.http.get(f"{self.base_url}/health", timeout=5)
            return resp.status_code == 200
        except:
            return False


# ===== 工厂函数 =====
def create_rollout_engine(
    engine_type: str = "torch",
    policy_model: torch.nn.Module = None,
    tokenizer = None,
    device: str = "cuda",
    autocast_ctx = None,
    sglang_base_url: str = None,
    sglang_model_path: str = None,
    sglang_shared_path: str = None,
) -> RolloutEngine:
    """
    按名字创建引擎。

    只认 "torch" 与 "sglang" 两种；其它值直接报错而不是静默回退，
    因为「悄悄退回本地采样」会让训练速度莫名其妙地慢，却查不出原因。
    """
    if engine_type == "torch":
        return TorchRolloutEngine(policy_model, tokenizer, device, autocast_ctx)
    elif engine_type == "sglang":
        return SGLangRolloutEngine(sglang_base_url, sglang_model_path, sglang_shared_path)
    else:
        raise ValueError(f"不支持的引擎类型: {engine_type}")
