"""
MiniMind 模型主体定义（Llama 风格、可选 MoE 的因果语言模型）。

文件结构（自上而下）：
    1. MiniMindConfig           —— 模型超参配置（隐层宽度、层数、头数、RoPE、MoE 相关参数）
    2. RMSNorm                  —— 均方根归一化，Llama 系模型的标准归一化层
    3. precompute_freqs_cis     —— 预计算 RoPE 的 cos/sin 表（含 YaRN 长度外推）
    4. apply_rotary_pos_emb     —— 把 RoPE 旋转位置编码作用到 q/k 上
    5. repeat_kv                —— GQA/MQA 中把 KV 头复制到与 Q 头数量一致
    6. Attention                —— 多头自注意力（支持 GQA、KV Cache、FlashAttention 快路径）
    7. FeedForward / MOEFeedForward —— 标准 SwiGLU 前馈层 / 稀疏专家（MoE）前馈层
    8. MiniMindBlock            —— Pre-Norm 残差块：注意力子层 + 前馈子层
    9. MiniMindModel            —— 词嵌入 + N 个 Block + 末端归一化
   10. MiniMindForCausalLM      —— 带 lm_head 的完整模型，含手写 generate 采样循环

数据流：
    input_ids → embed_tokens → [Block × N] → norm → lm_head → logits
    训练时由 logits 与 labels 错位一位算交叉熵；MoE 时额外返回 router 辅助损失 aux_loss。
"""

import math, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Config
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class MiniMindConfig(PretrainedConfig):
    """
    模型配置类。

    继承 HuggingFace 的 PretrainedConfig，因此可以直接被 `from_pretrained` 读取，
    并与 transformers 的通用工具（保存/加载 config.json、GenerationConfig 等）兼容。

    主要超参：
        hidden_size             隐层维度（默认 768）
        num_hidden_layers       Transformer 层数（默认 8）
        num_attention_heads     Q 头数（默认 8）
        num_key_value_heads     KV 头数（默认 4，即 GQA：2 个 Q 头共享 1 组 KV）
        head_dim                单头维度 = hidden_size / num_attention_heads
        intermediate_size       FFN 中间维度，默认向上取整到 64 的倍数（约 π 倍隐层，GPT-3 经验比例）
        max_position_embeddings 最大位置数（RoPE 表长度，默认 32768）
        use_moe                 是否把 FFN 换成 MoE 结构
    """
    model_type = "minimind"
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        """按默认值 + kwargs 覆盖的方式组装配置；kwargs 中的同名字段优先。"""
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.use_moe = use_moe
        self.dropout = kwargs.get("dropout", 0.0)
        self.vocab_size = kwargs.get("vocab_size", 6400)
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        self.flash_attn = kwargs.get("flash_attn", True)
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        # 单头维度：隐层维度均分给所有 Q 头
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act = kwargs.get("hidden_act", 'silu')
        # FFN 中间维度：默认按 GPT-3 的 8/3 比例并向上对齐到 64 的倍数，便于 kernel 对齐
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        # RoPE 底数：1e6 比原始 1e4 更适合长上下文
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)
        # 推理期长度外推：开启时用 YaRN 缩放 RoPE 频率，把训练时的短上下文拉到更长
        self.rope_scaling = {
            "beta_fast": 32,                        # 高频下界：低于该频率的维度不缩放
            "beta_slow": 1,                         # 低频上界：高于该频率的维度强制缩放
            "factor": 16,                           # 上下文长度扩展倍数（2048 × 16 ≈ 32768）
            "original_max_position_embeddings": 2048,  # 训练时见过的原始最大长度
            "attention_factor": 1.0,                # 注意力温度的补偿系数
            "type": "yarn"
        } if self.inference_rope_scaling else None
        ### MoE specific configs (ignored if use_moe = False)
        # MoE 专属配置：专家个数、每个 token 激活几个专家、专家内部 FFN 宽度、路由权重归一化、辅助损失系数
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        # 路由负载均衡损失系数：过大压制专家分化，过小容易路由塌缩
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class RMSNorm(torch.nn.Module):
    """
    RMSNorm（均方根归一化）。

    与 LayerNorm 的区别：不减均值、不加偏置，只按最后一维的均方根缩放，
    少了均值计算与平移参数，在 Llama 系模型里更省算力且效果相当。

    计算式： y = x / sqrt(mean(x^2) + eps) * weight
    """
    def __init__(self, dim: int, eps: float = 1e-5):
        """dim：归一化的特征维度；eps：防止除零的小量。"""
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        """只做归一化（不含可学习缩放），返回与 x 同形状的张量。"""
        # rsqrt = 1/sqrt，对最后一维求平方均值后再开方倒数
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        """先升到 float32 计算以保证数值稳定，乘上权重后再转回原 dtype。"""
        return (self.weight * self.norm(x.float())).type_as(x)

def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    """
    预计算 RoPE 所需的 cos/sin 表。

    参数：
        dim        每个头的维度（偶数），频率个数为 dim/2
        end        需要覆盖的最大位置数
        rope_base  RoPE 底数（theta）
        rope_scaling  None 表示标准 RoPE；给定字典则按 YaRN 规则做频率分段缩放

    返回：
        (freqs_cos, freqs_sin)，形状均为 [end, dim]，可直接按位置切片使用
    """
    # 各维度的旋转角频率：theta_i = base^(-2i/dim)，i = 0,1,...,dim/2-1
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None: # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp
        # 读取 YaRN 参数：原始长度、扩展倍数、高/低频分界 beta、注意力温度补偿
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        # 只有当目标长度确实超过训练长度时才需要外推
        if end / orig_max > 1.0:
            # 由 beta 反解出对应维度的下标，得到需要「完全不缩放」与「完全缩放」的维度区间
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            # 在 [low, high] 区间内做线性斜坡：低频维度多缩放（乘 1/factor），高频维度基本不动
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)
    # 位置索引 t 与频率做外积，得到每个位置、每个维度的旋转角
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    # 前后半段拼接成完整 dim：前 dim/2 与后 dim/2 使用相同角度（rotate_half 的配对方式决定）
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """
    把旋转位置编码施加到 query/key 上。

    rotate_half 把后半维取负后移到前半维，配合 cos/sin 即实现每个二维子空间的旋转。
    unsqueeze_dim=1 时 cos/sin 的形状 [B, 1, S, D] 可广播到 [B, H, S, D]。
    """
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    GQA/MQA 支持：把 KV 头复制 n_rep 份，使其数量与 Q 头对齐。

    输入 [B, S, n_kv_heads, D] → 输出 [B, S, n_kv_heads * n_rep, D]；
    n_rep == 1 时（标准 MHA）直接返回原张量，不做拷贝。
    """
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))

class Attention(nn.Module):
    """
    多头自注意力层。

    特性：
        - GQA：Q 头数 = num_attention_heads，KV 头数 = num_key_value_heads，按 n_rep 复制后对齐；
        - QK-Norm：在头维度上对 q/k 做 RMSNorm，训练更稳（小模型上收益明显）；
        - RoPE：位置信息通过旋转位置编码注入，不额外加位置嵌入；
        - KV Cache：推理时把历史 k/v 缓存起来，每步只算新 token；
        - 快路径：满足条件时走 PyTorch 内置的 scaled_dot_product_attention（Flash/Mem-efficient 实现）。
    """
    def __init__(self, config: MiniMindConfig):
        """按配置创建 q/k/v/o 投影、QK 归一化与两处 dropout。"""
        super().__init__()
        # KV 头数为空时退化为标准 MHA
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        # 每个 KV 头被多少 Q 头共享
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.is_causal = True
        # 投影层：q 输出 heads*head_dim，k/v 只输出 kv_heads*head_dim（省参数与带宽），o 投影回隐层
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        # 头维度上的 RMSNorm（QK-Norm），抑制 logits 爆炸
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        # 是否可用 Flash 快路径：取决于 PyTorch 版本与配置开关
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        """
        参数：
            x                  输入隐状态 [B, S, hidden]
            position_embeddings (cos, sin) 位置编码表
            past_key_value      推理缓存 (k, v)，训练时为 None
            use_cache           是否输出并复用 KV 缓存
            attention_mask      padding mask（1 保留 / 0 屏蔽），通常为 None
        返回：
            (输出隐状态 [B, S, hidden], 本轮 KV 缓存或 None)
        """
        bsz, seq_len, _ = x.shape
        # 1) Q/K/V 线性投影
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        # 2) 拆头：[B, S, H, D]，避免 transpose 带来的拷贝
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        # 3) 对 q/k 做头维度归一化（v 不做）
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        # 4) 注入 RoPE 位置信息
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        # 5) 拼接历史 KV 缓存（推理自回归时，位置沿序列维 dim=1）
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None
        # 6) 转成注意力计算布局 [B, H, S, D]，并把 KV 头复制到与 Q 头等量
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))
        # 7) 快路径判定：序列长度为 1 或已有缓存时，causal mask 由缓存长度隐式满足，无需显式三角掩码
        if self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:
            # 慢路径：手写注意力。先算分数再除以 sqrt(d) 做温度缩放（转 float32 保证精度）
            scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            # 因果掩码：上三角（未来位置）置 -inf；-seq_len 保证有缓存时对齐到最后一截
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
            # padding 掩码：mask=0 的位置加 -1e9（softmax 后近似 0）
            if attention_mask is not None: scores += (1.0 - attention_mask.to(scores.dtype).unsqueeze(1).unsqueeze(2)) * -1e9
            output = self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv
        # 8) 合并多头 → 输出投影
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv

class FeedForward(nn.Module):
    """
    SwiGLU 前馈层：down( act(gate(x)) * up(x) )。

    三个无偏置投影：gate/up 升维到 intermediate_size，down 降回 hidden_size；
    门控乘法让网络具备乘性交互能力，比标准 ReLU FFN 效果更好。
    """
    def __init__(self, config: MiniMindConfig, intermediate_size: int = None):
        """intermediate_size 可显式指定（MoE 的专家宽度更窄，因此单独传入）。"""
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        """门控分支过激活函数后与升维分支逐元素相乘，再降维输出。"""
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class MOEFeedForward(nn.Module):
    """
    稀疏专家前馈层（Mixture-of-Experts）。

    每个 token 只激活 top-k 个专家（默认 k=1），用路由概率加权求和，
    并用 router 辅助损失鼓励各专家负载均衡，避免所有 token 挤向同一个专家。
    """
    def __init__(self, config: MiniMindConfig):
        """路由门 + N 个窄 FFN 专家（宽度为 moe_intermediate_size）。"""
        super().__init__()
        self.config = config
        # 路由门：隐层 → 专家个数，输出每个专家的打分
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        """
        [B, S, H] → [B, S, H]。

        步骤：展平 batch 与序列 → 门控 softmax → 取 top-k 专家 → 逐专家前向并加权累加 → 还原形状。
        训练时顺带算出 router 辅助损失，挂在 self.aux_loss 上供外层汇总。
        """
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)
        # 路由概率：对每个 token 计算它落到各专家的概率
        scores = F.softmax(self.gate(x_flat), dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        if self.config.norm_topk_prob:
            if self.config.num_experts_per_tok > 1:
                # k>1：把选中的 k 个权重重新归一化到和为 1
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
            else:
                # k=1：前向权重固定为 1.0（相当于「不做加权」），
                # 但梯度经 straight-through 回传到路由概率，保证路由门能被训练
                top1 = torch.topk(F.softmax(self.gate(x_flat.detach()), dim=-1), k=1, dim=-1, sorted=False)[0]
                topk_weight = top1 - top1.detach() + 1.0 # k=1: 1.0 forward on purpose, gradient via straight-through
        y = torch.zeros_like(x_flat)
        # 逐专家处理：只把分到该专家的 token 送进网络，其余 token 不消耗算力（稀疏激活）
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                weight = topk_weight[mask].view(-1, 1)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:
                # 该专家本轮没分到 token：仍挂一次零梯度求和，保证其参数不会因“未参与前向”而报未使用
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
        if self.training and self.config.router_aux_loss_coef > 0:
            # 辅助损失 = 各专家平均负载 × 平均路由概率之和；两项都均匀时最小，用于防路由塌缩
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            # 推理或关闭辅助损失时返回 0，保持接口形状一致
            self.aux_loss = scores.new_zeros(1).squeeze()
        return y.view(batch_size, seq_len, hidden_dim)

class MiniMindBlock(nn.Module):
    """
    单个 Transformer 块（Pre-Norm + 残差）。

    结构：
        x = x + Attention(RMSNorm(x))
        x = x + FFN(RMSNorm(x))
    Pre-Norm（先归一化再进子层）比 Post-Norm 更容易训练深层网络。
    """
    def __init__(self, layer_id: int, config: MiniMindConfig):
        """layer_id 仅用于标识；FFN 按 use_moe 在稠密与 MoE 之间二选一。"""
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        """两个残差子层依次前向；返回 (隐状态, 本层 KV 缓存)。"""
        residual = hidden_states
        # 注意力子层：先归一化再算注意力，输出加回残差
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        hidden_states += residual
        # 前馈子层：同样 Pre-Norm + 残差
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value

class MiniMindModel(nn.Module):
    """
    模型主干：词嵌入 + N 个 MiniMindBlock + 末端 RMSNorm。

    不含 lm_head，因此可以被「冻结主干、只训头部」的场景单独复用。
    """
    def __init__(self, config: MiniMindConfig):
        """建嵌入层、堆叠 Block、末端归一化，并预计算 RoPE 表存成非持久 buffer。"""
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # RoPE 表只依赖位置与维度，与输入无关，因此一次性算好存成 buffer
        # persistent=False：不写进 state_dict，换长度/换机器时不会因形状不匹配而加载失败
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
        """
        参数：
            input_ids        [B, S] 当前这步要算的 token（有缓存时只传新 token）
            past_key_values  每层一份 (k, v) 缓存列表
            use_cache        是否返回新的缓存
        返回：
            (隐状态 [B, S, H], 每层 KV 缓存列表, MoE 辅助损失)
        """
        batch_size, seq_length = input_ids.shape
        # 兼容 transformers 新版把 past_key_values 换成 Cache 对象的情况：识别不出就直接丢弃
        if hasattr(past_key_values, 'layers'): past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        # 起始位置 = 已缓存的 token 数；决定了 RoPE 表从哪一格开始切
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        hidden_states = self.dropout(self.embed_tokens(input_ids))
        # Recompute RoPE buffers lost during meta-device init (transformers>=5.x)
        # 兼容性补丁：transformers>=5.x 用 meta device 初始化时 buffer 会被清成 0，这里检测到就重算一次
        if self.freqs_cos[0, 0] == 0:
            freqs_cos, freqs_sin = precompute_freqs_cis(dim=self.config.head_dim, end=self.config.max_position_embeddings, rope_base=self.config.rope_theta, rope_scaling=self.config.rope_scaling)
            self.freqs_cos, self.freqs_sin = freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device)
        # 按当前这步的位置切片出 RoPE 表
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])
        presents = []
        # 逐层前向，收集每层的新缓存
        for layer, past_key_value in zip(self.layers, past_key_values):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)
        hidden_states = self.norm(hidden_states)
        # 汇总所有 MoE 层的路由辅助损失（稠密模型下为 0）
        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)], hidden_states.new_zeros(1).squeeze())
        return hidden_states, presents, aux_loss

class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    """
    完整因果语言模型：主干 + 输出头（lm_head）。

    继承 PreTrainedModel 以获得 save_pretrained/from_pretrained 等能力，
    继承 GenerationMixin 以兼容 transformers 的生成工具链（本文件重写了 generate 以满足轻量需求）。
    """
    config_class = MiniMindConfig
    # 声明哪些权重是共享的：lm_head 与输入嵌入绑在一起，只存一份，省去 vocab×hidden 的重复参数
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    def __init__(self, config: MiniMindConfig = None):
        """组装主干与输出头；开启 weight tying 时让二者指向同一个 Parameter。"""
        self.config = config or MiniMindConfig()
        super().__init__(self.config)
        self.model = MiniMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings: self.model.embed_tokens.weight = self.lm_head.weight
        # HF 的收尾：初始化权重、套用 _init_weights、处理 tied weights
        self.post_init()

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        """
        参数：
            logits_to_keep  只对最后 N 个位置算 lm_head；训练若只关心尾部可显著省显存
            labels          监督标签，-100 的位置不计入损失
        返回：
            MoeCausalLMOutputWithPast(loss, aux_loss, logits, past_key_values, hidden_states)
        """
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        # 按需截断参与输出投影的位置（slice 或自定义索引）
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        loss = None
        if labels is not None:
            # 因果语言建模：位置 t 的预测对齐位置 t+1 的标签（整体左移一位）。
            # 注意 logits 可能已被 logits_to_keep 截成「尾部窗口」：此时窗口首位的预测对应的是
            # 窗口起点 +1 那个 token，所以标签窗口必须跟着一起右移，否则长度对不上（batch_size 不匹配）
            n_pred = logits.size(1) - 1  # 参与损失计算的预测位置数（截断后就是 keep-1）
            # 没有任何「后一位」可预测时（单 token 输入或带 KV 缓存续算）直接报错：
            # 硬算下去空集合求均值会得到 nan 损失，训练里会把 nan 写进梯度，只留一个难查的数字
            if n_pred <= 0:
                raise ValueError('labels 需要至少 2 个位置参与预测（带 past_key_values 续算时请勿传 labels）')
            x, y = logits[..., :-1, :].contiguous(), labels[..., labels.size(1) - n_pred:].contiguous()
            # 展平后算交叉熵；ignore_index=-100 让 padding 不产生梯度
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)

    # https://github.com/jingyaogong/minimind/discussions/611
    @torch.inference_mode()
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs):
        """
        手写自回归采样循环（不依赖 GenerationMixin 的复杂逻辑，便于阅读与改造）。

        采样策略：温度缩放 → 重复惩罚 → top-k 截断 → top-p（nucleus）截断 → 多项式采样，
        或用 argmax 做贪心解码（do_sample=False）。

        参数：
            inputs              [B, S] 提示 token
            max_new_tokens      最多新生成多少个 token
            temperature         温度，越低越保守；必须为正的有限数
            top_p / top_k       核采样与 top-k 截断阈值，<=0 或 >=1 时对应策略关闭
            eos_token_id        结束符；出现后该序列被固定填充 eos 直至全部结束
            streamer            流式输出回调（需实现 put / end）
            num_return_sequences 对同一条提示并行采样几条
            repetition_penalty  重复惩罚系数，>1 抑制已出现 token
            return_kv           传入 truthy 值时返回 {'generated_ids', 'past_kv'}
        返回：
            [B*num_return_sequences, S + 生成长度] 的 token 序列（或带 KV 的字典）
        """
        # 温度必须为正的有限值，否则 softmax 退化或出现 nan
        if do_sample and not 0 < temperature < math.inf: raise ValueError("Sampling temperature must be finite and positive")
        # 提示按采样条数复制多份，实现并行多路采样
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        # finished 标记每条序列是否已遇到 eos，全部结束后提前退出循环
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if streamer: streamer.put(input_ids.cpu())
        for _ in range(max_new_tokens):
            # 有缓存时只喂新 token，避免重复计算历史
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
            # 每生成一个 token，注意力掩码长度 +1
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            # 取最后一个位置的 logits，并按温度缩放
            logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]
            if repetition_penalty != 1.0:
                # 重复惩罚：已出现的 token，正 logit 除以系数、负 logit 乘以系数（都往「更不可能」推）
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i]); score = logits[i, seen]; logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            if do_sample and top_k > 0:
                # top-k：只保留概率最高的 k 个候选，其余置 -inf
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
            if do_sample and top_p < 1.0:
                # top-p（核采样）：累计概率刚超过 p 的那个位置及其后全部置 -inf
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                # 把「排序后」的掩码散射回原索引；mask 左移一位，保证第一个越界位置仍保留
                logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float('inf')
            # 采样或贪心
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
            # 已结束的序列后续统一填 eos，保持长度整齐
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            # 更新缓存：use_cache=False 时每步都全量重算
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer: streamer.put(next_token.cpu())
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all(): break
        # 生成结束，通知流式回调收尾
        if streamer: streamer.end()
        if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
        return input_ids
