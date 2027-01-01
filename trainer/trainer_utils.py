"""
训练工具函数集合
================

所有训练脚本共用的一组「脚手架」函数，按用途分成七类：
    1. 参数量统计    get_model_params —— 报告总参数与 MoE 的「激活参数」
    2. 进程与日志    is_main_process / Logger —— 只在主进程输出，避免多卡刷屏
    3. 精度适配      resolve_dtype —— bf16 不可用时自动退回 fp16
    4. 学习率调度    get_lr —— 线性 warmup + 余弦退火（带 0.1 下限）
    5. 分布式与种子  init_distributed_mode / setup_seed —— torchrun 初始化与可复现
    6. 断点续训      lm_checkpoint —— 原子写入与跨卡数续训
    7. 训练辅助      init_model / SkipBatchSampler / LMForRewardModel
    （另有两个给强化学习用的工具：safe_math_eval 安全求值、rep_penalty 重复惩罚）

约定：这里所有函数都不做参数校验以外的副作用，保证各训练脚本的调用方式一致。
"""
import os
import sys
__package__ = "trainer"
# 让脚本在仓库任意位置被调用时都能 import 到 model/ 与 dataset/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import ast
import operator
import random
import re
import math
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from model.model_minimind import MiniMindForCausalLM

# ======== 模型参数量 ========
def get_model_params(model, config):
    """
    统计并打印模型参数量（单位 M）。

    对 MoE 模型额外区分两个口径：
        总参数 total    —— 所有专家都算上，决定显存占用；
        激活参数 active —— 每个 token 实际只走 top-k 个专家，决定单次前向的算力。
    做法：先用「总额 - 全部专家 - 共享专家」估出稠密主干 base，再按激活数把专家加回去。
    """
    total = sum(p.numel() for p in model.parameters()) / 1e6
    # 不同来源的配置命名不一（Qwen 系叫 n_routed_experts，本仓库叫 num_experts），都兼容
    n_routed = getattr(config, 'n_routed_experts', getattr(config, 'num_experts', 0))
    n_active = getattr(config, 'num_experts_per_tok', 0)
    n_shared = getattr(config, 'n_shared_experts', 0)
    # 只取第 0 号专家的参数作为「单个专家」的体积（各专家结构相同）
    expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.experts.0.' in n) / 1e6
    shared_expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.shared_experts.0.' in n) / 1e6
    # 稠密主干 = 总参数 - 所有路由专家 - 所有共享专家
    base = total - (expert * n_routed) - (shared_expert * n_shared)
    # 激活参数 = 主干 + 每 token 实际参与的路由专家 + 共享专家（共享专家必然参与）
    active = base + (expert * n_active) + (shared_expert * n_shared)
    # 两者相等说明是稠密模型（或 MoE 的激活数正好等于专家数），只报一个数
    if active < total: Logger(f'Model Params: {total:.2f}M-A{active:.2f}M')
    else: Logger(f'Model Params: {total:.2f}M')


# ======== 主进程判断 ========
def is_main_process():
    """未初始化分布式时视为单进程（即主进程）；DDP 下只有 rank 0 是主进程。"""
    return not dist.is_initialized() or dist.get_rank() == 0


# ======== 日志 ========
def Logger(content):
    """统一日志出口：非主进程直接丢弃，保证多卡训练时终端只有一份输出。"""
    if is_main_process():
        print(content)


# ======== 混合精度类型 ========
def resolve_dtype(dtype, device):
    """
    把用户指定的精度落到设备真正支持的那一个。

    只有「要求 bfloat16 + 确实在 CUDA + 显卡原生支持 bf16」时才保留 bf16，
    否则（CPU、老卡、要求 fp16/fp32）原样返回，避免运行到一半才报算子不支持。
    """
    if dtype != "bfloat16" or not torch.cuda.is_available() or torch.device(device).type != "cuda":
        return dtype
    # including_emulation=False：不接受「软件模拟 bf16」，那种情况速度反而更慢
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return dtype
    Logger(f"{torch.cuda.get_device_name(device)} 不原生支持 bfloat16，已回退为 float16")
    return "float16"


# ======== 学习率 ========
def get_lr(current_step, total_steps, lr, warmup_ratio=0.0):
    """
    学习率调度：前 warmup 步线性升温，之后余弦退火到初始值的 0.1 倍。

    参数：
        current_step  当前全局步号（从 1 开始计）
        total_steps   总步数
        lr            峰值学习率
        warmup_ratio  warmup 占总步数的比例，0 表示不做 warmup
    返回：
        当前步应使用的学习率
    """
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    # Training loops pass one-based steps; step 0 is before the first update.
    # warmup 段：从 ~0 线性升到峰值（除以 warmup 保证最后一步正好等于 lr）
    if warmup > 0 and current_step <= warmup:
        return lr * current_step / warmup
    # 退火段：cos 从 1 降到 -1，(1+cos)/2 从 1 降到 0，
    # 因此整体在 [0.1·lr, 0.55·lr] 之间变化，保留了 0.1 倍的下限防止后期完全学不动
    angle = math.pi * (current_step - warmup) / max(1, total_steps - warmup)
    return lr * (0.1 + 0.45 * (1 + math.cos(angle)))


# ======== 分布式初始化 ========
def init_distributed_mode():
    """
    若由 torchrun 启动（环境变量里有 RANK），则初始化 NCCL 进程组并绑定本进程的卡；
    否则返回 0，表示单卡训练。
    """
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # 非DDP模式

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    # 每进程只可见自己的卡时（torchrun 的默认行为），这里把当前设备设为本卡
    torch.cuda.set_device(local_rank)
    return local_rank


# ======== 随机种子 ========
def setup_seed(seed: int):
    """
    固定所有随机源，并关闭 cudnn 的自动算法选择，保证同参数下结果可复现。

    注意：deterministic=True 会让部分算子变慢，属于「可复现换速度」的取舍。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ======== 断点保存与续训 ========
def lm_checkpoint(lm_config, weight='full_sft', model=None, optimizer=None, epoch=0, step=0, wandb=None, save_dir='../checkpoints', **kwargs):
    """
    一个函数两种模式，靠 model 是否为 None 区分：

    保存模式（model 不为 None）：
        存 model / optimizer / epoch / step / world_size / wandb_id，
        并支持通过 kwargs 追加任意带 state_dict 的对象（如 GradScaler）；
        写入采用「先写 .tmp 再 os.replace」的原子替换，避免训练中断留下半个文件。

    加载模式（model 为 None）：
        读回最近一次断点；若卡数发生变化，按线性比例换算 step，
        使「总样本数」大致对齐（换卡数后继续训练时日志的分母不会突然错位）。
    """
    os.makedirs(save_dir, exist_ok=True)
    # 文件名带上模型规模与是否 MoE，避免不同配置的断点互相覆盖
    moe_path = '_moe' if lm_config.use_moe else ''
    resume_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}_resume.pth'

    if model is not None:
        # 剥掉 DDP / torch.compile 包装，拿到原始模型与原始参数名
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        raw_model = getattr(raw_model, '_orig_mod', raw_model)
        state_dict = {k: v.cpu() for k, v in raw_model.state_dict().items()}
        # 记录 wandb run id：续训时可以把曲线接回原来那条，而不是新开一条
        wandb_id = None
        if wandb:
            if hasattr(wandb, 'get_run'):
                run = wandb.get_run()
                wandb_id = getattr(run, 'id', None) if run else None
            else:
                wandb_id = getattr(wandb, 'id', None)

        resume_data = {
            'model': state_dict,
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'step': step,
            # 记录保存时的卡数，加载时用来判断是否需要换算 step
            'world_size': dist.get_world_size() if dist.is_initialized() else 1,
            'wandb_id': wandb_id
        }
        # 允许调用方追加任意状态（典型是 GradScaler，其 state_dict 影响 fp16 续训的稳定性）
        for key, value in kwargs.items():
            if value is not None:
                if hasattr(value, 'state_dict'):
                    raw_value = value.module if isinstance(value, DistributedDataParallel) else value
                    raw_value = getattr(raw_value, '_orig_mod', raw_value)
                    resume_data[key] = raw_value.state_dict()
                else:
                    resume_data[key] = value

        # 原子写入：先落临时文件，成功后一次替换，断电/中断都不会破坏原断点
        resume_tmp = resume_path + '.tmp'
        torch.save(resume_data, resume_tmp)
        os.replace(resume_tmp, resume_path)
        # 及时释放这份大对象并清空显存缓存，避免保存动作影响后续训练的显存峰值
        del state_dict, resume_data
        torch.cuda.empty_cache()
    else:  # 加载模式
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location='cpu')
            saved_ws = ckp_data.get('world_size', 1)
            current_ws = dist.get_world_size() if dist.is_initialized() else 1
            if saved_ws != current_ws:
                # 卡数变化时按比例换算步数：原来 8 卡跑 100 步 ≈ 现在 4 卡跑 200 步
                ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
                Logger(f'GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}')
            return ckp_data
        # 没有断点就返回 None，由调用方按「从头训练」处理
        return None


# ======== 模型初始化 ========
def init_model(lm_config, from_weight='pretrain', tokenizer_path='../model', save_dir='../out', device='cuda'):
    """
    建模型 + 可选加载已有权重 + 打印参数统计 + 搬到设备。

    from_weight='none' 表示随机初始化（预训练起点）；
    否则按「前缀 + 隐层维度 + 是否 MoE」拼出权重文件名，
    用 strict=False 加载：允许结构上的细微差异（如新增 buffer），缺失的键保持初始化值。
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = MiniMindForCausalLM(lm_config)

    if from_weight!= 'none':
        moe_suffix = '_moe' if lm_config.use_moe else ''
        weight_path = f'{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        weights = torch.load(weight_path, map_location='cpu')
        model.load_state_dict(weights, strict=False)
        # 权重只用于初始化，加载完就释放，避免和模型参数同时占内存
        del weights

    get_model_params(model, lm_config)
    Logger(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    return model.to(device), tokenizer


# ======== 跳过批次采样器 ========
class SkipBatchSampler(Sampler):
    """
    续训专用批采样器：按批（而不是按样本）跳过前 skip_batches 个批次。

    为什么按批跳：断点记录的是「已完成多少个优化步」，而一个优化步对应一个批；
    若按样本跳，会因打乱顺序或 batch 大小变化导致已训数据被重复训练。
    """
    def __init__(self, sampler, batch_size, skip_batches=0):
        """sampler 可以是 DistributedSampler，也可以是打乱后的索引列表。"""
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches

    def __iter__(self):
        """边收集边产出：凑够一个批就判断是跳过还是交出。"""
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    # 还在跳过区间内：直接丢弃这一批
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        # 尾部不满一批：只有在「已经跳过足够批数」时才交出，否则说明整轮都在跳过
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        """总批数向上取整，再减去要跳过的批数（max 保证不会返回负数）。"""
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)


# ======== 奖励模型 ========
class LMForRewardModel:
    """
    外挂奖励模型（RM）的封装，给 PPO 一类算法提供标量分数。

    约定：被加载的模型需自行实现 get_score(tokenizer, messages) -> float。
    输出会被裁剪到 [-3, 3]，避免个别极端分数主导优势估计。
    """
    def __init__(self, model_path, device="cuda", dtype=torch.float16):
        """tokenizer 与模型都从同一目录加载；模型切到 eval 并关闭 dropout。"""
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=True)
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def get_score(self, messages, response):
        """
        给「历史对话 + 待评回答」打分。

        历史被压成一段文本，与新问题拼成单条 user 消息，
        这样奖励模型只需处理一问一答的形式，不必理解多轮结构。
        """
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
        last_query = messages[-1]['content'] if messages else ""
        message_context = f"{history_text}\n以上是对话历史。我的新问题是：\n{last_query}" if history_text else last_query
        eval_messages = [
            {"role": "user", "content": message_context},
            {"role": "assistant", "content": response}
        ]
        score = self.model.get_score(self.tokenizer, eval_messages)
        # 裁剪到 [-3, 3]：分数尺度统一，便于后续与规则奖励加权
        return max(min(score, 3.0), -3.0)


# ======== 数学表达式安全求值 ========
def safe_math_eval(expression):
    """对模型生成的数学表达式求值：支持 + - * / // % **、math 白名单函数与 pi/e/tau 常量。"""
    # 为什么不用 eval：模型生成的字符串可能带任意代码，这里用 AST 白名单解析，只认算术节点
    def pow_guard(base, exp):  # 幂运算统一走这里，拦截 9**9**9 / 10**99999 这类把进程算死的输入
        # 指数过大，或「底数>1 且结果位数估算超过 100 位」都直接拒绝
        if abs(exp) > 1e4 or (abs(base) > 1 and abs(exp) * math.log10(abs(base)) > 100): raise ValueError('幂运算结果过大')
        return base ** exp
    def resolve(node):  # 同时兼容 sqrt(4) 与 math.sqrt(4) 两种写法
        # Name 节点直接取名字；Attribute 节点只接受 math.xxx 形式
        if isinstance(node, ast.Name): return node.id
        if isinstance(node, ast.Attribute) and getattr(node.value, 'id', '') == 'math': return node.attr
    def walk(node):
        """递归下降求值：常量 → 变量 → 一元/二元运算 → 函数调用，其余一律报错。"""
        if isinstance(node, ast.Constant) and type(node.value) in (int, float): return node.value
        name = resolve(node)
        if name in consts: return consts[name]
        if isinstance(node, ast.UnaryOp): return unary_ops[type(node.op)](walk(node.operand))
        if isinstance(node, ast.BinOp): return bin_ops[type(node.op)](walk(node.left), walk(node.right))
        # 只接受位置参数、不接受关键字参数的函数调用
        if isinstance(node, ast.Call) and not node.keywords: return funcs[resolve(node.func)](*map(walk, node.args))
        raise ValueError(f'不支持的表达式语法: {type(node).__name__}')
    # 常量白名单
    consts = {'pi': math.pi, 'e': math.e, 'tau': math.tau}
    # 函数白名单（pow 换成带保护的版本）
    funcs = {'pow': pow_guard, **{n: getattr(math, n) for n in 'sqrt exp log log2 log10 sin cos tan asin acos atan atan2 sinh cosh tanh floor ceil trunc fabs fmod hypot gcd degrees radians'.split()}}
    # 二元运算符白名单（** 同样走保护版本）
    bin_ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: pow_guard}
    unary_ops = {ast.UAdd: operator.pos, ast.USub: operator.neg}
    # 把模型常写的中文/Unicode 数学符号统一成 Python 语法
    chars = str.maketrans({'^': '**', '×': '*', '÷': '/', '−': '-', '²': '**2', '³': '**3', '（': '(', '）': ')'})
    expr = str(expression).translate(chars).strip()
    # 空表达式与超长表达式都视为无效（超长多半是模型跑飞了）
    if not expr or len(expr) > 512: raise ValueError('表达式为空或过长')
    try:
        return walk(ast.parse(expr, mode='eval').body)
    # 解析/类型错误统一收敛成 ValueError，调用方只需处理一种异常
    # 算术异常也要一起收：1/0、3%0 抛 ZeroDivisionError，浮点溢出抛 OverflowError，
    # 它们原来会直接漏给调用方（工具调用链没捕获），破坏「只处理一种异常」的约定
    except (KeyError, SyntaxError, TypeError, ZeroDivisionError, OverflowError):
        raise ValueError('不支持的表达式语法') from None


# ======== 重复惩罚 ========
def rep_penalty(text, n=3, cap=0.5):
    """
    估计文本的重复程度，作为强化学习奖励里的惩罚项。

    做法：把文本切成「中文单字 / 英文数字词 / 单个标点」三类 token，
    统计所有长度为 n 的 n-gram，重复率 = (总数 - 去重后数量) / 总数，
    再乘系数并裁剪到 cap，返回 [0, cap] 之间的值。

    参数：
        n     n-gram 长度（默认 3，即三连重复才算重复）
        cap   惩罚上限，避免个别样本把奖励拉成负无穷
    """
    # 中日韩统一表意文字 + 假名 + 韩文音节的 Unicode 区间：这些字符按「单字」切分
    cjk = ("\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
           "\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U0003347f")
    # 正则三选一：CJK 单字 / 连续的非 CJK 字母数字 / 单个符号，实现中英混排的统一切分
    toks = re.findall(rf"[{cjk}]|[^\W{cjk}]+|[^\w\s]", text.lower())
    # 滑窗生成全部 n-gram（用元组作为可哈希的键）
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    # 重复率先乘 2 放大（让轻度重复也有可感知的惩罚），再由 cap 只作上限裁剪。
    # cap 不能参与乘法：否则 cap=0.5 与 cap=5 对同一段文本差 10 倍，且重复率过半就全部顶格、无法区分轻重
    return min(cap, 2 * (len(grams) - len(set(grams))) / len(grams)) if grams else 0.0
