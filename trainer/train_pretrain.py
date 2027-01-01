"""
第一阶段：预训练（Pretraining / 无监督下一 token 预测）。

目标：用海量纯文本让模型学会「词的接续」与基础语言规律，产出初始权重。
特点：
    - 全参训练，损失覆盖整段文本（不像 SFT 只算 assistant 回复段）；
    - 支持 MoE（用 --use_moe 1 开启），MoE 时损失 = 语言模型损失 + 路由辅助损失；
    - 支持梯度累积、混合精度、梯度裁剪、DDP 多卡、torch.compile、wandb/swanlab 记录、断点续训。

训练循环里的一次迭代（微批次）做了什么：
    LR 调度 → 前向（返回 loss 与 aux_loss）→ 缩放 loss → 反向 →
    （每 accumulation_steps 步）反缩放梯度 → 裁剪 → 更新参数 → 清梯度
"""
import os
import sys

__package__ = "trainer"
# 把仓库根目录加入 sys.path，保证即便直接 `python trainer/train_pretrain.py` 也能 import model/dataset
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
# 上面这行看似无用，实际是 Windows 上的导入顺序补丁：先导入 datasets（连带 pyarrow），
# 再导入 torch，可以避免 pyarrow 与 torch 的 DLL 加载冲突（issue #771）
import argparse
import time
import warnings
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_minimind import MiniMindConfig
from dataset.lm_dataset import PretrainDataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler, resolve_dtype

# 屏蔽第三方库的 DeprecationWarning 等噪声，让日志只留下训练指标
warnings.filterwarnings('ignore')


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    """
    跑完一个 epoch。

    参数：
        epoch       当前轮次（从 0 开始）
        loader      已按 batch_size 切好批的 DataLoader（可带 SkipBatchSampler 跳过已训步数）
        iters       本轮的「总步数」，续训时要加上已跳过的步数，否则 LR 调度与日志分母会偏小
        start_step  续训已完成的步数：用于计算全局步数与 ETA
        wandb       日志句柄（swanlab 兼容接口），None 表示不记录
    """
    start_time = time.time()
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        # 数据搬到训练设备（预训练样本为等长的 input_ids/labels，无需额外 pad）
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        # 全局步号 = 之前 epoch 的全部步数 + 本轮已走步数，用它做余弦退火 + warmup 调度
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # 混合精度上下文：CUDA 下启用 autocast，CPU 下退化为空上下文（用 float32）
        with autocast_ctx:
            res = model(input_ids, labels=labels)
            # MoE 模型的最终损失由两部分组成：语言模型交叉熵 + 专家路由负载均衡损失
            loss = res.loss + res.aux_loss
            # 梯度累积：把 loss 缩小 accumulation_steps 倍，累加后等价于大 batch 的平均损失
            loss = loss / args.accumulation_steps

        # 缩放后反向传播（float16 下用 scaler 防止梯度下溢）
        scaler.scale(loss).backward()

        # 到累积边界（或本轮最后一步，保证尾部零头也会更新一次）
        if step % args.accumulation_steps == 0 or step == iters:
            # 先把梯度反缩放回真实量级，才能正确裁剪与更新
            scaler.unscale_(optimizer)
            # 梯度范数裁剪：防止偶发大梯度破坏训练稳定性
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            scaler.step(optimizer)
            scaler.update()

            # 清梯度；set_to_none=True 直接把梯度置空而非填 0，省显存也更快
            optimizer.zero_grad(set_to_none=True)

        # 周期性打印日志（最后一步也打印一次，方便看收尾指标）
        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            # 还原被缩放前的原始损失量级，便于与论文/其他实现对比
            current_loss = loss.item() * args.accumulation_steps
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            # 拆开看「纯语言建模损失」，MoE 训练时主要盯这一项是否正常下降
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            # 剩余时间估算：按当前平均每步耗时 × 剩余步数，换算成分钟
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})

        # 周期性保存权重（只让主进程写盘，避免多卡同时写同一文件）
        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            # 保存前切到 eval 模式（本模型无 BN/Dropout 依赖，此处主要是规范动作）
            model.eval()
            # 权重文件名带上模型规模与是否 MoE，避免不同配置互相覆盖
            moe_suffix = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            # 剥掉 DDP 与 torch.compile 的包装，只存原始模块的参数名
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            # 权重统一存 half：体积减半，且推理时通常也用 half
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            # 同时存一份可续训的完整状态（含优化器、scaler、epoch/step、wandb id）
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')
            model.train()
            # 及时释放这份大字典，避免多占一份显存/内存
            del state_dict

        # 每个微批次结束手动释放引用，配合后面空缓存降低显存碎片
        del input_ids, labels, res, loss


if __name__ == "__main__":
    # ========== 0. 命令行参数 ==========
    parser = argparse.ArgumentParser(description="MiniMind Pretraining")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='pretrain', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="初始学习率")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="线性warmup占总步数比例，0为关闭")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    # Windows 下多进程 DataLoader 容易因 spawn 机制出问题，默认给 0
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=8, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=1000, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=340, type=int, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument('--seed', default=42, type=int, help="随机种子（DDP下每个rank为seed+rank，每轮为seed+epoch）")
    parser.add_argument("--data_path", type=str, default="../dataset/pretrain_t2t_mini.jsonl", help="预训练数据路径")
    parser.add_argument('--from_weight', default='none', type=str, help="基于哪个权重训练，为none则从头开始")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Pretrain", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    # 若是 torchrun 启动，这里会完成 NCCL 初始化并返回本进程的 local_rank；否则返回 0
    local_rank = init_distributed_mode()
    # DDP 下把设备固定到本进程对应的卡
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    # 每个 rank 用不同种子（seed+rank），避免多卡采到完全相同的随机数据顺序
    setup_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    # 只按规模与是否 MoE 建配置：预训练阶段一切从头，不需要加载别人的权重
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    # 开启续训时才去读 ../checkpoints 下最近一次的可续训状态
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None
    
    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    # 校正 dtype：bfloat16 在部分老卡/CPU 上不可用，会退回 float16 或 float32
    args.dtype = resolve_dtype(args.dtype, args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    # CPU 上不做 autocast（意义不大且部分算子不支持），用空上下文保持代码结构统一
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. 配wandb ==========
    # 这里用 swanlab 顶替 wandb 的接口（API 兼容），因此下文统一按 wandb 变量名调用
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        # 有历史 run id 则续写同一条曲线，否则新建
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"MiniMind-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. 定义模型、数据、优化器 ==========
    # init_model 负责建模型、加载权重（from_weight != none 时）、搬到设备、切到训练模式
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    # DDP 下用 DistributedSampler 切分数据，保证每张卡拿到互不重叠的一部分
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    # GradScaler 只在 float16 下真正生效，bfloat16 无需缩放（动态范围足够）
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    # ========== 6. 从ckp恢复状态 ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        # 恢复权重、优化器动量、梯度缩放器，三者缺一都会让续训曲线出现跳变
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        if ckp_data.get('scaler'): scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
    
    # ========== 7. 编译和分布式包装 ==========
    # torch.compile 把前向图编译成融合算子，小模型也能有可观提速（首次编译较慢）
    if args.use_compile == 1:
        model = torch.compile(model)
        Logger('torch.compile enabled')
    # DDP 包装必须放在 compile 之后，且 device_ids 只给本进程的卡
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # ========== 8. 开始训练 ==========
    for epoch in range(start_epoch, args.epochs):
        # 每个 epoch 换一次采样种子，否则 DDP 每轮的数据划分完全相同
        train_sampler and train_sampler.set_epoch(epoch)
        # 单卡场景自己打乱索引；固定 seed+epoch，保证可复现
        setup_seed(args.seed + epoch); indices = torch.randperm(len(train_ds)).tolist()
        # 只有「续训的那一轮」才需要跳过已训练的步数，后续 epoch 从头开始
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
            # iters 要补上被跳过的步数，LR 调度才与不中断训练时一致
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)
    
    # ========== 9. 清理分布进程 ==========
    # barrier 等待所有卡都训练完再一起退出，避免某张卡先退出导致其余卡挂起
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
