"""
LoRA（Low-Rank Adaptation）微调支持。

思路：冻结原模型的全部权重，只在若干方阵线性层旁挂一个低秩旁路 B(A(x))，
训练时只更新 A、B 两个小矩阵，显存与可训练参数量都降到千分之一量级。

文件结构：
    1. LoRA            —— 低秩旁路模块本身（A: in→rank，B: rank→out）
    2. apply_lora      —— 给模型中所有「方阵 Linear」挂上 LoRA 旁路
    3. load_lora       —— 按名字把 LoRA 权重灌回已挂载的模型
    4. save_lora       —— 只把 LoRA 权重导出（体积小，便于分发）
    5. merge_lora      —— 把 B@A*scaling 合并进原权重，得到可直接推理的普通模型
"""
import torch
from torch import optim, nn


# 定义Lora网络结构
class LoRA(nn.Module):
    """
    单层 LoRA 旁路。

    前向： y = B(A(x)) * scaling
    - A 用高斯小方差初始化，保证初始扰动很小；
    - B 全零初始化，因此训练开始时旁路输出恒为 0，模型行为与原始模型完全一致（无损起步）。
    """
    def __init__(self, in_features, out_features, rank, lora_alpha=None):
        """
        in_features/out_features  被适配层的输入输出维度（本实现只用于方阵层，二者相等）
        rank                      低秩瓶颈维度，越小越省参数
        lora_alpha                缩放系数；不给则取 rank（此时 scaling=1）
        """
        super().__init__()
        self.rank = rank  # LoRA的秩（rank），控制低秩矩阵的大小
        # scaling = alpha / rank：alpha 越大旁路影响越强，除以 rank 是为了让不同 rank 下的影响力可比
        scaling = (rank if lora_alpha is None else lora_alpha) / rank
        self.register_buffer("scaling", torch.tensor(scaling, dtype=torch.float32))
        self.A = nn.Linear(in_features, rank, bias=False)  # 低秩矩阵A
        self.B = nn.Linear(rank, out_features, bias=False)  # 低秩矩阵B
        # 矩阵A高斯初始化
        self.A.weight.data.normal_(mean=0.0, std=0.02)
        # 矩阵B全0初始化
        self.B.weight.data.zero_()

    def forward(self, x):
        """先降维到 rank 再升回原维度，并乘上缩放系数。"""
        return self.B(self.A(x)) * self.scaling


def apply_lora(model, rank=16, lora_alpha=None):
    """
    给模型里所有「输入维度 == 输出维度」的 Linear 层挂 LoRA 旁路。

    只选方阵是经验做法：q/k/v/o 与 gate/up/down 中形状匹配的部分收益最大，
    而对形状不匹配的层（如升维/降维投影）强行适配收益低且实现麻烦。

    挂载方式：把 module.forward 替换成「原前向 + 旁路」的闭包，
    因此不改动原层参数，也不影响 state_dict 的名字结构。
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.in_features == module.out_features:
            lora = LoRA(module.in_features, module.out_features, rank=rank, lora_alpha=lora_alpha).to(model.device)
            setattr(module, "lora", lora)
            original_forward = module.forward

            # 显式绑定
            # 用默认参数把原 forward 与旁路固化进闭包，避免循环变量被后续迭代覆盖
            def forward_with_lora(x, layer1=original_forward, layer2=lora):
                return layer1(x) + layer2(x)

            module.forward = forward_with_lora


def load_lora(model, path):
    """
    把磁盘上的 LoRA 权重灌回模型。

    兼容 DataParallel/DDP 保存时带 'module.' 前缀的键名，并按模块名逐个匹配；
    strict=False：允许只加载部分层（比如只训练了少数层）。
    """
    state_dict = torch.load(path, map_location=model.device)
    # 去掉多卡训练留下的 'module.' 前缀，统一键名
    state_dict = {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}

    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            # 只挑出属于当前模块的键，并剥掉 "<层名>.lora." 前缀，使其匹配 LoRA 自身的 state_dict
            lora_state = {k.replace(f'{name}.lora.', ''): v for k, v in state_dict.items() if f'{name}.lora.' in k}
            module.lora.load_state_dict(lora_state, strict=False)


def save_lora(model, path):
    """
    只导出 LoRA 权重（不含原模型），文件通常只有几 MB。

    兼容 torch.compile 包装过的模型（取 _orig_mod 拿回原始模块）；
    权重统一存成 half 以减小体积，非权重项（如 scaling buffer）保持 float。
    """
    raw_model = getattr(model, '_orig_mod', model)
    state_dict = {}
    for name, module in raw_model.named_modules():
        if hasattr(module, 'lora'):
            # 同样剥掉 'module.' 前缀，保证保存与加载的键名口径一致
            clean_name = name[7:] if name.startswith("module.") else name
            lora_state = {f'{clean_name}.lora.{k}': v.cpu().half() if k.endswith('.weight') else v.cpu().float()
                          for k, v in module.lora.state_dict().items()}
            state_dict.update(lora_state)
    torch.save(state_dict, path)


def merge_lora(model, lora_path, save_path):
    """
    把 LoRA 旁路合并进原始权重，导出为可独立推理的完整模型。

    合并公式： W' = W + B @ A * scaling
    这样推理时不再需要额外计算旁路，速度与原模型一致。
    """
    # 先把 LoRA 权重加载进来，否则 B/A 还是初始值（B 全零 → 合并等于没做）
    load_lora(model, lora_path)
    raw_model = getattr(model, '_orig_mod', model)
    # 先拷一份原始权重（排除所有 .lora. 键），统一按 half 存放
    state_dict = {k: v.cpu().half() for k, v in raw_model.state_dict().items() if '.lora.' not in k}
    for name, module in raw_model.named_modules():
        if isinstance(module, nn.Linear) and '.lora.' not in name:
            # 以当前权重为基准，逐层叠加低秩增量
            state_dict[f'{name}.weight'] = module.weight.data.clone().cpu().float()
            if hasattr(module, 'lora'):
                delta = (module.lora.B.weight.data.float() @ module.lora.A.weight.data.float()) * module.lora.scaling.float()
                state_dict[f'{name}.weight'] += delta.cpu()
            # 合并完再转回 half，与其余权重精度保持一致
            state_dict[f'{name}.weight'] = state_dict[f'{name}.weight'].half()
    torch.save(state_dict, save_path)
