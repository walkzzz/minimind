"""`scripts/convert_model.py` 的转换链路契约：四条链路 + 一对模板转换，全部用**真小模型**跑通。

为什么要测这个文件：它是 `scripts/*` 里唯一"不需要起服务、也不需要网络"的入口，但一直 0% 覆盖。
它同时是个**容易被误用的库**：四个转换函数都读模块级全局 `lm_config`，而这个全局只在
`if __name__ == '__main__'` 里被赋值——所以 `import scripts.convert_model` 之后直接调用会 `NameError`。
这条不是本次要修的产品缺陷（不在本轮范围），但**必须有契约把它记下来**，否则下次有人照文档调用会踩同一个坑。

覆盖面（如实）：四条转换链路 + 模板互转 + `__main__` 的默认导出链路。
**盖不到**：`transformers 5.x` 的三段兼容分支（`int(__version__.split('.')[0]) >= 5`），
本机是 4.57.6，这些行只在 5.x 环境可达；不为覆盖率去伪造版本号骗一份假绿。
"""
import importlib
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT = ROOT / "scripts/convert_model.py"

sys.path.insert(0, str(ROOT))
cm = importlib.import_module("scripts.convert_model")
from model.model_lora import apply_lora, save_lora
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


def load_export(out: Path) -> dict:
    """读回导出的权重：Qwen3 链路用默认 safe_serialization=True（写 model.safetensors），
    MiniMind 链路显式 False（写 pytorch_model.bin）。两种都支持，免得测试假设死一种格式。"""
    for name in ("model.safetensors", "pytorch_model.bin"):
        path = out / name
        if path.is_file():
            if name.endswith(".safetensors"):
                from safetensors.torch import load_file
                return load_file(str(path))
            return torch.load(path, map_location="cpu", weights_only=True)
    raise AssertionError(f"导出目录里没有权重文件：{sorted(p.name for p in out.iterdir())}")

def tiny(use_moe=False):
    return MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          vocab_size=512, max_position_embeddings=256, dropout=0.0, flash_attn=False,
                          use_moe=use_moe)


@pytest.fixture()
def repo_cwd(monkeypatch):
    """转换函数里写死了 `AutoTokenizer.from_pretrained('../model/')`（相对 CWD），
    所以必须站在 `scripts/` 里跑——这也是它真实的使用姿势（`cd scripts && python convert_model.py`）。"""
    monkeypatch.chdir(ROOT / "scripts")
    return monkeypatch


@pytest.fixture()
def dense(tmp_path):
    cfg = tiny()
    model = MiniMindForCausalLM(cfg)
    pth = tmp_path / "full_sft_64.pth"
    torch.save({k: v.half() for k, v in model.state_dict().items()}, pth)
    return cfg, model, pth


def test_converter_requires_main_defined_global(tmp_path, repo_cwd):
    """库调用会缺 `lm_config`：这个全局只在 `__main__` 里赋值，import 后直接调用必然 NameError。

    这条契约是「记录现状」而不是「认可现状」：函数签名里没有 config 参数，
    谁把它当库用都会撞上。真要修就得改签名（改产品），得单独立项，不夹在覆盖率轮里做。
    """
    repo_cwd.delattr(cm, "lm_config", raising=False)
    with pytest.raises(NameError):
        cm.convert_torch2transformers_minimind(tmp_path / "none.pth", tmp_path / "out")


def test_export_minimind_format_writes_auto_map_and_bin(dense, tmp_path, repo_cwd):
    """自定义架构导出：目录里必须有 auto_map（否则别人没法 trust_remote_code 加载）、
    权重必须是 .bin（`safe_serialization=False` 的直接后果）、精度必须下到 fp16。"""
    cfg, model, pth = dense
    repo_cwd.setattr(cm, "lm_config", cfg, raising=False)
    out = tmp_path / "hf_minimind"
    cm.convert_torch2transformers_minimind(pth, str(out))

    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert "auto_map" in config, "没写 auto_map，trust_remote_code 加载会失败"
    assert config["auto_map"]["AutoModelForCausalLM"].endswith("MiniMindForCausalLM")
    assert (out / "pytorch_model.bin").is_file(), "safe_serialization=False 应当产出 .bin 而不是 safetensors"
    assert (out / "tokenizer_config.json").is_file(), "分词器文件没被一起写出去"

    weights = torch.load(out / "pytorch_model.bin", map_location="cpu", weights_only=True)
    assert set(weights) == set(model.state_dict()), "导出权重名与源模型不一致"
    assert next(iter(weights.values())).dtype == torch.float16, "权重没转成 fp16"


def test_export_qwen3_dense_keeps_shapes_and_disables_sliding_window(dense, tmp_path, repo_cwd):
    """Qwen3 稠密导出：strict=True 是刻意的对齐检查，导出的 config 还要关掉滑动窗口
    （MiniMind 是全注意力，开了窗口行为就不等价）。"""
    cfg, _model, pth = dense
    repo_cwd.setattr(cm, "lm_config", cfg, raising=False)
    out = tmp_path / "hf_qwen"
    cm.convert_torch2transformers(pth, str(out))

    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["head_dim"] == cfg.hidden_size // cfg.num_attention_heads
    assert config["use_sliding_window"] is False
    assert "num_experts" not in config, "稠密模型不该写出 MoE 字段"
    weights = load_export(out)
    assert next(iter(weights.values())).dtype == torch.float16


def test_export_qwen3_moe_carries_expert_config(tmp_path, repo_cwd):
    """MoE 导出：专家数 / 每 token 路由数 / 专家 FFN 宽度都必须写进 config，
    否则加载方会按稠密模型建结构，权重当场错位。"""
    cfg = tiny(use_moe=True)
    model = MiniMindForCausalLM(cfg)
    pth = tmp_path / "full_sft_64_moe.pth"
    torch.save({k: v.half() for k, v in model.state_dict().items()}, pth)
    repo_cwd.setattr(cm, "lm_config", cfg, raising=False)
    out = tmp_path / "hf_qwen_moe"
    cm.convert_torch2transformers(pth, str(out))

    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["num_experts"] == cfg.num_experts
    assert config["num_experts_per_tok"] == cfg.num_experts_per_tok
    assert config["moe_intermediate_size"] == cfg.moe_intermediate_size
    weights = load_export(out)
    src = model.state_dict()
    key = "model.layers.0.mlp.experts.0.gate_proj.weight"
    assert torch.equal(weights[key], src[key].half()), "MoE 逐专家权重在导出里被改动了"


def test_roundtrip_transformers_to_torch_is_half_and_cpu(dense, tmp_path, repo_cwd):
    """回转链路：HF 目录 → 原生 .pth。存盘口径是「全 fp16 + CPU」，
    因为训练脚本加载时会再按 args.dtype 转换，这里省一半体积。"""
    cfg, model, pth = dense
    repo_cwd.setattr(cm, "lm_config", cfg, raising=False)
    out = tmp_path / "hf_qwen"
    cm.convert_torch2transformers(pth, str(out))
    back = tmp_path / "back.pth"
    cm.convert_transformers2torch(str(out), str(back))

    loaded = torch.load(back, map_location="cpu", weights_only=True)
    assert set(loaded) == set(model.state_dict()), "回转后权重名与原模型不一致"
    assert all(v.dtype == torch.float16 for v in loaded.values()), "回转没有统一成 fp16"
    assert all(v.device.type == "cpu" for v in loaded.values()), "回转没有落到 CPU"


def test_merge_base_lora_writes_weight_plus_increment(dense, tmp_path, repo_cwd):
    """LoRA 合并：W' = W + B@A*scaling。这里手工算一遍期望值再逐元素比，防止「合并了个寂寞」。"""
    cfg, model, pth = dense
    repo_cwd.setattr(cm, "lm_config", cfg, raising=False)
    rank = 4
    lora_model = MiniMindForCausalLM(cfg)
    lora_model.load_state_dict(model.state_dict())
    apply_lora(lora_model, rank=rank)
    with torch.no_grad():  # 造一个非零旁路（B 默认全零，不改的话合并等于没做）
        for name, module in lora_model.named_modules():
            if hasattr(module, "lora"):
                module.lora.B.weight.normal_(0.0, 0.05)
    lora_pth = tmp_path / "lora_64.pth"
    save_lora(lora_model, str(lora_pth))
    merged = tmp_path / "merged_64.pth"
    cm.convert_merge_base_lora(str(pth), str(lora_pth), str(merged), lora_rank=rank)

    base = torch.load(pth, map_location="cpu", weights_only=True)
    got = torch.load(merged, map_location="cpu", weights_only=True)
    assert ".lora." not in "".join(got), "合并产物里不该残留旁路键"
    target = "model.layers.0.self_attn.q_proj.weight"
    module = dict(lora_model.named_modules())[target.rsplit(".", 1)[0]]
    delta = (module.lora.B.weight.data.float() @ module.lora.A.weight.data.float()) * module.lora.scaling.float()
    expect = (base[target].float() + delta).half()
    assert torch.allclose(got[target].float(), expect.float(), atol=2e-3), "合并没有把 B@A 加进去"
    assert got[target].dtype == torch.float16


def test_jinja_json_roundtrip_keeps_template_bytes(tmp_path, capsys):
    """模板互转：jinja → JSON 字符串 → 写回 tokenizer_config.json → 再导回 jinja，必须逐字一致。
    带引号与换行的模板最容易在手工拼接时被转义坏，所以样例里故意放这两样。"""
    template = '{% for m in messages %}{{ m["role"] }}:\n{{ m["content"] }}{% endfor %}'
    jinja = tmp_path / "chat_template.jinja"
    jinja.write_text(template, encoding="utf-8")

    cm.convert_jinja_to_json(str(jinja))
    printed = capsys.readouterr().out.strip()
    assert printed.startswith('"chat_template": '), printed[:60]
    escaped = printed[len('"chat_template": '):]
    assert json.loads(escaped) == template

    cfg_file = tmp_path / "tokenizer_config.json"
    cfg_file.write_text(json.dumps({"chat_template": template}, ensure_ascii=False), encoding="utf-8")
    back = tmp_path / "back.jinja"
    cm.convert_json_to_jinja(str(cfg_file), str(back))
    assert back.read_text(encoding="utf-8") == template


def test_main_block_exports_768_dense_to_minimind3(repo_cwd):
    """`__main__` 的默认链路是契约：`../out/full_sft_768.pth`（768、稠密、无 _moe 后缀）→ `../minimind-3`。

    真跑 `__main__` 需要那份 .pth（仓库里没有），所以把 `torch.load` 与 Qwen3 那两个类全部换成桩：
    main 自己算路径、自己建 config，桩只负责把「读哪个路径 / 存哪个目录 / config 是什么」记下来。
    路径拼错（漏 `_moe` 后缀、输出目录被改、hidden 写错）这条会立刻红。
    """
    seen = {}

    class FakeConfig:
        def __init__(self, **kwargs):
            seen["config"] = kwargs

    class FakeModel:
        def __init__(self, cfg=None):
            seen["config_obj"] = cfg

        def load_state_dict(self, sd, strict=True):
            seen["strict"] = strict
            return SimpleNamespace(missing_keys=[], unexpected_keys=[])

        def to(self, dtype):
            seen["dtype"] = dtype
            return self

        def parameters(self):
            return iter([SimpleNamespace(numel=lambda: 1, requires_grad=True)])

        def save_pretrained(self, path):
            seen["save"] = path

    class FakeTok:
        @staticmethod
        def from_pretrained(path):
            seen["tok_src"] = path
            return FakeTok()

        def save_pretrained(self, path):
            seen["tok_dst"] = path

    def fake_load(path, *args, **kwargs):
        seen["load"] = str(path)
        return {}

    repo_cwd.setattr(torch, "load", fake_load)
    repo_cwd.setattr("transformers.Qwen3Config", FakeConfig)
    repo_cwd.setattr("transformers.Qwen3ForCausalLM", FakeModel)
    repo_cwd.setattr("transformers.AutoTokenizer", FakeTok)

    runpy.run_path(str(SCRIPT), run_name="__main__")

    assert seen["load"] == "../out/full_sft_768.pth", seen.get("load")
    assert seen["save"] == "../minimind-3" and seen["tok_dst"] == "../minimind-3", seen.get("save")
    assert seen["tok_src"] == "../model/", seen.get("tok_src")
    assert seen["config"]["hidden_size"] == 768, seen["config"]["hidden_size"]
    assert seen["config"]["num_hidden_layers"] == 8
    # 顺手发现的真问题（本轮只钉现状、不改产品）：main 传的是 `max_seq_len=8192`，
    # 但 MiniMindConfig 只认 `max_position_embeddings`，这个 kwarg 被静默忽略，
    # 导出的其实是默认值 32768。也就是说「想导 8192 上下文」这件事现在没生效。
    assert seen["config"]["max_position_embeddings"] == 32768, "若这条变了，说明无效 kwarg 被修了，请更新本契约"
