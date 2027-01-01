"""采样引擎的契约：`RolloutResult` 是训练循环与引擎之间唯一的缝，缝漏了就两头都错。

`trainer/rollout_engine.py` 有两个引擎：本地 `TorchRolloutEngine`（直接 generate）和
外部 `SGLangRolloutEngine`（HTTP）。后者最贵，因为它要面对**一个不受我们控制的服务的返回形状**，
而且错法全是静默的：

    1. **长度对齐**。服务端给的 logprob 可能比 token 少（前几个 token 没 logprob）、也可能多（含 prompt 尾部）。
       少的不补 → 训练侧 `gather` 维度对不上；多的不截 → logprob 与 token 错位，等于给每个 token 安了
       邻居的概率。代码的做法是「少的在**左侧**补 0、多的从**左侧**截掉」，这两条都得钉住。
    2. **logprob 的两种形状**：老版本给 `[值, id]` 二元组，新版本直接给浮点。只认一种就会把二元组
       当成「非法值」丢掉，logprob 整列变 0，PPO 比值恒等于 1（训练看起来完全正常）。
    3. **同步失败必须抛**。`update_policy` 失败还继续训，后续采样用的是旧权重，数据与策略不一致，
       损失会莫名发散而没人知道为什么。

另外钉两条：本地引擎「同 prompt 的 G 条回答必须连续」（训练侧按组归一化依赖这个顺序）；
`compute_per_token_logps` 的 `n_keep=0` 返回空张量而不是报错。
"""
import importlib

import pytest

pytest.importorskip("datasets")
torch = pytest.importorskip("torch")

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

VOCAB = 512
PAD, EOS = 0, 1
B, G, P, R = 2, 3, 4, 5


def build(seed=0):
    torch.manual_seed(seed)
    cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         vocab_size=VOCAB, max_position_embeddings=256, dropout=0.0, flash_attn=False)
    return MiniMindForCausalLM(cfg), cfg


class Resp:
    """HTTP 响应替身。"""

    def __init__(self, payload=None, status=200, text="ok", boom=False):
        self.payload, self.status_code, self.text, self.boom = payload, status, text, boom

    def raise_for_status(self):
        if self.boom:
            raise RuntimeError("http 500")

    def json(self):
        return self.payload


class Http:
    """假 requests：记录被调用的 URL，按预设返回。"""

    def __init__(self, responses=None, get_boom=False):
        self.responses = list(responses or [])
        self.calls = []
        self.get_boom = get_boom

    def post(self, url, json=None, timeout=None):
        self.calls.append(url)
        return self.responses.pop(0) if self.responses else Resp({}, 200)

    def get(self, url, timeout=None):
        self.calls.append(url)
        if self.get_boom:
            raise RuntimeError("connection refused")
        return self.responses.pop(0) if self.responses else Resp({}, 200)


class Tok:
    """假 tokenizer：调用即返回 id 列表，解码即「id 拼成的串」，并记录 save_pretrained 被调过。"""

    pad_token_id, eos_token_id = PAD, EOS

    def __init__(self):
        self.saved = 0

    def __call__(self, text, add_special_tokens=False):
        if isinstance(text, str):
            return {"input_ids": [(ord(c) % 400) + 8 for c in text]}
        return {"input_ids": [int(t) for t in text]}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)

    def batch_decode(self, rows, skip_special_tokens=True):
        return [self.decode(r, skip_special_tokens=skip_special_tokens) for r in rows]

    def save_pretrained(self, path):
        self.saved += 1


def sglang_engine(http, ckpt_dir):
    """绕过 __init__ 里的 AutoTokenizer.from_pretrained：注入假 tokenizer 与假 http。"""
    mod = importlib.import_module("trainer.rollout_engine")
    eng = mod.SGLangRolloutEngine.__new__(mod.SGLangRolloutEngine)
    eng.base_url = "http://fake:8998"
    eng.shared_ckpt_path = str(ckpt_dir)
    eng.timeout = 5
    eng.tokenizer = Tok()
    eng.http = http
    return eng


def prompts():
    ids = torch.arange(8, 8 + P).repeat(B, 1).long()
    return ids, torch.ones_like(ids)


# ---------------------------------------------------------------- 1. logprob 形状
def test_compute_per_token_logps_matches_manual_and_handles_empty():
    """逐 token logprob 必须等于手算的 log_softmax gather；n_keep=0 返回空张量而不是炸。"""
    mod = importlib.import_module("trainer.rollout_engine")
    model, _ = build()
    ids = torch.randint(3, VOCAB, (B, P + R))
    mask = torch.ones_like(ids)
    got = mod.compute_per_token_logps(model, ids, R, attention_mask=mask)
    with torch.no_grad():
        logits = model(ids, attention_mask=mask, logits_to_keep=R + 1).logits[:, :-1, :]
    want = torch.stack([torch.gather(row.log_softmax(dim=-1), 1, ids[i, -R:].unsqueeze(1)).squeeze(1)
                        for i, row in enumerate(logits)])
    assert got.shape == (B, R), f"形状不对：{got.shape}"
    assert torch.allclose(got, want, atol=1e-5), "逐 token logprob 与手算不一致（gather 对齐错了）"
    empty = mod.compute_per_token_logps(model, ids, 0, attention_mask=mask)
    assert empty.shape == (B, 0), f"n_keep=0 应返回空张量，实际 {empty.shape}"


# ---------------------------------------------------------------- 2. 本地引擎
def test_torch_engine_keeps_group_contiguous_and_shapes_agree():
    """本地引擎：同 prompt 的 G 条回答连续排列，回答段/掩码/logprob 三处形状一致，换权重即换引用。"""
    mod = importlib.import_module("trainer.rollout_engine")
    model, _ = build()
    eng = mod.TorchRolloutEngine(model, Tok(), device="cpu", autocast_ctx=None)
    ids, mask = prompts()
    res = eng.rollout(ids, mask, G, max_new_tokens=3, temperature=0.8)
    assert res.output_ids.size(0) == B * G, f"应有 B*G={B * G} 行，实际 {res.output_ids.size(0)}"
    assert res.completion_ids.size(1) == res.output_ids.size(1) - P, "回答段宽度与整条序列对不上"
    assert res.per_token_logps.shape == res.completion_ids.shape, "logprob 与回答段形状不一致"
    assert res.completion_mask.shape == res.completion_ids.shape, "掩码与回答段形状不一致"
    assert torch.equal(res.prompt_lens, torch.full((B * G,), P)), "prompt 长度应统一为补位后的宽度"
    assert len(res.completions) == B * G, "completions 条数与行数不一致"
    other, _ = build(1)
    eng.update_policy(other)
    assert eng.policy_model is other, "本地引擎没有把引用换成新权重"


# ---------------------------------------------------------------- 3. sglang 对齐
def test_sglang_pads_short_logprobs_on_the_left(tmp_path):
    """logprob 比 token 少：缺的必须补在**左侧**（前几个 token 无 logprob），不能补在右侧。"""
    payload = [{"meta_info": {"output_ids": [7, 8, 9], "output_token_logprobs": [-0.1, [-0.2, 9]]}}]
    eng = sglang_engine(Http([Resp(payload)]), tmp_path / "ckA")
    ids, mask = prompts()
    res = eng.rollout(ids, mask, 1, max_new_tokens=8)
    row = res.per_token_logps[0].tolist()
    got = [round(x, 4) for x in row[:3]]
    assert got == [0.0, -0.1, -0.2], f"左侧补齐/二元组解析不对：{got}"
    assert res.completion_mask[0, :3].tolist() == [1, 1, 1], "真实长度内的掩码必须为 1"


def test_sglang_truncates_long_logprobs_from_the_left(tmp_path):
    """logprob 比 token 多（含 prompt 尾部）：必须从左侧截掉多余的，保住尾部与 token 对齐。"""
    payload = [{"meta_info": {"output_ids": [7, 8], "output_token_logprobs": [-9.0, -8.0, -0.3, -0.4]}}]
    eng = sglang_engine(Http([Resp(payload)]), tmp_path / "ckB")
    ids, mask = prompts()
    res = eng.rollout(ids, mask, 1, max_new_tokens=8)
    got = [round(res.per_token_logps[0, i].item(), 4) for i in range(2)]
    assert got == [-0.3, -0.4], f"应从左侧截断保留尾部，实际 {got}"


def test_sglang_wraps_single_object_and_empty_completion(tmp_path):
    """服务只回一个对象（不是列表）时要包成列表；回答为空时不许崩，掩码全 0。"""
    payload = {"meta_info": {"output_ids": [], "output_token_logprobs": [-0.1]}}
    eng = sglang_engine(Http([Resp(payload)]), tmp_path / "ckC")
    ids, mask = prompts()
    res = eng.rollout(ids, mask, 1, max_new_tokens=8)
    assert res.completion_ids.size(0) == 1, "单个对象没有被包成列表"
    assert float(res.completion_mask.sum()) == 0.0, "空回答的掩码必须全 0"


# ---------------------------------------------------------------- 4. 同步失败闭合
def test_sglang_update_policy_raises_on_failure(tmp_path):
    """同步失败必须抛：失败的 update_policy 若静默继续，后续采样还是旧权重，损失会莫名发散。"""
    eng = sglang_engine(Http([Resp({}, 500, "server kaput")]), ckpt_dir=tmp_path / "ck0")
    model, _ = build()

    class Packed(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def state_dict(self, *a, **k):
            return self.inner.state_dict(*a, **k)

        def save_pretrained(self, path, state_dict=None, safe_serialization=True):
            assert safe_serialization is False, "必须走老式 pickle 格式以兼容更多 sglang 版本"
            (tmp_path / "ck0").mkdir(parents=True, exist_ok=True)
            (tmp_path / "ck0" / "config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(RuntimeError, match="update_policy failed"):
        eng.update_policy(Packed(model))
    assert any(c.endswith("/update_weights_from_disk") for c in eng.http.calls), "失败路径没有真的去调服务"


def test_sglang_update_policy_writes_half_weights(tmp_path):
    """成功路径：权重以 half 落盘、tokenizer 一起写、请求打到 /update_weights_from_disk，返回 True。"""
    http = Http([Resp({}, 200)])
    eng = sglang_engine(http, ckpt_dir=tmp_path / "ck1")
    model, _ = build()
    captured = {}

    class Packed(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def state_dict(self, *a, **k):
            return self.inner.state_dict(*a, **k)

        def save_pretrained(self, path, state_dict=None, safe_serialization=True):
            captured["dtype"] = {v.dtype for v in state_dict.values()}
            captured["safe_serialization"] = safe_serialization
            captured["path"] = path

    assert eng.update_policy(Packed(model)) is True
    assert captured["dtype"] == {torch.float16}, f"权重没转 half：{captured['dtype']}"
    assert captured["safe_serialization"] is False
    assert http.calls and http.calls[-1].endswith("/update_weights_from_disk"), f"请求地址不对：{http.calls}"
    assert eng.tokenizer.saved == 1, "tokenizer 没有一起写进共享目录"


# ---------------------------------------------------------------- 5. 探活与工厂
def test_health_and_flush_cache_never_raise(tmp_path):
    """探活失败返回 False（而不是抛），便于训练脚本做前置检查。"""
    ok = sglang_engine(Http([Resp({}, 200), Resp({}, 200)]), tmp_path / "h1")
    assert ok.health() is True
    assert ok.flush_cache() is True
    dead = sglang_engine(Http(get_boom=True), tmp_path / "h2")
    assert dead.health() is False, "服务没起来时 health 必须返回 False"
    bad = sglang_engine(Http([Resp({}, 503)]), tmp_path / "h3")
    assert bad.health() is False


def test_factory_rejects_unknown_engine():
    """未知引擎类型必须报错：悄悄回退到本地采样会让训练莫名变慢却查不出原因。"""
    mod = importlib.import_module("trainer.rollout_engine")
    model, _ = build()
    eng = mod.create_rollout_engine("torch", policy_model=model, tokenizer=Tok(), device="cpu")
    assert isinstance(eng, mod.TorchRolloutEngine)
    with pytest.raises(ValueError, match="不支持的引擎类型"):
        mod.create_rollout_engine("vllm", policy_model=model, tokenizer=Tok(), device="cpu")
