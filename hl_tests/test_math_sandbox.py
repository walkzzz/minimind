"""评分器：safe_math_eval 的异常契约。

函数 docstring 写明「解析/类型错误统一收敛成 ValueError，调用方只需处理一种异常」，
所以任何非法/病态输入都必须落成 ValueError —— 不能被 ZeroDivisionError 之类漏出去，
否则调用它的工具链（eval_toolcall / train_agent / web_demo）在模型吐出 "1/0" 时直接崩。
同时必须真的算得对，且拒绝任意代码执行。
"""
import pytest

from trainer.trainer_utils import safe_math_eval

PATHOLOGICAL = [
    "1/0",                    # 除零
    "3 % 0",                  # 取模零
    "sqrt(-1)",               # 定义域外 → ValueError
    "9**9**9",                # 幂爆
    "10**99999",              # 幂爆
    "2.0**9999",              # 浮点幂爆
    "__import__('os')",       # 代码注入
    "open('x')",              # IO 注入
    "a.b",                    # 属性访问
    "(1).__class__",          # 类型穿透
    "",                       # 空表达式
    "1 +",                    # 语法错误
]


def test_correct_math():
    assert safe_math_eval("1+2*3") == 7
    assert safe_math_eval("sqrt(16)") == 4.0
    assert safe_math_eval("2^10") == 1024  # 中文/LaTeX 风格 ^ 也要能认
    assert abs(safe_math_eval("pi") - 3.141592653589793) < 1e-12


def test_result_type_is_number_not_bool():
    """整数表达式要回 int：bool 是 int 的子类，一旦收敛成 True/False 参与后续比较就会出现「1 == True」这类假通过。"""
    assert isinstance(safe_math_eval("2^10"), int)
    assert not isinstance(safe_math_eval("1+2"), bool)


@pytest.mark.parametrize("expr", PATHOLOGICAL)
def test_rejects_with_valueerror(expr):
    # 异常消息必须带内容：调用方要把 str(e) 回灌给模型做自我纠错，空消息等于没有线索
    with pytest.raises(ValueError) as excinfo:
        safe_math_eval(expr)
    assert str(excinfo.value).strip(), f"{expr!r} 被拒了但没给出任何诊断信息"
