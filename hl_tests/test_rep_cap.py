"""评分器：rep_penalty 的 cap 只能当「上限」，不能当「放缩系数」。

docstring 写的是「重复率 = (总数 - 去重数)/总数，再乘系数并裁剪到 cap」。
现在的实现 `dup * cap * 2 / len(grams)` 把 cap 乘进了分子，于是：
    cap=0.5 与 cap=5 对同一段文本给出 10 倍差异的惩罚，
且任何重复率 >= 50% 的文本都直接顶到 cap，奖励塑形信号被削平（50% 重复与 100% 重复同罚）。
契约：未触顶时结果与 cap 无关；触顶时等于 cap。
"""
from trainer.trainer_utils import rep_penalty

# 11 个 token → 9 个 3-gram，其中 (cat,dog,fox) 出现两次 → 重复率 = 1/9
MILD = "cat dog fox sun rain tree hill lake cat dog fox"
# 10 个相同 token → 8 个 3-gram 全同 → 重复率 = 7/8
HEAVY = "cat cat cat cat cat cat cat cat cat cat"


def test_cap_is_not_a_scale_factor():
    """同一段文本，cap 只负责裁剪，不应改变未触顶时的数值。"""
    a = rep_penalty(MILD, cap=0.5)
    b = rep_penalty(MILD, cap=5.0)
    assert abs(a - b) < 1e-9, f"cap 被当成了放缩系数：cap=0.5 -> {a}, cap=5 -> {b}"


def test_value_matches_duplicate_ratio():
    """未触顶时惩罚 = 2 × 重复率（1/9 重复 → 约 0.2222）。"""
    assert abs(rep_penalty(MILD, cap=5.0) - 2 * (1 / 9)) < 1e-9


def test_saturates_at_cap():
    """真顶到上限时等于 cap，且高重复不低于低重复。"""
    assert rep_penalty(HEAVY, cap=0.5) == 0.5
    assert rep_penalty(HEAVY, cap=5.0) > rep_penalty(MILD, cap=5.0)


def test_low_cap_clips_instead_of_scaling():
    """低到会触顶的 cap（0.1）必须给出 0.1 本身，而不是「重复率 × cap」这种被放缩过的小数。"""
    assert rep_penalty(MILD, cap=0.1) == 0.1


def test_unclipped_value_is_two_times_ratio():
    """高到不会触顶的 cap（5.0）下，值只由重复率决定：HEAVY 的 3-gram 重复率 7/8 → 1.75。"""
    assert abs(rep_penalty(HEAVY, cap=5.0) - 2 * (7 / 8)) < 1e-9
