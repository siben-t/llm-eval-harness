"""stats.py against published values and against itself. validation/check.py compares it with
scipy and statsmodels and measures how often each interval holds the truth."""

import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from stats import (change, combine, error_rates, fisher_exact, mean_ci, paired_ci, rate, sign_test, t_95,  # noqa: E402
                   trend_p, true_rate_ci, wilson_ci)


def test_newcombe_published_example():
    """Newcombe (1998), method 10, table II (a): 56/70 against 48/80 gives 0.0524 to 0.3339."""
    _, low, high = combine([(1, *rate(56, 70)), (-1, *rate(48, 80))])
    assert (round(low, 4), round(high, 4)) == (0.0524, 0.3339)


def test_exact_tests_by_hand():
    assert sign_test(9, 0) == pytest.approx(2 / 2 ** 9) and sign_test(3, 3) == 1.0 and sign_test(0, 0) == 1.0
    assert sign_test(8, 2) == pytest.approx(2 * (1 + 10 + 45) / 1024)
    # Fisher's tea: four cups of each, three of four named correctly
    assert fisher_exact(3, 4, 1, 4) == pytest.approx(34 / 70)
    assert fisher_exact(0, 5, 5, 5) == pytest.approx(2 / 252)


def test_change_uses_the_exact_test_when_counts_are_small():
    small, large = change(0, 5, 5, 5), change(100, 400, 140, 400)
    assert small["p"] == pytest.approx(2 / 252) and large["value"] == pytest.approx(0.1)
    assert large["low"] > 0 and large["p"] < 0.01 and math.isnan(change(0, 0, 1, 2)["value"])


def test_t_reaches_the_tabled_values():
    for df, value in ((1, 12.706), (2, 4.303), (5, 2.571), (10, 2.228), (30, 2.042), (120, 1.980)):
        assert t_95(df) == pytest.approx(value, abs=0.004)


def test_paired_interval():
    assert paired_ci([0.0] * 50)[1] < 0 < paired_ci([0.0] * 50)[2]          # no change seen is not proof of none
    assert paired_ci([0.0] * 5000)[2] < 0.002
    value, low, high = paired_ci([1] * 12 + [-1] * 4 + [0] * 84)
    assert value == pytest.approx(0.08) and low == pytest.approx((8 - 1.959964 * math.sqrt(18 - 64 / 102)) / 102)
    small = paired_ci([0.01, -0.01] * 50)                                   # graded scores that hardly move: one
    assert small[1] == pytest.approx(-0.037, abs=0.001)                     # item in 27 could still collapse
    assert -0.001 < paired_ci([0.01, -0.01] * 5000)[1] < 0                  # and in 10,000 that is ruled out


def test_a_score_that_hardly_varies_still_leaves_room_for_a_rare_failure():
    assert mean_ci([0.9] * 30)[1] < 0.80 and mean_ci([0.9] * 3000)[1] > 0.89
    assert mean_ci([1.0] * 12)[1:] == pytest.approx(wilson_ci(12, 12))      # plain passes and fails: Wilson
    rng = np.random.default_rng(0)
    missed = {"mean": 0, "change": 0}
    for _ in range(2000):                                                   # one task in twenty scores 0
        zero = rng.random(60) < 0.05
        missed["mean"] += mean_ci(np.where(zero, 0.0, 0.95))[1] > 0.95 * 0.95
        missed["change"] += paired_ci(np.where(zero, -1.0, 0.01))[1] > 0.95 * 0.01 - 0.05
    assert max(missed.values()) <= 0.025 * 2000, missed                     # the spread alone: one in six


def test_mean_interval_weighs_runs_and_counts_tasks():
    assert mean_ci([]) != mean_ci([]) or math.isnan(mean_ci([])[0])
    assert mean_ci([1, 0], [3, 1])[0] == 0.75
    many, few = mean_ci([0.5, 0.7] * 50), mean_ci([0.5, 0.7] * 5)
    assert many[2] - many[1] < few[2] - few[1]


def test_trend_sees_what_the_endpoints_miss():
    assert trend_p([5, 9, 14, 18, 23], [100] * 5) < 0.001 and trend_p([10] * 5, [100] * 5) > 0.99
    assert math.isnan(trend_p([0, 0], [10, 10]))


def test_true_rate_with_everything_known_and_with_a_side_unknown():
    value, low, high = true_rate_ci(80, 20, 80, 60, 20, 5)
    assert value == pytest.approx(0.65) and low < 0.65 < high
    value, low, high = true_rate_ci(80, 20, 80, 60, 0, 0)
    assert low < 0.60 and high > 0.80                                       # the fails could be all bad or all good


def test_error_rates_reduce_to_the_plain_ones_when_everything_is_labeled():
    r = error_rates(80, 20, 80, 60, 20, 5)
    assert r["FPR"] == rate(20, 35) and r["FNR"] == rate(5, 65)
    part = error_rates(800, 200, 80, 60, 20, 5)                             # the same shares from a tenth of the labels
    assert part["FPR"][0] == pytest.approx(20 / 35) and part["FPR"][1] < 20 / 35 < part["FPR"][2]
    assert part == error_rates(800, 200, 80, 60, 20, 5)                     # seeded
    assert np.isnan(error_rates(800, 200, 80, 60, 0, 0)["FPR"]).all()


def test_wilson_never_leaves_zero_to_one():
    for n in (1, 7, 50):
        for k in range(n + 1):
            low, high = wilson_ci(k, n)
            assert 0 <= low <= k / n <= high <= 1


def test_no_p_value_is_printed_as_zero():
    from common import p_text
    assert p_text(3e-9) == "p < 0.0001" and p_text(0.0123) == "p = 0.0123" and p_text(1.0) == "p = 1.0000"
