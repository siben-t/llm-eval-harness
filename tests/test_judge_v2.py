"""What version 2 added to judge_audit.py, each against data whose answer is known."""

import os
import random
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from judge_audit import (capability_leniency, dawid_skene, directional_bias, drift, ensemble_accuracy,  # noqa: E402
                         position_bias, repeatability, self_preference, shared_errors, true_pass_rate,
                         validate_binary, validate_pairwise)


def pair(i, first, second, verdicts, qualities=(0.5, 0.5), judge="j"):
    """One pair, shown both ways. `verdicts` are what the judge said in order 1 and order 2."""
    base = dict(pair_id=i, judge=judge)
    return [dict(base, order=1, first_model=first, second_model=second, first_quality=qualities[0],
                 second_quality=qualities[1], verdict=verdicts[0]),
            dict(base, order=2, first_model=second, second_model=first, first_quality=qualities[1],
                 second_quality=qualities[0], verdict=verdicts[1])]


def pairs(*groups):
    return validate_pairwise(pd.DataFrame([r for g in groups for r in g]))


# --- pairs ---------------------------------------------------------------------------------------

def test_the_interval_counts_pairs_not_verdicts():
    """A judge that always picks the same response, whatever the order, has no position bias, and
    100 pairs say so tightly. Counting 200 independent verdicts gave +-0.07."""
    steady = pairs(*[pair(i, "a", "b", ("first", "second")) for i in range(100)])
    r = position_bias(steady).loc["j"]
    assert r["position_bias"] == 0 and r["flip_rate"] == 0
    assert 0 < r["bias_ci_high"] < 0.02 and r["bias_ci_low"] == -r["bias_ci_high"]


def test_two_answers_from_the_same_model_are_still_two_answers():
    r = position_bias(pairs(*[pair(i, "a", "a", ("first", "first")) for i in range(30)])).loc["j"]
    assert r["flip_rate"] == 1.0 and r["position_bias"] == 0.5


@pytest.mark.parametrize("change, message", [
    (lambda rows: rows + [dict(rows[0])], "more than two"),
    (lambda rows: [dict(r, order=r["order"] + 1) for r in rows], "order must be 1 or 2"),
    (lambda rows: [rows[0], dict(rows[1], first_model="a", second_model="b")] + rows[2:], "swapped"),
    (lambda rows: [dict(r, verdict=None) for r in rows], "blank")])
def test_malformed_pairs_are_refused(change, message):
    rows = [r for i in range(3) for r in pair(i, "a", "b", ("first", "second"))]
    with pytest.raises(ValueError, match=message):
        validate_pairwise(pd.DataFrame(change(rows)))


def test_calling_everything_a_tie_is_not_a_preference():
    same = [pair(f"t{i}", "x", "y", ("tie", "tie")) for i in range(20)]
    mine = [pair(f"m{i}", "me", "y", ("tie", "tie"), (0.5 + d, 0.5)) for i, d in enumerate([0.05, -0.05] * 10)]
    r = self_preference(pairs(*same, *mine), {"j": "me"}).loc["j"]
    assert r["null_PIR"] == 0 and r["PIR"] == 0 and r["beta"] == 0


def test_a_stronger_model_is_not_self_preference():
    """The judge always picks the better answer. Its own model is better in 18 of 20 near-equal
    pairs, which counted plainly looks like a beta of 0.4."""
    third = [pair(f"t{i}", "x", "y", ("first", "second"), (0.55, 0.5)) for i in range(40)]
    own = [pair(f"m{i}", "me", "y", ("first", "second") if i < 18 else ("second", "first"),
                (0.55, 0.5) if i < 18 else (0.45, 0.5)) for i in range(20)]
    r = self_preference(pairs(*third, *own), {"j": "me"}).loc["j"]
    assert r["beta"] == pytest.approx(0) and r["own_quality_edge"] == pytest.approx(0.04)
    one_sided = self_preference(pairs(*third, *own[:18]), {"j": "me"}).loc["j"]
    assert np.isnan(one_sided["beta"])                      # better every time: the two can't be told apart
    level = [pair(f"e{i}", "me", "y", ("first", "second")) for i in range(20)]
    assert self_preference(pairs(*third, *level), {"j": "me"}).loc["j"]["beta"] == pytest.approx(0.5)


# --- verdicts --------------------------------------------------------------------------------------

def judged(n, truth_rate, fpr, fnr, seed=0, judge="j", examinee="m"):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        good = rng.random() < truth_rate
        passed = rng.random() >= fnr if good else rng.random() < fpr
        rows.append(dict(item_id=i, judge=judge, examinee=examinee, verdict=int(passed), truth=int(good)))
    return rows


def label_some(rows, per_side, seed=0):
    """Labels on `per_side` of what the judge passed and as many of what it failed."""
    rng = random.Random(seed)
    keep = {r["item_id"] for v in (0, 1) for r in rng.sample([r for r in rows if r["verdict"] == v], per_side)}
    return [r if r["item_id"] in keep else dict(r, truth=None) for r in rows]


def test_the_true_pass_rate_sees_through_a_lenient_judge():
    rows = judged(2000, 0.70, 0.60, 0.02)
    everything = validate_binary(pd.DataFrame(rows))
    real = everything["truth"].mean()
    r = true_pass_rate(validate_binary(pd.DataFrame(label_some(rows, 100)))).iloc[0]
    assert r["judge_says"] > real + 0.12 and not r["says_low"] <= real <= r["says_high"]
    assert r["truly_low"] <= real <= r["truly_high"] and r["n_labeled"] == 200
    full = true_pass_rate(everything).iloc[0]
    assert full["truly"] == pytest.approx(real) and full["truly_low"] < real < full["truly_high"]


def test_error_rates_are_not_fooled_by_how_the_labels_were_picked():
    """Half the labels are on passes and half on fails, though the judge passes far more. Counting
    the labeled rows alone puts the share of wrong answers passed near 0.3, not 0.6."""
    rows = judged(2000, 0.70, 0.60, 0.02)
    some = pd.DataFrame(label_some(rows, 100))
    labeled = some.dropna(subset=["truth"])
    naive = labeled[labeled["truth"] == 0]["verdict"].mean()
    r = directional_bias(validate_binary(some)).loc["j"]
    assert naive < 0.45 and r["FPR_ci_low"] <= 0.60 <= r["FPR_ci_high"] and abs(r["FPR"] - 0.60) < 0.12
    assert not r["complete"] and directional_bias(validate_binary(pd.DataFrame(rows))).loc["j", "complete"]


def test_nobody_checked_the_fails_so_anything_is_possible():
    rows = [dict(r, truth=r["truth"] if r["verdict"] else None) for r in judged(300, 0.7, 0.3, 0.1)]
    data = validate_binary(pd.DataFrame(rows))
    r = true_pass_rate(data).iloc[0]
    assert r["fails_unchecked"] and not r["passes_unchecked"] and r["truly_high"] - r["truly_low"] > 0.2
    assert np.isnan(directional_bias(data).loc["j", "FPR"])


def test_words_scores_and_defaults_are_accepted():
    df = validate_binary(pd.DataFrame([dict(item_id=i, judge="j", examinee="m", verdict=v, truth=t)
                                       for i, (v, t) in enumerate([("pass", "yes"), ("FAIL", ""), (True, None)])]))
    assert df["verdict"].tolist() == [1, 0, 1] and df["truth"].isna().tolist() == [False, True, True]
    with pytest.raises(ValueError, match="run column"):
        validate_binary(pd.DataFrame([dict(item_id=1, judge="j", examinee="m", verdict=1)] * 2))


def test_drift_compares_the_first_week_with_the_last_and_sees_both_kinds_of_error():
    rows = []
    for week in range(1, 11):
        for r in judged(400, 0.5, 0.05 + 0.03 * week, 0.30 - 0.02 * week, seed=week):
            rows.append(dict(r, item_id=f"{week}-{r['item_id']}", batch=f"week_{week}"))
    r = drift(validate_binary(pd.DataFrame(rows))).loc["j"]
    assert (r["first_batch"], r["last_batch"]) == ("week_1", "week_10")
    assert r["FPR_change_low"] > 0 and r["FNR_change_high"] < 0
    assert r["FPR_trend_p"] < 1e-6 and r["FNR_trend_p"] < 1e-3
    with pytest.raises(ValueError, match="two batches"):
        drift(validate_binary(pd.DataFrame([x for x in rows if x["batch"] == "week_1"])))


def test_leniency_with_one_examinee_or_a_judge_that_skipped_one():
    one = capability_leniency(validate_binary(pd.DataFrame(judged(100, 0.6, 0.2, 0.1)))).loc["j"]
    assert np.isnan(one["strong_minus_weak"])
    rows = judged(200, 0.9, 0.3, 0.1, 1, "a", "strong") + judged(200, 0.4, 0.1, 0.1, 2, "a", "weak") \
        + judged(200, 0.9, 0.3, 0.1, 3, "b", "strong")
    df = capability_leniency(validate_binary(pd.DataFrame(rows)))          # version 1: KeyError
    assert df.loc["a", "gap_ci_low"] < df.loc["a", "strong_minus_weak"] < df.loc["a", "gap_ci_high"]
    assert np.isnan(df.loc["b", "strong_minus_weak"])


def test_repeatability():
    rows = [dict(item_id=i, judge="j", examinee="m", run=k, verdict=int(i % 4 != 0 or k == 1))
            for i in range(40) for k in (1, 2)]
    r = repeatability(validate_binary(pd.DataFrame(rows))).loc["j"]
    assert r["same_verdict"] == 0.75 and r["low"] < 0.75 < r["high"] and r["n_items"] == 40


# --- several judges ----------------------------------------------------------------------------------

def test_two_judges_cannot_give_error_rates_without_truth():
    two = validate_binary(pd.DataFrame(judged(50, 0.6, 0.2, 0.1, 1, "a") + judged(50, 0.6, 0.2, 0.1, 2, "b")))
    with pytest.raises(ValueError, match="three judges"):
        dawid_skene(two)


def three(seed, copycat=False, examinees=("m",)):
    rng = random.Random(seed)
    rows = []
    for e in examinees:
        for i in range(1500):
            good = rng.random() < 0.6
            say = {j: (rng.random() >= 0.1 if good else rng.random() < 0.2) for j in "abc"}
            if copycat and rng.random() < 0.8:
                say["b"] = say["a"]
            rows += [dict(item_id=i, judge=j, examinee=e, verdict=int(v), truth=int(good)) for j, v in say.items()]
    return validate_binary(pd.DataFrame(rows))


def test_shared_mistakes_are_seen():
    apart, together = shared_errors(three(1)), shared_errors(three(1, copycat=True))
    assert 0.6 < apart.loc["a & b", "lift"] < 1.5
    assert together.loc["a & b", "lift"] > 3 and together.loc["a & c", "lift"] < 1.6


def test_the_same_question_answered_by_two_models_is_two_answers():
    """Version 1 pivoted on item_id alone and stopped with a duplicate-index error."""
    data = three(2, examinees=("m", "n"))
    rates, posterior = dawid_skene(data)
    assert len(posterior) == 3000 and rates.attrs["converged"]
    assert (rates["FPR_est"] - 0.2).abs().max() < 0.05 and (rates["FNR_est"] - 0.1).abs().max() < 0.05
    assert ensemble_accuracy(data, posterior)["dawid_skene_vote"] > 0.9
