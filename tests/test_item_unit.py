"""The item is the unit: several verdicts about one question are not several questions. And what a
golden set judged again, or a team of raters, needs from the checks built on that."""

import json
import os
import random
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import golden                                                  # noqa: E402
import judge_audit                                             # noqa: E402
from common import in_order                                    # noqa: E402
from judge_audit import (capability_leniency, directional_bias, drift, position_bias, repeatability,  # noqa: E402
                         self_preference, shared_errors, validate_binary, validate_pairwise)
from stats import (cohen_kappa, independent, kappa_of, mean_ci, paired_by, paired_ci, rate, rate_by,  # noqa: E402
                   trend_p)


def csv(path, rows) -> str:
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def ran(main, *args):
    return main([*map(str, args), "--quiet"])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verdicts(items=60, models=1, months=1, seed=0, late=0.0, judge="j"):
    """A judge that slips on some questions, and then for every model that answered them alike."""
    rng, rows = random.Random(seed), []
    for i in range(items):
        good, slip, moved = i % 2, rng.random() < 0.3, rng.random() < late
        for t in range(months):
            said = int(good or slip or (moved and t == months - 1))
            rows += [dict(item_id=f"q{i}", judge=judge, examinee=f"m{m}", verdict=said, truth=good, batch=f"month_{t}")
                     for m in range(models)]
    return pd.DataFrame(rows)


# --- the arithmetic ----------------------------------------------------------------------------------

def test_without_repeats_nothing_changes():
    hits, d = np.array([1, 0, 0, 1, 1] * 8), np.array([1.0, 0, 0, -1, 0] * 8)
    assert rate_by(hits, range(40)) == rate(24, 40) and paired_by(d, range(40)) == paired_ci(d)
    assert independent(hits, range(40)) == 1.0 and np.isnan(rate_by([], [])[0])


def test_copies_of_a_row_add_no_evidence():
    hits, d = np.array([1, 0, 0, 1, 1] * 8), np.array([1.0, 0, 0, -1, 0] * 8)
    once, eight = mean_ci(hits), rate_by(np.repeat(hits, 8), np.repeat(np.arange(40), 8))
    assert eight == pytest.approx(once) and rate(24 * 8, 40 * 8)[1] > eight[1] + 0.05
    assert paired_by(np.repeat(d, 8), np.repeat(np.arange(40), 8))[1] < paired_ci(np.repeat(d, 8))[1] - 0.05
    assert independent(np.repeat(hits, 8), np.repeat(np.arange(40), 8)) == pytest.approx(1 / 8, rel=0.1)


def test_kappa_for_any_labels_is_the_usual_one_for_two():
    rng = np.random.default_rng(2)
    a, b = rng.integers(0, 2, 50), rng.integers(0, 2, 50)
    table = [int(((a == i) & (b == j)).sum()) for i, j in ((1, 1), (1, 0), (0, 1), (0, 0))]
    assert kappa_of(a, b) == pytest.approx(cohen_kappa(*table))
    assert kappa_of(list("abcabc"), list("abcabc")) == pytest.approx(1.0)
    assert np.isnan(kappa_of(["a"] * 5, ["a"] * 5)) and np.isnan(kappa_of([], []))


# --- several models on the same questions ----------------------------------------------------------------

def test_eight_models_on_one_question_are_not_eight_questions():
    """The judge slips on a question for all eight, so 480 verdicts say what 60 do."""
    one, eight = (directional_bias(validate_binary(verdicts(models=m))).loc["j"] for m in (1, 8))
    assert eight["FPR"] == one["FPR"] and eight["n"] == 480 and eight["n_items"] == 60
    for end in ("FPR_ci_low", "FPR_ci_high", "bias_ci_low", "bias_ci_high"):
        assert eight[end] == pytest.approx(one[end], abs=0.02)
    alone = rate(eight["fp"], eight["fp"] + eight["tn"])
    assert alone[2] - alone[1] < 0.5 * (eight["FPR_ci_high"] - eight["FPR_ci_low"])


def test_the_same_with_labels_on_almost_every_row():
    df = verdicts(models=8)
    df.loc[::40, "truth"] = np.nan
    some, every = (directional_bias(validate_binary(d)).loc["j"] for d in (df, verdicts(models=8)))
    assert not some["complete"]
    assert some["FPR_ci_high"] - some["FPR_ci_low"] > 0.8 * (every["FPR_ci_high"] - every["FPR_ci_low"])


def test_judges_that_slip_together_are_not_separate_evidence():
    three = pd.concat([verdicts(models=2, judge=j) for j in "abc"])
    three.loc[three["examinee"] == "m1", "truth"] = [int(i % 10 > 0) for i in range(180)]        # two unlike examinees
    table = capability_leniency(validate_binary(three))
    width = table["gap_ci_high"] - table["gap_ci_low"]
    assert width["ALL"] > 0.9 * width["a"]
    pair = shared_errors(validate_binary(pd.concat([verdicts(models=8, judge=j) for j in "ab"]))).iloc[0]
    assert pair["n"] == 480 and pair["high"] - pair["low"] > 2 * (rate(pair["both_wrong"] * 480, 480)[2] - pair["both_wrong"])


def test_a_gate_does_not_open_on_copies(tmp_path):
    """48 wrong answers with 4 let through is 8.3%, and might be 20%. Ten models each make 480 of them,
    and the interval on 480 would clear a limit of 0.15."""
    rows = [dict(item_id=f"q{i}", judge="j", examinee=f"m{m}", verdict=int(i < 4), truth=0) for i in range(48) for m in range(10)]
    file, out = csv(tmp_path / "v.csv", rows), tmp_path / "o.json"
    assert rate(40, 480)[2] < 0.15
    assert ran(judge_audit.main, "--binary", file, "--fail-fpr", 0.15, "--json", out) == 1
    r = next(r for r in read(out)["readings"] if r["check"] == "wrong answers passed")
    assert r["state"] == "not settled" and r["n"] == 48 and r["unit"] == "items with a wrong answer"


# --- several pairs on the same prompt ---------------------------------------------------------------------

def pairs(prompts=40, copies=1, name=True):
    rng, rows = random.Random(1), []
    for p in range(prompts):
        lean, better = rng.random() < 0.3, rng.random() < 0.5
        for k in range(copies):
            for order in (1, 2):
                x, y = ("own", "b") if p % 2 else ("b", "c")
                first, second = (x, y) if order == 1 else (y, x)
                said = "first" if lean or (first == x) == better else "second"
                rows.append(dict(pair_id=f"{p}_{k}", judge="j", order=order, first_model=first, second_model=second,
                                 first_quality=0.5, second_quality=0.5, verdict=said, **({"item_id": f"p{p}"} if name else {})))
    return pd.DataFrame(rows)


def test_six_pairs_on_one_prompt_are_one_prompt():
    one, six, blind = (validate_pairwise(d) for d in (pairs(), pairs(copies=6), pairs(copies=6, name=False)))
    for table, low, high in ((position_bias, "bias_ci_low", "bias_ci_high"), (position_bias, "flip_ci_low", "flip_ci_high"),
                             (lambda d: self_preference(d, {"j": "own"}), "beta_ci_low", "beta_ci_high")):
        a, b, c = (table(d).loc["j"] for d in (one, six, blind))
        assert b[high] - b[low] == pytest.approx(a[high] - a[low], rel=0.15)
        assert c[high] - c[low] < 0.6 * (b[high] - b[low])
    assert position_bias(six).loc["j", "n_units"] == 40 and position_bias(blind).loc["j", "n_units"] == 240


def test_a_pair_belongs_to_one_prompt(tmp_path):
    df = pairs()
    df.loc[df["order"] == 2, "item_id"] = "p_other"
    assert ran(judge_audit.main, "--pairwise", csv(tmp_path / "p.csv", df)) == 2


# --- a golden set judged again every month ------------------------------------------------------------------

def test_a_golden_set_judged_again_is_compared_with_itself(tmp_path):
    """200 wrong answers. 20 were let through in the first month and 32 in the last, the same 20 among
    them. As two samples of strangers that is p = 0.07. Item by item it is 12 against 0."""
    rows = [dict(item_id=f"q{i}", judge="j", verdict=int(i < (20 if t < 2 else 32)), truth=0, batch=f"2026-{t + 1}")
            for i in range(200) for t in range(3)]
    d = drift(validate_binary(pd.DataFrame(rows).assign(examinee="all"))).loc["j"]
    assert d["FPR_change"] == pytest.approx(0.06) and d["FPR_change_low"] > 0 and d["FPR_p_value"] < 0.001
    assert d["FPR_n"] == 200
    out = tmp_path / "o.json"
    assert ran(judge_audit.main, "--binary", csv(tmp_path / "v.csv", rows), "--fail-drift", 0.02, "--monitor", "--json", out) == 1
    shown = {r["check"]: r["value"] for r in read(out)["readings"]}
    assert shown["wrong answers passed"] == pytest.approx(0.16)          # the judge as it is now, not as it was


def test_new_items_every_month_are_still_strangers():
    rows = [dict(item_id=f"q{t}_{i}", judge="j", examinee="all", verdict=int(i < 20 + 12 * t), truth=0, batch=t)
            for i in range(200) for t in range(2)]
    d = drift(validate_binary(pd.DataFrame(rows))).loc["j"]
    assert 0.05 < d["FPR_p_value"] < 0.10 and d["FPR_n"] == 400


def test_drift_over_many_models_counts_questions():
    one, eight = (drift(validate_binary(verdicts(items=80, models=m, months=3, late=0.5))).loc["j"] for m in (1, 8))
    assert eight["FPR_change"] == pytest.approx(one["FPR_change"])
    assert eight["FPR_change_low"] == pytest.approx(one["FPR_change_low"], abs=0.04)
    assert eight["FPR_trend_p"] == pytest.approx(one["FPR_trend_p"], rel=0.6)
    assert eight["FPR_trend_p"] > 20 * trend_p([64, 64, 192], [320, 320, 320])


def test_two_verdicts_on_an_answer_in_one_batch_still_need_a_run():
    df = pd.concat([verdicts(months=2), verdicts(months=2).head(1)])
    with pytest.raises(ValueError, match="run column"):
        validate_binary(df)


def test_repeating_itself_is_not_the_same_as_drifting():
    """The same verdict twice in every batch, and another one in the next batch."""
    rows = [dict(item_id=f"q{i}", judge="j", examinee="m", verdict=t, truth=0, batch=t, run=k)
            for i in range(30) for t in range(2) for k in range(2)]
    df = validate_binary(pd.DataFrame(rows))
    assert repeatability(df).loc["j", "same_verdict"] == 1.0 and drift(df).loc["j", "FPR_change"] == 1.0


# --- uplift for labels that are not yes or no, and for a team ----------------------------------------------------

LABELS = ["compliant", "borderline", "violation"]


@pytest.fixture
def team(tmp_path):
    rng = random.Random(4)
    truth = {f"c{i}": rng.choice(LABELS) for i in range(150)}

    def labels(name, raters, right):
        rows = [dict(item_id=i, annotator=r, label=t if rng.random() < right else rng.choice([x for x in LABELS if x != t]))
                for i, t in truth.items() for r in raters]
        return csv(tmp_path / name, rows)
    gold = csv(tmp_path / "gold.csv", [dict(item_id=i, truth=t) for i, t in truth.items()])
    return gold, labels("v1.csv", ["r1", "r2", "r3"], 0.70), labels("v2.csv", ["r1", "r2", "r3"], 0.90), tmp_path


def uplift(gold, before, after, *args):
    return ran(golden.main, "uplift", "--golden", gold, "--before", before, "--after", after, "--map", "judge=annotator",
               "--map", "verdict=label", *args)


def test_uplift_reads_any_labels_and_a_whole_team(team):
    gold, v1, v2, tmp = team
    out = tmp / "o.json"
    assert uplift(gold, v1, v2, "--all-judges", "--margin", 0.05, "--json", out) == 0
    r = read(out)["uplift"]
    assert r["n"] == 150 and r["labels"] == sorted(LABELS) and r["on_one_side_only"] == 0
    assert r["old"] == pytest.approx(0.70, abs=0.05) and r["new"] == pytest.approx(0.90, abs=0.04)
    assert uplift(gold, v1, v2, "--judge", "r2", "--margin", 0.05) == 0
    assert uplift(gold, v2, v1, "--all-judges", "--margin", 0.05) == 1
    assert uplift(gold, v1, v2, "--margin", 0.05) == 2                                       # three raters: which?
    assert uplift(gold, v1, v2, "--judge", "r2", "--all-judges") == 2


def test_a_label_spelled_another_way_is_not_an_uplift(team):
    """Before the fix the file says "violates". Counted as wrong, every one of them would be put right."""
    gold, _, v2, tmp = team
    with open(v2, encoding="utf-8") as f:
        text = f.read()
    (tmp / "old.csv").write_text(text.replace("violation", "violates"), encoding="utf-8")
    assert uplift(gold, tmp / "old.csv", v2, "--all-judges", "--margin", 0.05) == 2
    (tmp / "caps.csv").write_text(text.replace("violation", " Violation "), encoding="utf-8")
    out = tmp / "o.json"
    assert uplift(gold, tmp / "caps.csv", v2, "--all-judges", "--json", out) == 0 and read(out)["uplift"]["change"] == 0


def test_labels_the_golden_set_lacks_can_be_named(team):
    gold, v1, v2, tmp = team
    with open(v1, encoding="utf-8") as f:
        (tmp / "odd.csv").write_text(f.read().replace("borderline", "unsure", 3), encoding="utf-8")
    assert uplift(gold, tmp / "odd.csv", v2, "--all-judges") == 2
    assert uplift(gold, tmp / "odd.csv", v2, "--all-judges", "--categories", ",".join(LABELS + ["unsure"])) == 0
    assert uplift(gold, tmp / "odd.csv", v2, "--all-judges", "--categories", "unsure,violation") == 2
    assert uplift(gold, v1, v2, "--all-judges", "--threshold", 0.5) == 2


def test_leaving_out_the_wrong_answers_is_not_an_uplift(team):
    """The second round is the first one without the rows that were wrong. Nobody got better."""
    gold, v1, _, tmp = team
    truth, first = pd.read_csv(gold).set_index("item_id")["truth"], pd.read_csv(v1)
    right = csv(tmp / "right.csv", first[first["label"] == first["item_id"].map(truth)])
    out = tmp / "o.json"
    assert uplift(gold, v1, right, "--all-judges", "--margin", 0.05) == 2
    assert uplift(gold, v1, right, "--all-judges", "--margin", 0.05, "--missing", "against", "--json", out) == 1
    assert read(out)["uplift"]["change"] == 0
    assert uplift(gold, v1, right, "--all-judges", "--margin", 0.05, "--missing", "drop", "--json", out) == 1
    assert read(out)["uplift"]["change"] == 0


def test_a_team_without_its_weakest_rater_is_not_the_same_team(team):
    gold, _, v2, tmp = team
    first = pd.read_csv(v2)
    first.loc[first["annotator"] == "r1", "label"] = "violation"                             # r1 always says so
    before, after = csv(tmp / "b.csv", first), csv(tmp / "a.csv", first[first["annotator"] != "r1"])
    assert uplift(gold, before, after, "--all-judges", "--margin", 0.05) == 2
    assert uplift(gold, before, after, "--all-judges", "--margin", 0.05, "--missing", "drop") == 1


def test_a_rater_may_be_replaced_and_it_says_so(team, capsys):
    gold, v1, v2, tmp = team
    new = csv(tmp / "new.csv", pd.read_csv(v2).replace({"annotator": {"r1": "r4"}}))
    out = tmp / "o.json"
    assert golden.main(["uplift", "--golden", gold, "--before", v1, "--after", new, "--all-judges", "--margin", "0.05",
                        "--map", "judge=annotator", "--map", "verdict=label", "--json", str(out)]) == 0
    assert "300 verdicts have no counterpart on the other side: part of the change is who judged" in capsys.readouterr().out
    r = read(out)["uplift"]
    assert r["judges"] == {"before": ["r1", "r2", "r3"], "after": ["r2", "r3", "r4"]} and r["on_one_side_only"] == 300


def test_leaving_out_the_bad_run_is_not_an_uplift(tmp_path):
    """Three runs of an item before, the third of them always wrong, and the first two of them after."""
    gold = csv(tmp_path / "g.csv", [dict(item_id=i, truth=1) for i in range(100)])
    rows = [dict(item_id=i, run=k, verdict=int(k < 3)) for i in range(100) for k in (1, 2, 3)]
    before, after = csv(tmp_path / "b.csv", rows), csv(tmp_path / "a.csv", [r for r in rows if r["run"] < 3])
    run = ["uplift", "--golden", gold, "--before", before, "--after", after, "--margin", 0.05, "--json", tmp_path / "o.json"]
    assert ran(golden.main, *run) == 2
    for missing in ("against", "drop"):
        assert ran(golden.main, *run, "--missing", missing) == 1 and read(tmp_path / "o.json")["uplift"]["change"] == 0


def test_a_first_round_with_fewer_verdicts_is_no_head_start(tmp_path):
    """The same verdicts, once before and three times after. Counted as misses, the two that aren't
    there before would make the first round look three times worse."""
    gold = csv(tmp_path / "g.csv", [dict(item_id=i, truth=1) for i in range(100)])
    before = csv(tmp_path / "b.csv", [dict(item_id=i, verdict=int(i % 3 > 0)) for i in range(100)])
    after = csv(tmp_path / "a.csv", [dict(item_id=i, run=k, verdict=int(i % 3 > 0)) for i in range(100) for k in range(3)])
    run = ["uplift", "--golden", gold, "--before", before, "--after", after, "--margin", 0.05]
    assert ran(golden.main, *run) == 2 and ran(golden.main, *run, "--missing", "against") == 1


def test_runs_need_no_common_names(tmp_path):
    def rows(name, right):
        return [dict(item_id=i, run=f"{name}{k}", verdict=int(i % 10 < right)) for i in range(100) for k in (1, 2)]
    gold = csv(tmp_path / "g.csv", [dict(item_id=i, truth=1) for i in range(100)])
    assert ran(golden.main, "uplift", "--golden", gold, "--before", csv(tmp_path / "b.csv", rows("old", 6)),
               "--after", csv(tmp_path / "a.csv", rows("new", 9)), "--margin", 0.05) == 0


def test_one_judge_that_skipped_an_item(tmp_path):
    gold = csv(tmp_path / "g.csv", [dict(item_id=i, truth=1) for i in range(100)])
    before = csv(tmp_path / "b.csv", [dict(item_id=i, verdict=int(i % 2)) for i in range(100)])
    after = csv(tmp_path / "a.csv", [dict(item_id=i, verdict=1) for i in range(90)])
    run = ["uplift", "--golden", gold, "--before", before, "--after", after, "--json", tmp_path / "o.json"]
    assert ran(golden.main, *run) == 2
    for missing, new in (("against", 0.9), ("drop", 1.0)):
        assert ran(golden.main, *run, "--missing", missing) == 0
        assert read(tmp_path / "o.json")["uplift"]["new"] == pytest.approx(new)


# --- which batch is the latest? ------------------------------------------------------------------------------

@pytest.mark.parametrize("names", [
    ["9", "10"], ["week_9", "week_10"], ["v1.9", "v1.10"], ["v3", "v7"], ["v1.9", "v2.0"], ["2026-09", "2026-10"],
    ["2026-12-31", "2027-01-01"], ["20261231", "20270101"], ["2026-Q4", "2027-Q1"], ["Q1", "Q2", "Q3"],
    ["1766000000", "1766090000"], ["2026-12-01T10:00:00Z", "2026-12-01T11:30:00Z"], ["1", "2", "3", "4", "5"],
    [f"batch_{i}" for i in range(1, 13)], [f"run{i}" for i in range(1, 5)], ["1", "2", "3", "4"], ["pilot_1", "pilot_2"],
    ["only"]])
def test_an_order_that_is_beyond_doubt(names):
    assert in_order(names) == in_order(names[::-1]) == in_order((names[::-1] + names) * 2) == names


@pytest.mark.parametrize("names", [
    ["Sep 2026", "Oct 2026"], ["august", "september", "october"], ["12/5/2025", "1/5/2026"], ["05-01-2027", "2026-01-05"],
    ["Q4 2025", "Q1 2026"], ["11", "12", "1"], ["month_12", "month_1"], ["week_52", "week_1"], ["10", "1"],
    ["Q3", "Q4", "Q1", "Q2"], ["Qtr3", "Qtr4", "Qtr1", "Qtr2"], ["Quartal 4", "Quartal 1", "Quartal 2", "Quartal 3"],
    ["H2", "H1"], [str(i) for i in range(1, 13)], [f"eval_month_{i}" for i in range(1, 13)],
    [f"mo_{i}" for i in range(1, 13)], [f"monthly_run_{i}" for i in range(1, 13)], [f"run_mensuel_{i}" for i in range(1, 13)],
    [f"quarterly_batch_{i}" for i in range(1, 5)], [f"weekly-run-{i}" for i in range(1, 53)], ["Semester 2", "Semester 1"], ["0925", "1025", "0126"], ["01122026", "15112026"],
    ["baseline", "fixed"], ["9", "week_10"], ["2026-1", "2026-01"], ["2026", "202611"], ["5.12.25", "1.1.26"],
    ["2026-Sep", "2026-Oct"]])
def test_an_order_that_has_to_be_given(names):
    for file in ([n for n in names for _ in range(3)], names[::-1], names * 3):          # whatever the file is sorted by
        with pytest.raises(ValueError, match="which of these batches is the latest"):
            in_order(file)


def months(first, last, broken=True):
    """The same 200 answers in two batches. By the second the judge passes every wrong one."""
    return [dict(item_id=f"q{i}", judge="j", verdict=int(good or (broken and batch == last)), truth=good, batch=batch)
            for batch in (first, last) for i in range(200) for good in [int(i < 100)]]


def test_an_old_verdict_does_not_speak_for_the_judge(tmp_path):
    """By the alphabet October comes before September, and the September verdicts are fine."""
    for first, last in (("Sep 2026", "Oct 2026"), ("12/5/2025", "1/5/2026"), ("12", "1")):
        file = csv(tmp_path / "v.csv", months(first, last))
        for gate in (["--fail-fpr", 0.10], ["--fail-drift", 0.10]):
            assert ran(judge_audit.main, "--binary", file, *gate) == 2
            assert ran(judge_audit.main, "--binary", file, *gate, "--batches", f"{first},{last}") == 1
        for wrong in (f"{first},nonesuch", first, f"{first},{last},{first}"):
            assert ran(judge_audit.main, "--binary", file, "--fail-fpr", 0.10, "--batches", wrong) == 2
        assert ran(judge_audit.main, "--binary", csv(tmp_path / "ok.csv", months(first, last, False)), "--fail-fpr", 0.10,
                   "--fail-drift", 0.10, "--batches", f"{first},{last}") == 0


def test_three_months_of_new_items_are_put_in_order_too(tmp_path):
    rows = [dict(item_id=f"{b}_{i}", judge="j", verdict=int(b == "october"), truth=0, batch=b)
            for b in ("august", "september", "october") for i in range(100)]
    file, out = csv(tmp_path / "v.csv", rows), tmp_path / "o.json"
    assert ran(judge_audit.main, "--binary", file, "--fail-drift", 0.10) == 2
    assert ran(judge_audit.main, "--binary", file, "--fail-drift", 0.10, "--batches", "august,september,october") == 1
    assert ran(judge_audit.main, "--binary", file, "--json", out) == 0 and "drift" not in read(out)      # nobody asked


def test_answers_that_vanished_from_the_last_batch_are_mentioned(tmp_path, capsys):
    rows = [r for r in months("2026-01", "2026-02", False) if not (r["batch"] == "2026-02" and r["item_id"] in ("q3", "q150"))]
    assert judge_audit.main(["--binary", csv(tmp_path / "v.csv", rows)]) == 0
    assert "2 answers of the first batch have no verdict in the last" in capsys.readouterr().out


def test_ratings_are_labels_too(tmp_path):
    rows = [dict(item_id=i, truth=i % 5 + 1) for i in range(60)]
    gold = csv(tmp_path / "g.csv", rows)
    before = csv(tmp_path / "b.csv", [dict(item_id=r["item_id"], verdict=float(max(r["truth"] - (r["item_id"] % 3 == 0), 1))) for r in rows])
    after = csv(tmp_path / "a.csv", [dict(item_id=r["item_id"], verdict=r["truth"]) for r in rows])
    out = tmp_path / "o.json"
    assert ran(golden.main, "uplift", "--golden", gold, "--before", before, "--after", after, "--margin", 0.05, "--json", out) == 0
    assert read(out)["uplift"]["new"] == 1.0 and read(out)["uplift"]["old"] == pytest.approx(44 / 60)


def test_uplift_counts_questions_and_not_answers(tmp_path):
    """Ten questions were put right for each of eight models. That is ten items, not eighty."""
    def rows(fixed):
        return [dict(item_id=f"q{i}", examinee=f"m{m}", verdict=int(i >= 10 or fixed)) for i in range(60) for m in range(8)]
    gold = csv(tmp_path / "g.csv", [dict(item_id=f"q{i}", examinee=f"m{m}", truth=1) for i in range(60) for m in range(8)])
    out = tmp_path / "o.json"
    assert ran(golden.main, "uplift", "--golden", gold, "--before", csv(tmp_path / "b.csv", rows(False)),
               "--after", csv(tmp_path / "a.csv", rows(True)), "--margin", 0.10, "--json", out) == 1
    r = read(out)["uplift"]
    assert r["n"] == 60 and r["wins"] == 10 and r["change"] == pytest.approx(1 / 6) and r["low"] < 0.10


def test_the_example_report_is_what_the_readme_command_writes(tmp_path):
    out, data = tmp_path / "o.json", os.path.join(ROOT, "data")
    own = [x for j in ("alpha", "beta", "gamma") for x in ("--own", f"judge_{j}=model_{j}")]
    assert ran(judge_audit.main, "--pairwise", os.path.join(data, "judge_pairwise.jsonl"), "--binary",
               os.path.join(data, "judge_binary.jsonl"), *own, "--fail-position-bias", 0.10, "--fail-beta", 0.15,
               "--fail-drift", 0.10, "--json", out) == 1
    with open(os.path.join(data, "judge_audit_example.json"), encoding="utf-8") as f:
        kept = json.load(f)
    fresh = read(out)
    assert kept["made_by"] == fresh["made_by"] and len(kept["readings"]) == len(fresh["readings"])
    for a, b in zip(kept["readings"], fresh["readings"]):
        assert (a["check"], a["subject"], a["state"], a["n"], a.get("to_settle")) == (
            b["check"], b["subject"], b["state"], b["n"], b.get("to_settle"))
        assert a["value"] == pytest.approx(b["value"], nan_ok=True)
