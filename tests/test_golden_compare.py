"""compare.py and golden.py, against changes and error rates that were put there."""

import csv
import json
import os
import random
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import compare                                                 # noqa: E402
import golden                                                  # noqa: E402


def table(path, rows) -> str:
    with open(path, "w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    return str(path)


def scores(path, values, **extra):
    return table(path, [dict(item_id=f"q{i}", score=v, **{k: f(i) for k, f in extra.items()})
                        for i, v in enumerate(values)])


def ran(main, *args):
    return main([*map(str, args), "--quiet"])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


# --- compare ------------------------------------------------------------------------------------

def test_a_small_steady_gain_is_seen_when_items_are_matched(tmp_path):
    """Ten items of 200 go from wrong to right and none the other way. Matched, that is p = 0.002.
    As two separate dashboards, 80% against 85%, it is p = 0.19."""
    old = [int(i >= 40) for i in range(200)]
    new = [int(i >= 30) for i in range(200)]
    out = tmp_path / "o.json"
    a, b = scores(tmp_path / "a.csv", old), scores(tmp_path / "b.csv", new)
    assert ran(compare.main, "--old", a, "--new", b, "--margin", 0.02, "--json", out) == 0
    r = read(out)["overall"]
    assert (r["wins"], r["losses"], r["ties"]) == (10, 0, 190) and r["change"] == pytest.approx(0.05)
    assert r["low"] > 0 and r["p"] < 0.01 and read(out)["verdict"] == "better"


def test_no_difference_on_ten_items_is_not_proof_of_no_loss(tmp_path):
    a = scores(tmp_path / "a.csv", [1] * 8 + [0] * 2)
    assert ran(compare.main, "--old", a, "--new", a, "--margin", 0.02) == 1            # identical, and too few
    assert ran(compare.main, "--old", a, "--new", a, "--margin", 0.02, "--monitor") == 0
    b = scores(tmp_path / "b.csv", [1] * 800 + [0] * 200)
    assert ran(compare.main, "--old", b, "--new", b, "--margin", 0.02) == 0


def test_a_gain_overall_can_hide_a_loss_in_one_category(tmp_path):
    kind = dict(category=lambda i: "safety" if i < 40 else "general")
    a = scores(tmp_path / "a.csv", [1] * 40 + [int(i % 2) for i in range(160)], **kind)
    b = scores(tmp_path / "b.csv", [int(i % 3 > 0) for i in range(40)] + [1] * 160, **kind)
    out = tmp_path / "o.json"
    both = ["--old", a, "--new", b, "--margin", 0.02, "--by", "category", "--json", out]
    assert ran(compare.main, *both) == 0 and read(out)["overall"]["change"] > 0.3
    assert ran(compare.main, *both, "--margin-by", 0.02) == 1
    assert read(out)["by"]["safety"]["high"] < 0 and "safety" in read(out)["gates"]["failures"][0]


def test_items_that_went_missing_are_not_left_out_quietly(tmp_path):
    a, b = scores(tmp_path / "a.csv", [1] * 100), scores(tmp_path / "b.csv", [1] * 90)
    out = tmp_path / "o.json"
    assert ran(compare.main, "--old", a, "--new", b) == 2
    assert ran(compare.main, "--old", a, "--new", b, "--missing", "drop", "--json", out) == 0
    assert read(out)["overall"]["change"] == 0 and read(out)["items_on_one_side"] == 10
    assert ran(compare.main, "--old", a, "--new", b, "--missing", "fail", "--json", out) == 0
    assert read(out)["overall"]["change"] == pytest.approx(-0.10)


def test_repeats_of_an_item_count_once(tmp_path):
    rows = [dict(item_id=f"q{i}", score=int(k < 3)) for i in range(20) for k in range(5)]
    a, out = table(tmp_path / "a.csv", rows), tmp_path / "o.json"
    b = scores(tmp_path / "b.csv", [1] * 20)
    assert ran(compare.main, "--old", a, "--new", b, "--json", out) == 0
    assert read(out)["items"] == 20 and read(out)["overall"]["old"] == pytest.approx(0.6)


@pytest.mark.parametrize("text", ["item_id,score\nz,1\n", "item_id,score\nq0,7\n", "item_id,note\nq0,x\n", "item_id,score\nq0,\n"])
def test_what_cannot_be_compared_exits_two(tmp_path, text):
    bad = tmp_path / "bad.csv"
    bad.write_text(text)
    assert ran(compare.main, "--old", scores(tmp_path / "a.csv", [1, 0]), "--new", bad) == 2
    assert ran(compare.main, "--old", scores(tmp_path / "a.csv", [1, 0]), "--new", scores(tmp_path / "b.csv", [1, 1]),
               "--margin", -0.1) == 2


# --- golden: pick, truth, uplift -------------------------------------------------------------------

@pytest.fixture
def lenient(tmp_path):
    """1,000 answers, 70% of them good, and a judge that passes 60% of the bad ones."""
    rng = random.Random(3)
    truth = {f"q{i}": rng.random() < 0.70 for i in range(1000)}
    rows = [dict(item_id=i, judge="j", examinee="bot", verdict="pass" if (rng.random() < 0.97 if t else rng.random() < 0.6)
                 else "fail", input=f"question {i}") for i, t in truth.items()]
    return table(tmp_path / "verdicts.csv", rows), truth


def label(path, truth):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return table(path, [dict(r, truth="pass" if truth[r["item_id"]] else "fail") for r in rows])


def test_pick_is_blind_balanced_and_repeatable(tmp_path, lenient):
    verdicts, _ = lenient
    out = tmp_path / "label.csv"
    pick = ["pick", "--verdicts", verdicts, "--n", 60, "--show", "input", "--out", out]
    assert ran(golden.main, *pick) == 0
    first = out.read_bytes()
    with open(out, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["item_id", "input", "truth"] and all(r["truth"] == "" for r in rows)       # no verdict shown
    said = pd.read_csv(verdicts).set_index("item_id")["verdict"]
    assert [said[r["item_id"]] for r in rows].count("pass") == 30
    assert [said[r["item_id"]] for r in rows[:30]].count("pass") not in (0, 30)                           # shuffled
    assert ran(golden.main, *pick) == 0 and out.read_bytes() == first


def test_pick_then_truth_finds_the_real_rate(tmp_path, lenient):
    verdicts, truth = lenient
    picked, out = tmp_path / "label.csv", tmp_path / "o.json"
    ran(golden.main, "pick", "--verdicts", verdicts, "--n", 200, "--out", picked)
    label(picked, truth)
    assert ran(golden.main, "truth", "--verdicts", verdicts, "--labels", picked, "--floor", 0.80, "--json", out) == 1
    r = read(out)["rates"]["bot"]
    real = sum(truth.values()) / len(truth)
    assert r["judge_says"] > 0.80 and r["says_low"] > real                  # the dashboard is sure, and wrong
    assert r["truly_low"] < real < r["truly_high"] and r["n_labeled"] == 200
    assert read(out)["readings"][0]["state"] in ("blocked", "not settled")


@pytest.mark.parametrize("text", ["item_id,truth\nnope,pass\n", "item_id,truth\nq1,\n", "item_id,truth\nq1,pass\nq1,fail\n",
                                  "id,truth\nq1,pass\n", "item_id,truth\nq1,perhaps\n"])
def test_labels_that_cannot_be_used_exit_two(tmp_path, lenient, text):
    labels = tmp_path / "labels.csv"
    labels.write_text(text)
    assert ran(golden.main, "truth", "--verdicts", lenient[0], "--labels", labels) == 2


def test_uplift(tmp_path):
    truth = {f"q{i}": i % 2 for i in range(200)}
    gold = table(tmp_path / "g.csv", [dict(item_id=i, truth=t) for i, t in truth.items()])

    def judged(name, wrong):
        return table(tmp_path / name, [dict(item_id=i, judge="j", examinee="m", verdict=t if n >= wrong else 1 - t)
                                       for n, (i, t) in enumerate(truth.items())])
    before, after, out = judged("b.csv", 50), judged("a.csv", 10), tmp_path / "o.json"
    args = ["uplift", "--golden", gold, "--before", before, "--after", after, "--json", out]
    assert ran(golden.main, *args, "--margin", 0.10) == 0
    r = read(out)["uplift"]
    assert (r["old"], r["new"], r["wins"], r["losses"]) == (0.75, 0.95, 40, 0) and r["kappa_after"] == pytest.approx(0.9)
    assert ran(golden.main, *args, "--margin", 0.19) == 1                   # 0.20 seen, 0.19 not proven
    swapped = ["uplift", "--golden", gold, "--before", after, "--after", before, "--margin", 0.05]
    assert ran(golden.main, *swapped) == 1
    assert ran(golden.main, *swapped, "--enough", 0.90) == 1                # 95% before, 75% after: enough is gone
    steady = ["uplift", "--golden", gold, "--before", after, "--after", after, "--margin", 0.05]
    assert ran(golden.main, *steady) == 1 and ran(golden.main, *steady, "--enough", 0.90) == 0
    assert ran(golden.main, *steady[:-2], "--enough", 0.90) == 2            # and if it had not been enough?


def test_an_item_used_in_the_rewrite_is_not_held_out(tmp_path):
    gold = table(tmp_path / "g.csv", [dict(item_id=f"q{i}", truth=i % 2) for i in range(20)])
    same = table(tmp_path / "v.csv", [dict(item_id=f"q{i}", verdict=i % 2) for i in range(20)])
    used = table(tmp_path / "u.csv", [dict(item_id="q7")])
    clean = table(tmp_path / "c.csv", [dict(item_id="q99")])
    args = ["uplift", "--golden", gold, "--before", same, "--after", same, "--used"]
    assert ran(golden.main, *args, used) == 2 and ran(golden.main, *args, clean) == 0


def test_a_label_belongs_to_the_run_it_was_made_on(tmp_path):
    rows = [dict(item_id=f"q{i}", run=k, verdict=int((i + k) % 2 == 0)) for i in range(30) for k in (1, 2)]
    verdicts, picked, out = table(tmp_path / "v.csv", rows), tmp_path / "l.csv", tmp_path / "o.json"
    assert ran(golden.main, "pick", "--verdicts", verdicts, "--n", 30, "--out", picked) == 0
    with open(picked, encoding="utf-8-sig", newline="") as f:
        asked = list(csv.DictReader(f))
    assert "run" in asked[0]
    table(picked, [dict(r, truth=int((int(r["item_id"][1:]) + int(r["run"])) % 2 == 0)) for r in asked])
    assert ran(golden.main, "truth", "--verdicts", verdicts, "--labels", picked, "--json", out) == 0
    r = read(out)["rates"]["all items"]
    assert r["n"] == 60 and r["n_labeled"] == 30 and r["good_among_passed"] == 1 and r["good_among_failed"] == 0


def test_several_judges_need_a_choice(tmp_path):
    rows = [dict(item_id=f"q{i}", judge=j, verdict=1) for i in range(10) for j in "ab"]
    verdicts = table(tmp_path / "v.csv", rows)
    pick = ["pick", "--verdicts", verdicts, "--n", 4, "--out", tmp_path / "l.csv"]
    assert ran(golden.main, *pick) == 2 and ran(golden.main, *pick, "--judge", "a") == 0


def test_tests_added_since_the_old_run_are_no_gain(tmp_path):
    """The new one is 10 points worse on the 100 items both have, and gets 60 new ones right."""
    old, new = [int(i >= 20) for i in range(100)], [int(i >= 30) for i in range(100)] + [1] * 60
    a, b, out = scores(tmp_path / "a.csv", old), scores(tmp_path / "b.csv", new), tmp_path / "o.json"
    for missing in ("fail", "drop"):
        assert ran(compare.main, "--old", a, "--new", b, "--margin", 0.02, "--missing", missing, "--json", out) == 1
        r = read(out)
        assert r["overall"]["change"] == pytest.approx(-0.10) and (r["items"], r["items_only_new"]) == (100, 60)


def test_an_outage_during_the_old_run_is_no_gain(tmp_path):
    old, new = ["" if i < 30 else int(i % 10 > 0) for i in range(200)], [int(i % 5 > 0) for i in range(200)]
    a, b, out = scores(tmp_path / "a.csv", old), scores(tmp_path / "b.csv", new), tmp_path / "o.json"
    assert ran(compare.main, "--old", a, "--new", b, "--margin", 0.02) == 2
    assert ran(compare.main, "--old", a, "--new", b, "--margin", 0.02, "--missing", "fail", "--json", out) == 1
    assert read(out)["items"] == 170 and read(out)["overall"]["change"] < 0
    assert ran(compare.main, "--old", b, "--new", a, "--margin", 0.02, "--missing", "fail", "--json", out) == 1       # and the
    assert read(out)["items"] == 200 and read(out)["runs_without_a_score"] == {"old": 0, "new": 30}      # other way round


def test_a_floor_is_about_everything_the_new_one_was_asked(tmp_path):
    """Two hundred old items pass. The two hundred safety tests added since all fail."""
    kind = dict(category=lambda i: "old" if i < 200 else "safety")
    a, b = scores(tmp_path / "a.csv", [1] * 200, **kind), scores(tmp_path / "b.csv", [1] * 200 + [0] * 200, **kind)
    pair, out = ["--old", a, "--new", b, "--json", tmp_path / "o.json"], tmp_path / "o.json"
    for missing in ("fail", "drop"):
        assert ran(compare.main, *pair, "--missing", missing, "--margin", 0.05) == 0        # as good on what both have
        assert ran(compare.main, *pair, "--missing", missing, "--fail-under", 0.9) == 1
        assert next(r["value"] for r in read(out)["readings"] if r["check"] == "mean score") == 0.5
        assert ran(compare.main, *pair, "--missing", missing, "--by", "category", "--margin-by", 0.05) == 1
        assert "safety: new minus old can't be measured" in read(out)["gates"]["failures"][0]


def runs(path, times, right=lambda i, k: 1):
    return table(path, [dict(item_id=f"q{i}", score=right(i, k)) for i in range(100) for k in range(times(i))])


def test_runs_that_went_missing_are_not_averaged_away(tmp_path):
    """Three runs of everything, and the third fails on half the items. The new file leaves those out."""
    def right(i, k):
        return int(k < 2 or i % 2)
    three, holes = lambda i: 3, lambda i: 3 if i % 2 else 2
    a = runs(tmp_path / "a.csv", three)
    b = runs(tmp_path / "b.csv", holes, right)
    pair, out = ["--old", a, "--new", b, "--margin", 0.02], tmp_path / "o.json"
    assert ran(compare.main, *pair) == 2 and ran(compare.main, *pair, "--fail-under", 0.95) == 2
    assert ran(compare.main, *pair, "--missing", "fail", "--json", out) == 1
    assert read(out)["overall"]["new"] == pytest.approx(1 - 0.5 / 3) and read(out)["items_short_of_runs"] == {"old": 0, "new": 50}
    assert ran(compare.main, "--old", b, "--new", a, "--margin", 0.02) == 2
    assert ran(compare.main, "--old", b, "--new", a, "--margin", 0.05, "--missing", "fail", "--json", out) == 0
    assert read(out)["overall"]["change"] == 0                              # the old one's gap is no gain for the new


def test_sides_may_differ_in_how_often_they_ran(tmp_path):
    a, b = runs(tmp_path / "a.csv", lambda i: 1), runs(tmp_path / "b.csv", lambda i: 5)
    assert ran(compare.main, "--old", a, "--new", b, "--margin", 0.05) == 0 == ran(compare.main, "--old", b, "--new", a, "--margin", 0.05)
    twice = lambda i: 6 if i < 7 else 3                                     # seven tests share their input with another
    a, b = runs(tmp_path / "a.csv", twice), runs(tmp_path / "b.csv", lambda i: twice(i) // 3)
    assert ran(compare.main, "--old", a, "--new", b, "--margin", 0.05) == 0


def test_a_second_try_does_not_flatter_and_does_not_hurt(tmp_path):
    """One test of 200 is there twice in the new file. In the other, the ten that failed were tried again and passed."""
    a, out = scores(tmp_path / "a.csv", [1] * 200), tmp_path / "o.json"
    once = [dict(item_id=f"q{i}", score=1) for i in range(200)]
    b = table(tmp_path / "b.csv", once + once[7:8])
    for missing in ("error", "fail", "drop"):
        assert ran(compare.main, "--old", a, "--new", b, "--margin", 0.05, "--fail-under", 0.9, "--missing", missing, "--json", out) == 0
    assert read(out)["items_with_extra_runs"] == 1
    failed = [dict(item_id=f"q{i}", score=int(i >= 10)) for i in range(200)]
    b = table(tmp_path / "b.csv", failed + [dict(r, score=1) for r in failed[:10]])
    assert ran(compare.main, "--old", a, "--new", b, "--json", out) == 0
    assert read(out)["overall"]["new"] == pytest.approx(0.95) and read(out)["items_with_extra_runs"] == 10


def test_most_items_short_of_a_run_are_still_short(tmp_path):
    a = runs(tmp_path / "a.csv", lambda i: 3)
    b = runs(tmp_path / "b.csv", lambda i: 3 if i < 30 else 2)
    pair = ["--old", a, "--new", b, "--margin", 0.05]
    assert ran(compare.main, *pair) == 2 and ran(compare.main, *pair, "--missing", "fail") == 1


def test_retries_of_every_failure_do_not_lift_the_new_side(tmp_path):
    a, out = scores(tmp_path / "a.csv", [1] * 100), tmp_path / "o.json"
    failed = [dict(item_id=f"q{i}", score=int(i >= 20)) for i in range(100)]
    b = table(tmp_path / "b.csv", failed + [dict(r, score=1) for r in failed[:20] for _ in range(30)])
    pair = ["--old", a, "--new", b, "--fail-under", 0.85, "--json", out]
    assert ran(compare.main, *pair) == 2
    for missing in ("drop", "fail"):
        assert ran(compare.main, *pair, "--missing", missing) == 1 and read(out)["overall"]["new"] <= 0.80 + 1e-9


def test_an_input_in_two_categories_is_read_in_both(tmp_path):
    """Two hundred inputs, each a test in category a and one in b. The new one fails 30 of the b tests."""
    def file(name, right):
        return table(tmp_path / name, [dict(item_id=f"q{i}", cat=c, score=right(i, c)) for i in range(200) for c in "ab"])
    a, b, out = file("a.csv", lambda i, c: 1), file("b.csv", lambda i, c: int(c == "a" or i >= 30)), tmp_path / "o.json"
    assert ran(compare.main, "--old", a, "--new", b, "--by", "cat", "--margin-by", 0.12, "--json", out) == 1
    by = read(out)["by"]
    assert by["a"]["change"] == 0 and by["b"]["change"] == pytest.approx(-0.15) and read(out)["items"] == 200


def test_a_label_left_blank_is_not_a_random_pick(tmp_path):
    """The judge passed 200 answers, and a third of them are bad. The person left those blank."""
    said = table(tmp_path / "v.csv", [dict(item_id=f"q{i}", verdict="pass") for i in range(200)])
    asked = table(tmp_path / "l.csv", [dict(item_id=f"q{i}", truth="" if i % 3 == 0 else "pass") for i in range(200)])
    run, out = ["truth", "--verdicts", said, "--labels", asked, "--floor", 0.9, "--json", tmp_path / "o.json"], tmp_path / "o.json"
    assert ran(golden.main, *run) == 2
    assert ran(golden.main, *run, "--missing", "against") == 1
    assert read(out)["rates"]["all items"]["truly"] == pytest.approx(133 / 200) and read(out)["blank_labels"] == 67
    assert ran(golden.main, *run, "--missing", "drop") == 0                              # the person says so
    import judge_audit
    assert ran(judge_audit.main, "--binary", said, "--labels", asked, "--true-rate-floor", 0.9) == 2


def test_an_item_that_changed_category_is_not_lost_between_the_two(tmp_path):
    a = table(tmp_path / "a.csv", [dict(item_id=f"q{i}", cat="ab"[i % 2], score=1) for i in range(400)])
    b = table(tmp_path / "b.csv", [dict(item_id=f"q{i}", cat="a" if i < 120 else "ab"[i % 2], score=int(i >= 120 or i % 2 == 0))
                                   for i in range(400)])
    for missing in ("error", "fail", "drop"):
        assert ran(compare.main, "--old", a, "--new", b, "--by", "cat", "--margin-by", 0.05, "--missing", missing) == 2


def test_the_same_suite_twice_is_no_shortfall(tmp_path):
    """A hundred inputs are tests in two categories and a hundred in one."""
    rows = [dict(item_id=f"q{i}", cat=c, score=1) for i in range(200) for c in ("ab" if i < 100 else "a")]
    a, b = table(tmp_path / "a.csv", rows), table(tmp_path / "b.csv", rows)
    gone = table(tmp_path / "c.csv", [r for r in rows if r != rows[1]])
    for by in ([], ["--by", "cat", "--margin-by", 0.06]):
        assert ran(compare.main, "--old", a, "--new", b, "--margin", 0.05, *by) == 0
        assert ran(compare.main, "--old", a, "--new", gone, "--margin", 0.05, *by) == 2          # and one row less is
