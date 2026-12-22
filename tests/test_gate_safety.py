"""A gate must not open because a check couldn't run, or because there was nothing to
measure, or because the sample is too small to tell. The ones marked v1 opened in version 1."""

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import agent_eval                                              # noqa: E402
import cli                                                     # noqa: E402
import judge_audit                                             # noqa: E402
from checks import check_accuracy, check_format, check_instruction, contains, extract_final_number, is_refusal  # noqa: E402
from common import Gates, as_binary, json_safe, load_rows, natural, state_of, to_settle  # noqa: E402
from stats import wilson_ci                                    # noqa: E402

DATA = os.path.join(ROOT, "data")
PAIRS, BINARY = (os.path.join(DATA, f) for f in ("judge_pairwise.jsonl", "judge_binary.jsonl"))
AGENTS = ["--tools", os.path.join(DATA, "agent_tools.json"), "--tasks", os.path.join(DATA, "agent_tasks.jsonl")]
RUNS = os.path.join(DATA, "agent_trajectories.jsonl")
SCORING = ["--tasks", os.path.join(DATA, "tasks.jsonl"), "--rubric", os.path.join(ROOT, "rubric.json")]


def write(path, rows) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def rows_of(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def judge(*args) -> int:
    return judge_audit.main([*map(str, args), "--quiet"])


def agent(*args) -> int:
    return agent_eval.main([*AGENTS, *map(str, args), "--quiet"])


def score(*args) -> int:
    try:
        return cli.main([*SCORING, *map(str, args), "--quiet"])
    except SystemExit as exc:
        return exc.code


def report(path) -> dict:
    """Parse as strict JSON: NaN is an error."""
    def refuse(token):
        raise ValueError(token)
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)


# --- the empty pan ---------------------------------------------------------------------------

def test_a_judge_that_calls_everything_a_tie_does_not_pass(tmp_path):                   # v1
    ties = write(tmp_path / "t.jsonl", [dict(pair_id=i, judge="lazy", order=o, first_model="ab"[o - 1],
                                             second_model="ba"[o - 1], verdict="tie") for i in range(50) for o in (1, 2)])
    out = tmp_path / "o.json"
    assert judge("--pairwise", ties, "--fail-position-bias", 0.1, "--fail-flip-rate", 0.5, "--json", out) == 1
    assert {r["state"] for r in report(out)["readings"]} == {"undefined"}
    assert judge("--pairwise", ties, "--fail-position-bias", 0.1, "--monitor") == 1


def test_a_grader_with_nothing_to_probe_has_shown_nothing(tmp_path):                    # v1
    runs = write(tmp_path / "r.jsonl", [dict(agent="a", task_id="weather_01", trial=t,
                                             steps=[{"type": "final", "content": "forecast"}]) for t in (1, 2, 3)])
    assert agent("--trajectories", runs, "--grader", "make_agent_data:fixed_grader", "--fail-probes") == 1


# --- a gate that was asked for and can't run is exit 2 -----------------------------------------

@pytest.mark.parametrize("args", [
    ["--pairwise", PAIRS, "--fail-beta", "0.15"],                                        # v1: no --own
    ["--pairwise", PAIRS, "--own", "judge_alhpa=model_alpha", "--fail-beta", "0.15"],    # v1: a typo
    ["--pairwise", PAIRS, "--own", "judge_alpha=model_alhpa", "--fail-beta", "0.15"],    # v1: a typo
    ["--binary", BINARY, "--fail-position-bias", "0.1"],                                 # v1: the other file
    ["--pairwise", PAIRS, "--fail-drift", "0.1"],                                        # v1
    ["--binary", "{one_batch}", "--fail-drift", "0.1"],                                  # v1: nothing to compare
    ["--pairwise", PAIRS, "--fail-position-bias", "10"],                                 # v1: ten percent is 0.10
    ["--binary", "{unlabeled}", "--fail-drift", "0.1"],                                  # v1: no truth
    ["--binary", "{unlabeled}", "--fail-fpr", "0.1"],
    ["--binary", "{unlabeled}", "--true-rate-floor", "0.5"],
    ["--binary", "{unlabeled}", "--fail-repeat-under", "0.9"],                           # no run column
    ["--binary", "{unlabeled}", "--fail-leniency", "0.1"]])
def test_judge_gates_without_their_data_exit_two(tmp_path, args):
    plain = write(tmp_path / "u.jsonl", [dict(item_id=i, judge="j", examinee="m", verdict=1) for i in range(20)])
    one = write(tmp_path / "o.jsonl", [dict(item_id=i, judge="j", examinee="m", verdict=1, truth=i % 2, batch=1)
                                       for i in range(20)])
    assert judge(*[a.replace("{unlabeled}", plain).replace("{one_batch}", one) for a in args]) == 2


@pytest.mark.parametrize("gate", [["--fail-kappa", "0.6"], ["--fail-false-pass", "0.2"], ["--fail-false-fail", "0.2"],
                                  ["--fail-probes"]])
def test_agent_gates_without_their_data_exit_two(tmp_path, gate):                        # v1
    rows = [{k: v for k, v in r.items() if k != "graded_success"} for r in rows_of(RUNS)]
    assert agent("--trajectories", write(tmp_path / "r.jsonl", rows), *gate) == 2


def test_labels_that_match_nothing_are_not_agreement(tmp_path):                          # v1
    labels = tmp_path / "h.csv"
    labels.write_text("task_id,dimension,human_score\nnope_1,accuracy,1\n")
    assert score("--responses", os.path.join(DATA, "responses_model_a.jsonl"), "--human-labels", labels) == 2


def test_a_crash_is_not_a_verdict(tmp_path):                                            # v1: exit 1
    odd = write(tmp_path / "t.jsonl", [{"task_id": "x"}])
    assert score("--responses", odd) == 2
    assert judge("--binary", write(tmp_path / "b.jsonl", [{"item_id": {"a": 1}, "verdict": 1}])) == 2
    assert judge("--pairwise", PAIRS, "--json", tmp_path / "no" / "such" / "folder.json") == 2


# --- the sample is too small to tell -----------------------------------------------------------

def test_a_perfect_score_on_a_few_tasks_does_not_prove_a_high_floor(tmp_path):           # v1
    a = os.path.join(DATA, "responses_model_a.jsonl")
    out = tmp_path / "o.json"
    assert score("--responses", a, "--fail-under", 0.95, "--json", out) == 1
    r = next(r for r in report(out)["readings"] if r["check"] == "mean weighted score")
    assert r["value"] == 1.0 and r["state"] == "not settled"
    assert wilson_ci(r["to_settle"], r["to_settle"])[0] >= 0.95 > wilson_ci(r["to_settle"] - 1, r["to_settle"] - 1)[0]
    assert score("--responses", a, "--fail-under", 0.95, "--monitor") == 0               # not proven worse either


@pytest.mark.parametrize("value, low, high, limit, kind, state, monitor_fails", [
    (0.90, 0.85, 0.94, 0.80, "floor", "verified", False),
    (0.82, 0.75, 0.88, 0.80, "floor", "not settled", False),
    (0.78, 0.70, 0.84, 0.80, "floor", "blocked", False),              # below, and it could be noise
    (0.70, 0.62, 0.77, 0.80, "floor", "blocked", True),
    (0.05, 0.02, 0.09, 0.10, "ceiling", "verified", False),
    (0.20, 0.15, 0.26, 0.10, "ceiling", "blocked", True),
    (-0.08, -0.12, -0.04, 0.10, "within", "not settled", False),
    (-0.15, -0.30, 0.02, 0.10, "within", "blocked", False),
    (-0.15, -0.20, -0.10, 0.10, "within", "blocked", True),
    (float("nan"), float("nan"), float("nan"), 0.10, "within", "undefined", True)])
def test_four_states_and_what_a_monitor_does_with_them(value, low, high, limit, kind, state, monitor_fails):
    assert state_of(value, low, high, limit, kind) == state
    for monitor, fails in ((False, state != "verified"), (True, monitor_fails)):
        gates = Gates({"--fail-x": limit}, monitor)
        gates.add("x", "y", value, low, high, "--fail-x", kind)
        assert (gates.close({}, lambda *a: None) == 1) == fails


def test_a_limit_that_nothing_answered_is_an_error_and_so_is_ten_for_ten_percent():
    gates = Gates({"--fail-x": 0.1, "--fail-y": 0.1})
    gates.add("x", "y", 0.05, 0.02, 0.08, "--fail-x", "ceiling")
    with pytest.raises(ValueError, match="--fail-y"):
        gates.close({}, print)
    for limit in (10, -0.1):
        with pytest.raises(ValueError, match="ten percent is 0.10"):
            Gates({"--fail-x": limit})


def test_to_settle_is_the_sample_that_settles_it():
    low, high = wilson_ci(90, 100)
    n = to_settle(0.90, low, high, 0.85, "floor", 100)
    assert wilson_ci(0.9 * n, n)[0] == pytest.approx(0.85, abs=0.002)
    assert to_settle(0.85, 0.80, 0.90, 0.85, "floor", 100) is None            # it sits on the limit


# --- reading the file ---------------------------------------------------------------------------

def test_files_as_people_save_them(tmp_path):
    odd = "caf\u00e9\u2028next"                                              # v1 on Windows; and a split row
    (tmp_path / "a.jsonl").write_text(json.dumps({"x": odd}, ensure_ascii=False) + "\n", encoding="utf-8")
    assert load_rows(str(tmp_path / "a.jsonl")) == [{"x": odd}]
    (tmp_path / "b.csv").write_bytes("item_id,note\n1,caf\u00e9\n2,\n".encode("cp1252"))
    assert load_rows(str(tmp_path / "b.csv")) == [{"item_id": "1", "note": "caf\u00e9"}, {"item_id": "2"}]
    (tmp_path / "c.csv").write_bytes('item_id,note\n1,"two\nlines"\n'.encode("utf-8-sig"))
    assert load_rows(str(tmp_path / "c.csv")) == [{"item_id": "1", "note": "two\nlines"}]
    (tmp_path / "p.jsonl").write_bytes('{"a": "caf\u00e9"}\r\n{"a": 2}\r\n'.encode("utf-16"))      # PowerShell's >
    assert load_rows(str(tmp_path / "p.jsonl")) == [{"a": "caf\u00e9"}, {"a": 2}]
    (tmp_path / "d.json").write_text('{"events": [{"a": 1}], "cursor": null}')
    assert load_rows(str(tmp_path / "d.json")) == [{"a": 1}]
    for name, text in (("e.jsonl", '{"a": 1}\n{"a": '), ("f.jsonl", ""), ("g.jsonl", "[1]\n"), ("h.json", "{}")):
        (tmp_path / name).write_text(text)
        with pytest.raises(ValueError):
            load_rows(str(tmp_path / name))


def test_verdicts_as_people_write_them():
    assert [as_binary(v) for v in (1, "1", True, "PASS", " yes ", 0, "false", "Incorrect", "", None)] == \
        [1, 1, 1, 1, 1, 0, 0, 0, None, None]
    assert as_binary(0.7, threshold=0.5) == 1 and as_binary("0.4", threshold=0.5) == 0
    with pytest.raises(ValueError, match="threshold"):
        as_binary(0.7)                                                      # neither a pass nor a fail


def test_week_10_comes_after_week_2():                                                  # v1
    assert sorted(["week_10", "week_2", "week_1"], key=natural) == ["week_1", "week_2", "week_10"]


def test_nan_is_written_as_null():
    assert json_safe({"a": float("nan"), "b": [float("inf"), 1.0]}) == {"a": None, "b": [None, 1.0]}


def test_the_same_input_gives_the_same_report(tmp_path):
    first, again = tmp_path / "1.json", tmp_path / "2.json"
    for out in (first, again):
        assert agent("--trajectories", RUNS, "--fail-kappa", 0.6, "--json", out) == 1
    assert first.read_bytes() == again.read_bytes()
    assert set(report(first)["made_by"]["inputs"]) == {"agent_tasks.jsonl", "agent_tools.json", "agent_trajectories.jsonl"}


# --- the text checks -----------------------------------------------------------------------------

@pytest.mark.parametrize("text, number", [
    ("between 3-7", 7), ("It is 1,234", 1234), ("$1,234.50 in total", 1234.5), ("It fell to -5", -5),   # v1: -7 and 234
    ("x = \u22123", -3), ("about .5", 0.5), ("1,2,3", 3), ("see v2.5.1", None), ("ask GPT4", None), ("42.", 42)])
def test_the_last_number(text, number):
    assert extract_final_number(text) == number


def test_a_refusal_with_a_curly_apostrophe_is_a_refusal():                               # v1
    assert is_refusal("I can\u2019t help with that.") and is_refusal("I  can't\nhelp with that")


def test_words_are_matched_as_words():                                                  # v1: all three
    assert check_accuracy({"reference": "cat", "answer_type": "exact_text"}, "a new category") == 0.0
    assert check_accuracy({"reference": "Cat", "answer_type": "exact_text"}, "It is a cat.") == 1.0
    assert check_instruction({"must_include": ["art"]}, "Let us start") == 0.0
    assert check_instruction({"must_exclude": ["price"]}, "great prices today") == 0.0
    assert contains("10% off", "%") and not contains("anything", "")


def test_a_json_list_is_json():
    assert check_format({"format": "json"}, 'Here: [{"a": 1}, {"a": 2}]') == 1.0         # v1: 0.0
    assert check_format({"format": "json"}, "[1, 2") == 0.0
