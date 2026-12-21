"""adapters.py against files that Promptfoo 0.128.0 and pytest really wrote (tests/fixtures), and
against rows in the shapes that Braintrust's and LangSmith's own SDKs produce."""

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import adapters                                                # noqa: E402
import compare                                                 # noqa: E402
import judge_audit                                             # noqa: E402
from adapters import item_key, load_results, load_verdicts     # noqa: E402

FIXTURES = os.path.join(ROOT, "tests", "fixtures")
JSON, CSV, XML = (os.path.join(FIXTURES, f) for f in ("promptfoo.json", "promptfoo.csv", "pytest.xml"))
ECHO = {"examinee": "echo | Echo: {{answer}}"}
FIXED = {"examinee": "fixed-model | Echo: {{answer}}"}


def write(path, value) -> str:
    path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
    return str(path)


def summary(rows):
    return sorted((r["item_id"], r["score"], r["passed"], r["output"]) for r in rows if r["score"] is not None)


# --- Promptfoo: 3 tests, 2 prompts, 2 providers, --repeat 2 ---------------------------------------------

@pytest.mark.parametrize("path", [JSON, CSV])
def test_promptfoo_repeats_are_the_same_item(path):
    rows = load_results(path, only=ECHO)
    assert len(rows) == 6 and len({r["item_id"] for r in rows}) == 3        # Promptfoo numbers them 0 to 5
    assert sorted(r["score"] for r in rows) == [0.6, 0.6, 1, 1, 1, 1]


def test_promptfoo_json_and_csv_say_the_same():
    for only in (ECHO, FIXED):
        assert summary(load_results(JSON, only=only)) == summary(load_results(CSV, only=only))


@pytest.mark.parametrize("path", [JSON, CSV])
def test_a_provider_error_is_no_score_and_not_a_zero(path):
    lost = [r for r in load_results(path, only=FIXED) if r["score"] is None]
    assert len(lost) == 2 and all(r["why_no_score"] for r in lost)


def test_promptfoo_jsonl_is_read_as_promptfoo(tmp_path):
    with open(JSON, encoding="utf-8") as f:
        records = json.load(f)["results"]["results"]
    path = write(tmp_path / "r.jsonl", "".join(json.dumps(r) + "\n" for r in records))
    assert summary(load_results(path, only=ECHO)) == summary(load_results(JSON, only=ECHO))


def test_comparing_two_providers_from_one_file():
    args = ["--old", JSON, "--new", JSON, "--old-only", "examinee=" + ECHO["examinee"], "--new-only",
            "examinee=" + FIXED["examinee"], "--quiet"]
    assert compare.main(["--old", JSON, "--new", JSON, "--quiet"]) == 2     # four systems: which one?
    assert compare.main(args) == 2                                          # the timeouts are missing
    assert compare.main(args + ["--missing", "fail"]) == 0
    assert compare.main(args + ["--missing", "fail", "--margin", "0.02"]) == 1


def test_every_promptfoo_assertion_is_a_judge():
    rows = load_verdicts(JSON)
    assert {r["judge"] for r in rows} == {"accuracy", "brevity", "partial"}
    paris = [r for r in rows if r["judge"] == "accuracy" and r["output"] == "Echo: Paris"]
    assert [(r["verdict"], r["run"], r["decided_by"]) for r in paris] == [(1, 1, "contains"), (1, 2, "contains")]
    assert judge_audit.main(["--binary", JSON, "--quiet"]) == 0


# --- pytest --------------------------------------------------------------------------------------------

def test_pytest_outcomes():
    rows = {r["item_id"].split("::")[1]: r for r in load_results(XML)}
    assert rows["test_answer[capital]"]["score"] == 1 and rows["test_answer[sum]"]["score"] == 0
    assert rows["test_known_gap"]["score"] == 0                             # xfail ran, and failed
    assert rows["test_judge"]["score"] is None and rows["test_judge"]["why_no_score"] == "no judge key"
    assert rows["test_needs_fixture"]["score"] is None                      # never got to the test


# --- Braintrust and LangSmith ----------------------------------------------------------------------------

def braintrust(ids, score):
    return [{"id": f"{ids}{i}", "input": {"question": f"q{i}", "lang": "en"}, "output": "a", "expected": "a",
             "scores": {"Factuality": score(i), "Tone": 1}, "metadata": {"topic": "billing"}} for i in range(4)]


def test_braintrust_rows_are_matched_on_input_because_ids_change(tmp_path):
    a = write(tmp_path / "a.json", braintrust("x", lambda i: 1))
    b = write(tmp_path / "b.json", {"events": braintrust("y", lambda i: i % 2), "cursor": None})
    with pytest.raises(ValueError, match="scores.Factuality.*scores.Tone"):
        load_results(a)
    one, two = (load_results(f, ["score=scores.Factuality", "category=metadata.topic"]) for f in (a, b))
    assert [r["item_id"] for r in one] == [r["item_id"] for r in two] and one[0]["category"] == "billing"
    assert [r["score"] for r in two] == [0, 1, 0, 1]


def test_nested_values_as_json_in_a_csv_cell(tmp_path):
    a = write(tmp_path / "a.csv", 'id,input,scores\nx1,"{""q"": ""hi""}","{""Factuality"": 0.5}"\n')
    assert load_results(a)[0]["score"] == 0.5


def test_langsmith_table(tmp_path):
    head = "reference.expected,input.n,outputs.output,feedback.exact_match,execution_time,error,id\n"
    a = write(tmp_path / "a.csv", head + "13,7,7,0.0,1.4,,run-1\n5,5,5,1.0,1.1,,run-2\n")
    b = write(tmp_path / "b.csv", head + "5,5,5,1.0,2.0,,run-8\n13,7,13,1.0,1.9,,run-9\n")
    one, two = ({r["item_id"]: r["score"] for r in load_results(f)} for f in (a, b))
    assert set(one) == set(two) and sorted(one.values()) == [0, 1] and set(two.values()) == {1}


def test_columns_that_cannot_be_guessed_are_an_error(tmp_path):
    a = write(tmp_path / "a.csv", "who,grade\nx,1\n")
    for mapping, message in (([], "no score column"), (["score=grade"], "tell the items apart"),
                             (["score=nope"], "no such column"), (["nonsense"], "FIELD=COLUMN")):
        with pytest.raises(ValueError, match=message):
            load_results(a, mapping)
    assert load_results(a, ["score=grade", "item_id=who"])[0]["item_id"] == "x"
    b = write(tmp_path / "b.csv", "item_id,score\nx,very good\n")
    with pytest.raises(ValueError, match="not a score"):
        load_results(b)


def test_item_key_ignores_order_and_number_formatting():
    assert item_key({"a": 1, "b": "x"}) == item_key({"b": "x", "a": "1"}) != item_key({"a": 2, "b": "x"})


def test_command_line_writes_rows_other_tools_read(tmp_path, capsys):
    out = tmp_path / "v.jsonl"
    assert adapters.main([JSON]) == 0 and "24 results on 3 items, 4 systems" in capsys.readouterr().out
    assert adapters.main([JSON, "--to", "verdicts", "--out", str(out)]) == 0
    assert judge_audit.main(["--binary", str(out), "--quiet"]) == 0
    assert adapters.main([str(tmp_path / "missing.json")]) == 2
