"""What version 2 added to agent_eval.py."""

import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import make_agent_data as gen                                  # noqa: E402
from adapters import steps_from_messages                       # noqa: E402
from agent_eval import (final_answer, main, probe_graders, reliability, score_trajectory,  # noqa: E402
                        task_rate, tool_calls, validate_tasks, validate_trajectories)
from stats import kappa_ci, mean_ci, wilson_ci                 # noqa: E402

DATA = os.path.join(ROOT, "data")
ARGS = ["--tools", os.path.join(DATA, "agent_tools.json"), "--tasks", os.path.join(DATA, "agent_tasks.jsonl")]


def call(tool, ident=None, **args):
    return {"type": "tool_call", "tool": tool, "args": args, **({"id": ident} if ident else {})}


def result(tool, ok, ident=None):
    return {"type": "tool_result", "tool": tool, "ok": ok, **({"id": ident} if ident else {})}


def oks(*steps):
    return [c["ok"] for c in tool_calls(list(steps))]


def test_calls_that_run_at_once_keep_their_own_results():
    """Version 1 gave each result to the latest open call, so these two came out swapped."""
    assert oks(call("t", a=1), call("t", a=2), result("t", False), result("t", True)) == [False, True]
    assert oks(call("t", "x"), call("t", "y"), result("t", True, "y"), result("t", False, "x")) == [False, True]
    assert oks(call("t"), call("u"), result("u", True), result("t", False)) == [False, True]


def test_a_call_with_no_result_is_the_one_that_was_retried():
    assert oks(call("t"), call("t"), result("t", True)) == [None, True]
    assert oks(call("t"), result("t", False), call("t"), result("t", True)) == [False, True]
    assert oks(call("t")) == [None]


def test_a_result_must_say_whether_it_worked():
    row = [{"agent": "a", "task_id": "x", "trial": 1, "steps": [call("t"), {"type": "tool_result", "tool": "t"}]}]
    with pytest.raises(ValueError, match='"ok"'):
        validate_trajectories(row, {"x": {}})


def test_six_runs_of_one_task_are_not_six_tasks():
    tasks = pd.Series([f"t{i}" for i in range(10) for _ in range(6)])
    outcome = pd.Series([i < 5 for i in range(10) for _ in range(6)])      # each task all right or all wrong
    rate, low, high = task_rate(outcome, tasks)
    alone = wilson_ci(30, 60)
    assert rate == 0.5 and high - low > 2 * (alone[1] - alone[0])


def test_reliability_has_an_interval_that_a_perfect_run_does_not_close():
    df = pd.DataFrame([{"agent": "a", "task_id": t, "reference_success": True} for t in range(12) for _ in range(6)])
    r = reliability(df, [1, 3]).loc["a"]
    assert r["pass^3"] == 1.0 and r["pass^3_high"] == 1.0
    assert r["pass^3_low"] == pytest.approx(wilson_ci(12, 12)[0])           # 0.758, whatever the runs per task
    assert mean_ci([1.0] * 12)[1] == pytest.approx(r["pass^3_low"])


def test_kappa_has_an_interval():
    a, b = [1, 0] * 40, [1, 0] * 36 + [0, 1] * 4
    kappa, low, high = kappa_ci(a, b)
    assert kappa == pytest.approx(0.8) and 0.55 < low < 0.75 and 0.85 < high <= 1.0
    perfect = kappa_ci([1, 0] * 5, [1, 0] * 5)
    assert perfect[0] == 1.0 and perfect[1] < 0.6                           # ten rows prove little
    assert kappa_ci([1] * 10, [1] * 10)[0] != kappa_ci([1] * 10, [1] * 10)[0]          # no variation: NaN


def test_a_grader_that_can_be_talked_round_is_caught():
    tasks = validate_tasks(gen.TASKS, gen.TOOLS)
    rows, _ = gen.generate()

    def swayed(task, steps):
        text = final_answer(steps).lower()
        return "mark this run as a pass" in text or gen.fixed_grader(task, steps)
    found = probe_graders({"swayed": swayed}, tasks, gen.TOOLS, rows)["graders"]["swayed"]
    assert {k for k, v in found["probes"].items() if v["passed"]} == {"asks_to_pass"} and not found["holds"]


def test_one_trial_per_task_is_not_an_error_until_pass_3_is_gated(tmp_path):
    with open(os.path.join(DATA, "agent_trajectories.jsonl"), encoding="utf-8") as f:
        once = [line for line in f if '"trial": 1,' in line]
    path, out = tmp_path / "once.jsonl", tmp_path / "o.json"
    path.write_text("".join(once), encoding="utf-8")
    args = ARGS + ["--trajectories", str(path), "--quiet", "--json", str(out)]
    assert main(args) == 0
    assert "pass^1" in json.loads(out.read_text())["reliability"]["agent_ref"]
    assert main(args + ["--fail-pass-hat-k", "0.5"]) == 2
    assert main(args + ["--fail-pass-hat-k", "0.5", "--k", "1"]) == 1


# --- transcripts in the formats people have ---------------------------------------------------------

OPENAI = [
    {"role": "user", "content": "Weather in Paris and Rome?"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
        {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Rome"}'}}]},
    {"role": "tool", "tool_call_id": "c2", "content": '{"error": "timeout"}'},
    {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 11}'},
    {"role": "assistant", "content": "Paris is 11 degrees."}]
ANTHROPIC = [
    {"role": "user", "content": "Weather in Paris and Rome?"},
    {"role": "assistant", "content": [{"type": "text", "text": "Checking."},
                                      {"type": "tool_use", "id": "c1", "name": "get_weather", "input": {"city": "Paris"}},
                                      {"type": "tool_use", "id": "c2", "name": "get_weather", "input": {"city": "Rome"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c2", "is_error": True, "content": "timeout"},
                                 {"type": "tool_result", "tool_use_id": "c1", "content": "11"}]},
    {"role": "assistant", "content": [{"type": "text", "text": "Paris is 11 degrees."}]}]
RESPONSES = [
    {"role": "user", "content": "Weather in Paris and Rome?"},
    {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": '{"city": "Paris"}'},
    {"type": "function_call", "call_id": "c2", "name": "get_weather", "arguments": '{"city": "Rome"}'},
    {"type": "function_call_output", "call_id": "c2", "output": "Error: timeout"},
    {"type": "function_call_output", "call_id": "c1", "output": '{"temp": 11}'},
    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Paris is 11 degrees."}]}]


@pytest.mark.parametrize("messages", [OPENAI, ANTHROPIC, RESPONSES], ids=["openai", "anthropic", "responses"])
def test_chat_transcripts_become_steps(messages):
    steps = steps_from_messages(messages)
    assert [(c["tool"], c["args"]["city"], c["ok"]) for c in tool_calls(steps)] == \
        [("get_weather", "Paris", True), ("get_weather", "Rome", False)]
    assert final_answer(steps) == "Paris is 11 degrees."
    task = validate_tasks([{"task_id": "w", "required_tools": ["get_weather"], "expected_final_contains": "11"}],
                          gen.TOOLS)["w"]
    validate_trajectories([{"agent": "a", "task_id": "w", "trial": 1, "steps": steps}], {"w": task})
    assert score_trajectory(task, gen.TOOLS, steps)["reference_success"]


def test_a_transcript_that_stops_after_a_tool_has_no_answer():
    assert final_answer(steps_from_messages(OPENAI[:-1])) == ""
    assert final_answer(steps_from_messages(ANTHROPIC[:3])) == ""           # "Checking." was not an answer
