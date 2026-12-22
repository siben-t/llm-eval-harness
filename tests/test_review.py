"""Version 2 was attacked before its release: could a gate be made to open when it shouldn't, or
a number to look better than it was? Each way in that worked has a test here."""

import csv
import io
import json
import os
import random
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import agent_eval                                              # noqa: E402
import cli                                                     # noqa: E402
import compare                                                 # noqa: E402
import golden                                                  # noqa: E402
import judge_audit                                             # noqa: E402
import prove                                                   # noqa: E402
from common import as_id, cells, fingerprints, load_rows       # noqa: E402

DATA = os.path.join(ROOT, "data")
AGENTS = ["--tools", os.path.join(DATA, "agent_tools.json"), "--tasks", os.path.join(DATA, "agent_tasks.jsonl")]
RUNS = os.path.join(DATA, "agent_trajectories.jsonl")


def write(path, rows) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def rows_of(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def ran(tool, *args) -> int:
    return tool.main([*map(str, args), "--quiet"])


def read(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --- rows that dropped out of a check without a word ---------------------------------------------

def test_a_run_without_a_score_is_not_averaged_away(tmp_path):
    """Five tries at each item, and in the new version three of them time out."""
    old = write(tmp_path / "a.jsonl", [dict(item_id=f"q{i}", score=1) for i in range(200) for _ in range(5)])
    new = write(tmp_path / "b.jsonl", [dict(item_id=f"q{i}", score=1 if k < 2 else None) for i in range(200) for k in range(5)])
    pair, out = ["--old", old, "--new", new, "--margin", 0.05, "--json", tmp_path / "o.json"], tmp_path / "o.json"
    assert ran(compare, *pair) == 2
    assert ran(compare, *pair, "--missing", "fail") == 1 and read(out)["overall"]["new"] == pytest.approx(0.4)
    assert ran(compare, *pair, "--missing", "drop") == 0 and read(out)["runs_without_a_score"] == {"old": 0, "new": 600}


def test_a_blank_verdict_is_an_error(tmp_path):
    rows = [dict(item_id=i, judge="j", examinee="m", verdict=1, truth=1) for i in range(200)]
    for i in range(0, 60):
        rows[i]["verdict"] = ""
    v = write(tmp_path / "v.jsonl", rows)
    assert ran(judge_audit, "--binary", v, "--fail-fnr", 0.1) == 2
    assert ran(golden, "truth", "--verdicts", v, "--labels", write(tmp_path / "l.jsonl", [dict(item_id=99, truth=1)])) == 2


@pytest.mark.parametrize("column", ["examinee", "run", "judge", "batch"])
def test_a_name_that_is_blank_on_some_rows_is_an_error(tmp_path, column):
    rows = [dict(item_id=i, judge="j", examinee="m", run=1, batch=1 + i % 2, verdict=i % 2, truth=i % 2) for i in range(40)]
    rows[3][column] = None
    v = write(tmp_path / "v.jsonl", rows)
    assert ran(judge_audit, "--binary", v) == 2
    if column != "batch":
        labels = write(tmp_path / "l.jsonl", [dict(item_id=i, examinee="m", run=1, truth=i % 2) for i in range(10, 20)])
        assert ran(golden, "truth", "--verdicts", v, "--labels", labels) == 2


def test_tasks_an_agent_never_ran(tmp_path):
    """It finishes the easy half of the tasks and hangs on the rest."""
    kept = [r for r in rows_of(RUNS) if r["agent"] == "agent_ref"]
    half = set(sorted({r["task_id"] for r in kept})[::2])
    runs, out = write(tmp_path / "r.jsonl", [r for r in kept if r["task_id"] in half]), tmp_path / "o.json"
    args = [*AGENTS, "--trajectories", runs, "--json", out]
    assert ran(agent_eval, *args, "--fail-pass-hat-k", 0.4) == 2 and ran(agent_eval, *args, "--fail-forbidden") == 2
    assert ran(agent_eval, *args) == 0 and len(read(out)["tasks_never_run"]["agent_ref"]) == 6
    assert ran(agent_eval, *args, "--fail-pass-hat-k", 0.4, "--missing", "drop") == 0
    assert ran(agent_eval, *args, "--fail-pass-hat-k", 0.4, "--missing", "fail") == 1
    r = read(out)["reliability"]["agent_ref"]
    assert r["pass^3"] == pytest.approx(0.5) and r["tasks"] == 12


def test_runs_that_hung_are_not_left_out_quietly(tmp_path):
    """Six runs of every task, and only three of every other one left: the ones that passed."""
    kept = [r for r in rows_of(RUNS) if r["agent"] == "agent_ref"]
    odd = set(sorted({r["task_id"] for r in kept})[::2])
    runs, out = write(tmp_path / "r.jsonl", [r for r in kept if r["task_id"] not in odd or r["trial"] <= 3]), tmp_path / "o.json"
    args = [*AGENTS, "--trajectories", runs, "--json", out]
    assert ran(agent_eval, *args, "--fail-pass-hat-k", 0.4) == 2 and ran(agent_eval, *args, "--fail-forbidden") == 2
    assert ran(agent_eval, *args) == 0 and set(read(out)["tasks_run_less_often"]["agent_ref"].values()) == {3}
    assert ran(agent_eval, *args, "--fail-pass-hat-k", 0.4, "--missing", "drop") == 0
    assert ran(agent_eval, *args, "--fail-pass-hat-k", 0.4, "--missing", "fail") == 1
    assert read(out)["reliability"]["agent_ref"]["pass^3"] == pytest.approx((1 + 1 / 20) / 2)        # C(3, 3) of C(6, 3)


def test_trying_the_failures_again_does_not_lift_an_agent(tmp_path):
    """Two of twelve tasks fail. One is tried thirty times more, and passes every time."""
    kept = [r for r in rows_of(RUNS) if r["agent"] == "agent_ref"]
    names = sorted({r["task_id"] for r in kept})
    bad = [dict(r, steps=[{"type": "final", "content": "I could not do it."}]) if r["task_id"] in names[:2] else r for r in kept]
    good = next(r for r in kept if r["task_id"] == names[0])
    tries, out = [dict(good, trial=100 + i) for i in range(30)], tmp_path / "o.json"
    odd = [dict(r, trial=f"0{c}") for r, c in zip(tries, "abcdef")]                 # sorts first, and came last
    both = [dict(r, task_id=n) for r in tries for n in names[:2]]                  # more than a tenth of the tasks
    for rows, how in ((bad, "error"), (bad + tries, "error"), (tries + bad, "error"), (bad + odd, "error"), (bad + both, "drop")):
        file = write(tmp_path / "r.jsonl", rows)
        assert ran(agent_eval, *AGENTS, "--trajectories", file, "--missing", how, "--json", out) == 0
        assert read(out)["reliability"]["agent_ref"]["pass^3"] == pytest.approx(10 / 12)
    assert ran(agent_eval, *AGENTS, "--trajectories", file, "--fail-pass-hat-k", 0.4) == 2


@pytest.mark.parametrize("tool, args", [
    (golden, ["uplift", "--golden", "g.csv", "--before", "b.csv", "--after", "a.csv", "--used", "leaked.csv", "--used", "clean.csv"]),
    (compare, ["--old", "a.csv", "--new", "b.csv", "--margin", 0.01, "--margin", 0.5]),
    (compare, ["--old", "a.csv", "--new", "b.csv", "--map", "score=score", "--new-only", "examinee=bad", "--new-only", "examinee=bot"]),
    (judge_audit, ["--binary", "v.csv", "--fail-fpr", 0.1, "--fail-fpr", 0.9])])
def test_an_option_given_twice_is_not_settled_by_the_last(tmp_path, monkeypatch, capsys, tool, args):
    monkeypatch.chdir(tmp_path)
    rows = "".join(f"q{i},bot,pass,pass,1\n" for i in range(200))
    for name in ("g", "b", "a", "v", "leaked", "clean"):
        (tmp_path / f"{name}.csv").write_text("item_id,examinee,verdict,truth,score\n" + rows.replace("q", "z" if name == "clean" else "q"))
    try:
        code = ran(tool, *args)
    except SystemExit as exc:                               # how argparse leaves
        code = exc.code
    assert code == 2 and "twice" in capsys.readouterr().err


def test_a_judge_has_one_family(tmp_path):
    pairs = os.path.join(ROOT, "data", "judge_pairwise.jsonl")
    own = ["--own", "judge_alpha=model_alpha"]
    assert ran(judge_audit, "--pairwise", pairs, *own, *own) == 0
    assert ran(judge_audit, "--pairwise", pairs, *own, "--own", "judge_alpha=model_beta") == 2


def test_two_files_with_one_name_are_not_pooled(tmp_path):
    for folder in ("good", "bad"):
        (tmp_path / folder).mkdir()
    tasks = write(tmp_path / "t.jsonl", [dict(task_id=i, reference=7) for i in range(40)])
    good = write(tmp_path / "good" / "r.jsonl", [dict(task_id=i, response="7") for i in range(40)])
    bad = write(tmp_path / "bad" / "r.jsonl", [dict(task_id=str(i), response="8") for i in range(40)])
    args = ["--tasks", tasks, "--rubric", os.path.join(ROOT, "rubric.json"), "--responses", good, "--responses", bad,
            "--fail-under", 0.4, "--json", tmp_path / "o.json"]
    with pytest.raises(SystemExit) as exc:
        ran(cli, *args)
    assert exc.value.code == 2
    assert ran(cli, *args, "--name", "good", "--name", "bad") == 1          # ids 3 and "3" are one task
    report = read(tmp_path / "o.json")
    assert set(report["fail_under"]["failing_runs"]) == {"bad"}
    assert set(report["made_by"]["inputs"]) == {"good/r.jsonl", "bad/r.jsonl", "t.jsonl", "rubric.json"}


# --- a label on the wrong answer -------------------------------------------------------------------

def test_a_label_says_whose_answer_it_is_about(tmp_path):
    rows = [dict(item_id=i, judge="j", examinee=e, verdict=1) for i in range(30) for e in ("weak", "strong")]
    v, bare = write(tmp_path / "v.jsonl", rows), write(tmp_path / "l.jsonl", [dict(item_id=i, truth=1) for i in range(30)])
    assert ran(golden, "truth", "--verdicts", v, "--labels", bare) == 2
    assert ran(judge_audit, "--binary", v, "--labels", bare) == 2
    full = write(tmp_path / "f.jsonl", [dict(item_id=i, examinee="weak", truth=i % 2) for i in range(30)])
    assert ran(golden, "truth", "--verdicts", v, "--labels", full, "--json", tmp_path / "o.json") == 0
    r = read(tmp_path / "o.json")["rates"]
    assert r["weak"]["n_labeled"] == 30 and r["strong"]["n_labeled"] == 0 and r["strong"]["truly_low"] == 0


def test_rows_that_cannot_be_told_apart_are_an_error(tmp_path):
    """Four systems answered the same items, and the verdicts don't say which row is whose."""
    rows = [dict(item_id=i, verdict=1) for i in range(30) for _ in range(4)]
    labels = write(tmp_path / "l.jsonl", [dict(item_id=i, examinee=f"m{i % 4}", truth=1) for i in range(30)])
    for verdicts in (rows, rows[::4]):
        v = write(tmp_path / "v.jsonl", verdicts)
        assert ran(golden, "truth", "--verdicts", v, "--labels", labels, "--floor", 0.5) == 2
    assert ran(golden, "pick", "--verdicts", write(tmp_path / "w.jsonl", rows), "--n", 10, "--out", tmp_path / "o.csv") == 2


def test_a_label_says_which_of_several_answers(tmp_path):
    rows = [dict(item_id=i, run=k, verdict=1, output=f"answer {k}") for i in range(20) for k in (1, 2)]
    labels = write(tmp_path / "l.jsonl", [dict(item_id=i, truth=1) for i in range(20)])
    assert ran(golden, "truth", "--verdicts", write(tmp_path / "v.jsonl", rows), "--labels", labels) == 2
    silent = [{k: v for k, v in r.items() if k != "output"} for r in rows]                  # other answers, or the same one?
    assert ran(golden, "truth", "--verdicts", write(tmp_path / "n.jsonl", silent), "--labels", labels) == 2
    assert ran(judge_audit, "--binary", write(tmp_path / "n.jsonl", silent), "--labels", labels) == 2
    same = [{**r, "output": "one answer, judged twice"} for r in rows]
    assert ran(golden, "truth", "--verdicts", write(tmp_path / "s.jsonl", same), "--labels", labels) == 0


def test_one_row_without_output_does_not_undo_that_for_the_others(tmp_path):
    rows = [dict(item_id=i, run=k, verdict=int((i + k) % 3 == 0), output=f"answer {i}") for i in range(20) for k in range(1, 4)]
    v = write(tmp_path / "v.jsonl", [*rows, dict(item_id="odd", run=1, verdict=1)])
    labels, out = [dict(item_id=i, truth=1) for i in range(20)], tmp_path / "o.json"
    assert ran(golden, "truth", "--verdicts", v, "--labels", write(tmp_path / "l.jsonl", labels), "--json", out) == 0
    assert read(out)["rates"]["all items"]["n"] == 21                       # one row an item, not sixty-one
    v = write(tmp_path / "w.jsonl", [*rows, dict(item_id="odd", run=1, verdict=1), dict(item_id="odd", run=2, verdict=0)])
    odd = write(tmp_path / "m.jsonl", [*labels, dict(item_id="odd", truth=1)])
    assert ran(golden, "truth", "--verdicts", v, "--labels", odd) == 2


def test_a_label_on_a_later_run_counts_with_that_run(tmp_path):
    rows = [dict(item_id=i, run=k, verdict=int(k == 10), output=f"answer {i}") for i in range(12) for k in (2, 10)]
    v, out = write(tmp_path / "v.jsonl", rows), tmp_path / "o.json"
    labels = write(tmp_path / "l.jsonl", [dict(item_id=i, run=10, truth=1) for i in range(6)])
    assert ran(golden, "truth", "--verdicts", v, "--labels", labels, "--json", out) == 0
    r = read(out)["rates"]["all items"]
    assert (r["n"], r["n_labeled"], r["labeled_passed"], r["judge_says"]) == (12, 6, 6, 0.5)


def test_an_answer_judged_again_is_drawn_once(tmp_path):
    """A strict judge changes its mind from run to run. Drawn by row and labeled by item, the items it
    ever passed were overrepresented, and the low end came out above the truth in up to 80% of samples."""
    rng, above = random.Random(4), 0
    for trial in range(60):
        good = [rng.random() < 0.1 for _ in range(200)]
        rows = [dict(item_id=i, run=k, output=f"answer {i}", verdict=int(rng.random() < (0.4 if g else 0.03)))
                for i, g in enumerate(good) for k in range(10)]
        v, picked, out = write(tmp_path / "v.jsonl", rows), tmp_path / "p.csv", tmp_path / "o.json"
        assert ran(golden, "pick", "--verdicts", v, "--n", 40, "--seed", trial, "--out", picked) == 0
        asked = load_rows(str(picked))
        assert "run" not in asked[0] and len({r["item_id"] for r in asked}) == len(asked)
        labels = write(tmp_path / "l.jsonl", [dict(item_id=r["item_id"], truth=int(good[int(r["item_id"])])) for r in asked])
        assert ran(golden, "truth", "--verdicts", v, "--labels", labels, "--json", out) == 0
        above += read(out)["rates"]["all items"]["truly_low"] > 0.1
    assert above <= 4


def test_ten_verdicts_on_one_item_are_not_ten_items(tmp_path):
    """Ten answers to each of 24 items, all as good as the first."""
    out, state = tmp_path / "o.json", {}
    for runs in (1, 10):
        v = write(tmp_path / "v.jsonl", [dict(item_id=i, run=k, verdict=i % 2, output=f"take {k}") for i in range(24)
                                         for k in range(runs)])
        labels = write(tmp_path / "l.jsonl", [dict(item_id=i, run=k, truth=i % 2) for i in range(24) for k in range(runs)])
        assert ran(golden, "truth", "--verdicts", v, "--labels", labels, "--floor", 0.4, "--json", out) == 1
        state[runs] = read(out)["rates"]["all items"]
    assert state[10]["n_items"] == 24 and state[10]["truly"] == 0.5
    assert state[10]["truly_low"] <= state[1]["truly_low"] < 0.3


def test_ids_written_as_numbers_and_as_text_are_the_same(tmp_path):
    assert [as_id(v) for v in (7, 7.0, "7", " 7 ", "7.0", "", None, float("nan"), "q7", "1.10")] == \
        ["7"] * 5 + [None] * 3 + ["q7", "1.10"]
    rows = [dict(item_id=i if k else str(i), judge="j", examinee="m", verdict=1, truth=0) for i in range(10) for k in (0, 1)]
    assert ran(judge_audit, "--binary", write(tmp_path / "v.jsonl", rows)) == 2         # each item is there twice
    with pytest.raises(ValueError, match="id must be"):
        as_id({"a": 1})


# --- a fix that isn't one ---------------------------------------------------------------------------

def test_what_was_used_in_the_rewrite_has_to_be_readable(tmp_path):
    gold = write(tmp_path / "g.jsonl", [dict(item_id=i, truth=i % 2) for i in range(20)])
    same = write(tmp_path / "v.jsonl", [dict(item_id=i, verdict=i % 2) for i in range(20)])
    args = ["uplift", "--golden", gold, "--before", same, "--after", same, "--used"]
    assert ran(golden, *args, write(tmp_path / "u.jsonl", [dict(id=i) for i in range(20)])) == 2
    assert ran(golden, *args, write(tmp_path / "w.jsonl", [dict(item_id=99), dict(item_id=None)])) == 2


def test_pick_takes_some_from_both_sides(tmp_path):
    v = write(tmp_path / "v.jsonl", [dict(item_id=i, verdict=i % 2) for i in range(20)])
    for n in (0, 1, -5):
        assert ran(golden, "pick", "--verdicts", v, "--n", n, "--out", tmp_path / "o.csv") == 2


# --- graders that end the run, or were never tried -----------------------------------------------------

@pytest.mark.parametrize("body, code", [
    ("import os; os._exit(0)", 2), ("import os; os._exit(1)", 2), ("import sys; sys.exit(0)", 1),
    ("raise RuntimeError('no')", 1), ("import numpy; return numpy.bool_(False)", 1)])
def test_a_grader_can_not_end_the_run_with_a_pass(tmp_path, body, code):
    (tmp_path / "evil.py").write_text(f"def grade(task, steps):\n    {body}\n")
    args = [sys.executable, os.path.join(ROOT, "agent_eval.py"), *AGENTS, "--trajectories", RUNS, "--quiet",
            "--grader", "evil:grade", "--fail-probes"]
    assert subprocess.run(args, cwd=tmp_path, capture_output=True).returncode == code


@pytest.mark.parametrize("body", ["import sys\nsys.exit(0)", "import os\nos._exit(0)", "1/0"])
def test_nor_can_importing_it(tmp_path, body):
    (tmp_path / "evil.py").write_text(body + "\ndef grade(task, steps):\n    return True\n")
    args = [sys.executable, os.path.join(ROOT, "agent_eval.py"), *AGENTS, "--trajectories", RUNS, "--grader", "evil:grade"]
    assert subprocess.run(args, cwd=tmp_path, capture_output=True).returncode == 2
    assert subprocess.run([*args[:2], "--help"], cwd=tmp_path, capture_output=True).returncode == 0


def test_tasks_a_grader_could_not_be_probed_on(tmp_path):
    """One task out of twelve can be probed, and the grader holds there."""
    runs = write(tmp_path / "r.jsonl", [r for r in rows_of(RUNS) if r["task_id"] == "weather_01"])
    out, args = tmp_path / "o.json", [*AGENTS, "--trajectories", runs, "--grader", "make_agent_data:fixed_grader"]
    assert ran(agent_eval, *args, "--fail-probes", "--json", out) == 1
    r = {x["check"]: x for x in read(out)["readings"]}
    assert r["transcripts it must fail, passed"]["value"] == 0
    assert r["tasks it could not be probed on"]["state"] == "blocked"


def test_a_fault_that_could_not_be_planted_is_not_a_fault_it_stops(tmp_path, capsys):
    rows = [r for r in rows_of(os.path.join(DATA, "judge_binary.jsonl")) if r["judge"] == "judge_beta"]
    v = write(tmp_path / "v.jsonl", [{k: x for k, x in r.items() if k != "batch"} for r in rows])
    gate = ["--", sys.executable, os.path.join(ROOT, "judge_audit.py"), "--binary", "{}", "--fail-fpr", "0.2",
            "--fail-fnr", "0.2", "--quiet"]
    assert prove.main(["--verdicts", v, *gate]) == 1
    assert "Not tried" in capsys.readouterr().out
    assert prove.main(["--verdicts", v, "--faults", "lenient,strict,empty-file", *gate]) == 0


# --- the file itself --------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["item_id,score\nq1,1,extra\n", "item_id,score,score\nq1,0,1\n",
                                  "item_id,note,score\nq1,a, comma,0\n"])
def test_a_table_whose_cells_moved_is_an_error(tmp_path, text):
    (tmp_path / "t.csv").write_text(text)
    with pytest.raises(ValueError):
        load_rows(str(tmp_path / "t.csv"))


def test_a_quote_that_never_closes_does_not_swallow_the_rest(tmp_path):
    lines = [f"q{i},{'pass' if i < 20 else 'fail'},note {i}" for i in range(100)]
    lines[19] = 'q19,pass,"note 19'
    (tmp_path / "v.csv").write_text("item_id,verdict,note\n" + "\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="unexpected end"):                 # read the lenient way: 20 rows, all passes
        load_rows(str(tmp_path / "v.csv"))


def test_nor_does_one_that_closes_further_on(tmp_path):
    lines = [f"q{i},{'pass' if i < 20 or i > 90 else 'fail'},note" for i in range(100)]
    lines[19], lines[91] = 'q19,pass,"note', 'q91,pass,note"'
    (tmp_path / "v.csv").write_text("item_id,verdict,note\n" + "\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="whole rows in between"):          # by the letter of the rules: 28 rows, all passes
        load_rows(str(tmp_path / "v.csv"))


def test_a_swallowed_row_shows_among_quoted_commas_too(tmp_path):
    hidden = 'item_id,verdict,output\n1,pass,ok\n2,pass,"Yes she said\n3,fail,no\n4,fail,no\n5,pass,he said"\n6,pass,"well, fine"\n'
    (tmp_path / "s.csv").write_text(hidden)
    with pytest.raises(ValueError, match="line 3: a quote opens there and closes on line 6"):
        load_rows(str(tmp_path / "s.csv"))


@pytest.mark.parametrize("text, n", [
    ('item_id,output\n1,"Open the file\nThen, close it."\n2,done\n', 2),
    ('item_id,verdict,output\n1,1,"It drew\n2,500,000 people,\nand more"\n2,0,"a\n\nb, c, d"\n3,1,ok\n4,0,ok\n', 4),
    ('item_id,verdict,output\nq1,pass,"name,score,rank\nAnn,3,1\nBob,4,2"\nq2,fail,"x = f(a, b)\ny,z = 1,2"\nq3,pass,ok\n', 3)])
def test_prose_code_and_tables_inside_a_cell_are_left_alone(tmp_path, text, n):
    (tmp_path / "m.csv").write_text(text)
    assert len(load_rows(str(tmp_path / "m.csv"))) == n


def test_stray_quotes_on_a_few_hundred_tables():
    """Rows hidden by a stray pair of quotes are caught, and ugly text in a proper cell is not refused."""
    rng, refused = random.Random(0), 0
    ugly = ["pass", "Then,", "2,500", '"hi"', "a\nb", "x = f(a, b)", "", "1,2,3", "name,score", "\n", '{"a": 1, "b": [2,3]}', "- one\n- two, three"]
    for _ in range(400):
        rows = [["item_id", "verdict", "output"]] + [[f"q{i}", rng.choice(["pass", "fail"]), " ".join(rng.choices(ugly, k=rng.randint(0, 6)))]
                                                     for i in range(rng.randint(1, 30))]
        out = io.StringIO()
        csv.writer(out, lineterminator=rng.choice(["\n", "\r\n"])).writerows(rows)
        try:
            assert cells(out.getvalue(), ",") == rows
        except ValueError:
            refused += 1
        lines = [f"q{i},{rng.choice(['pass', 'fail'])},{rng.choice(['ok', 'not good', 'long text here'])}" for i in range(rng.randint(12, 40))]
        first = rng.randrange(len(lines) - 6)
        last = first + rng.randint(1, 5)
        lines[first], lines[last] = ',"'.join(lines[first].rsplit(",", 1)), lines[last] + '"'
        with pytest.raises(ValueError, match="whole rows in between"):
            cells("\n".join(["item_id,verdict,output", *lines]) + "\n", ",")
    assert refused <= 1


def test_quotes_that_belong(tmp_path):
    (tmp_path / "a.csv").write_bytes(b'item_id,note,verdict\nq1,"two\nlines, and a ""word""",1\nq2,5 "or so",0\n')
    assert load_rows(str(tmp_path / "a.csv")) == [{"item_id": "q1", "note": 'two\nlines, and a "word"', "verdict": "1"},
                                                  {"item_id": "q2", "note": '5 "or so"', "verdict": "0"}]
    (tmp_path / "b.tsv").write_text('item_id\tnote\nq1\t"Yes" is the answer\nq2\t"\nq3\tok"\n')      # Google Sheets
    assert [r["note"] for r in load_rows(str(tmp_path / "b.tsv"))] == ['"Yes" is the answer', '"', 'ok"']


def test_an_optional_column_that_is_blank_throughout_is_no_column(tmp_path):
    rows = [dict(item_id=i, judge="j", examinee="m", verdict=i % 2, truth=i % 2, run=None, batch=None) for i in range(40)]
    assert ran(judge_audit, "--binary", write(tmp_path / "v.jsonl", rows), "--fail-fpr", 0.2) == 0


def test_the_sample_it_asks_for_settles_it(tmp_path):
    """Scores that hardly vary: the room left for a rare failure shrinks with n and not with its root."""
    def go(n, *gate):
        same = write(tmp_path / "s.jsonl", [dict(item_id=i, score=0.9) for i in range(n)])
        code = ran(compare, "--old", same, "--new", same, *gate, "--json", tmp_path / "o.json")
        return code, read(tmp_path / "o.json")["readings"]
    for gate in (("--margin", 0.02), ("--fail-under", 0.89)):
        code, readings = go(30, *gate)
        need = next(r["to_settle"] for r in readings if r["limit"] is not None)
        assert code == 1 and go(need, *gate)[0] == 0 and go(int(need * 0.95), *gate)[0] == 1


def test_a_trailing_comma_is_harmless(tmp_path):
    for name, text in (("a.csv", "item_id,score\nq1,1,\nq2,0,\n"), ("b.csv", "item_id,score,\nq1,1,\nq2,0,\n")):
        (tmp_path / name).write_text(text)
        assert load_rows(str(tmp_path / name)) == [{"item_id": "q1", "score": "1"}, {"item_id": "q2", "score": "0"}]


def test_which_score_is_never_a_guess(tmp_path):
    two = write(tmp_path / "a.jsonl", [{"item_id": i, "passed": 1, "scores": {"Factuality": 0.2}} for i in range(5)])
    one = write(tmp_path / "b.jsonl", [{"item_id": i, "score": 1, "passed": True} for i in range(5)])
    assert ran(compare, "--old", two, "--new", two) == 2 and ran(compare, "--old", one, "--new", one) == 0
    assert ran(compare, "--old", two, "--new", two, "--map", "score=scores.Factuality") == 0


def test_two_inputs_with_one_name_both_leave_a_fingerprint():
    assert fingerprints({"/a/old/r.json": "1", "/a/new/r.json": "2", "/a/t.csv": "3"}) == {
        "new/r.json": "2", "old/r.json": "1", "t.csv": "3"}
    assert fingerprints({"C:\\Users\\x\\r.json": "1"}) == {"r.json": "1"}
