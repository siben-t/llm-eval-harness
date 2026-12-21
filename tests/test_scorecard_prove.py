"""The page adds nothing to the readings, and the proof runs real gates."""

import html
import json
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import judge_audit                                             # noqa: E402
import prove                                                   # noqa: E402
import scorecard                                               # noqa: E402

DATA = os.path.join(ROOT, "data")
PAIRS, BINARY = (os.path.join(DATA, f) for f in ("judge_pairwise.jsonl", "judge_binary.jsonl"))


@pytest.fixture(scope="module")
def judge_report(tmp_path_factory):
    out = tmp_path_factory.mktemp("r") / "judge.json"
    judge_audit.main(["--pairwise", PAIRS, "--fail-position-bias", "0.1", "--json", str(out), "--quiet"])
    return str(out)


def words(page: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<style.*?</style>", "", page, flags=re.S))).split())


def test_every_reading_is_on_the_page_and_nothing_is_loaded(judge_report, tmp_path):
    out = tmp_path / "card.html"
    assert scorecard.main([judge_report, "--title", "Judges <b>, \"May\"", "--out", str(out)]) == 0
    page = out.read_text(encoding="utf-8")
    assert not re.search(r"https?://|<script|<link|<img|@import|url\(", page) and "<b>, " not in page
    text = words(page)
    for r in json.load(open(judge_report, encoding="utf-8"))["readings"]:
        assert r["subject"] in text and scorecard.number(r["value"], r) in text
    assert "3 gated readings: 1 blocked, 1 not settled, 1 verified" in text
    assert "About 1,400 would." in text and "f2ec61d44eef" in text          # the data's fingerprint


def test_it_never_claims_a_signature_or_a_review(judge_report, tmp_path):
    out = tmp_path / "card.html"
    scorecard.main([judge_report, "--title", "T", "--by", "Some Studio", "--out", str(out)])
    assert "<strong></strong>Signed off by" in out.read_text(encoding="utf-8")
    scorecard.main([judge_report, "--title", "T", "--signed", "A. Person", "--out", str(out)])
    assert "<strong>A. Person</strong>Signed off by" in out.read_text(encoding="utf-8")


def reading(**over):
    return {"check": "true pass rate", "subject": "bot", "value": 0.74, "low": 0.62, "high": 0.83, "limit": 0.8,
            "kind": "floor", "n": 60, "unit": "labels", "state": "blocked", "note": "", "signed": False, **over}


def test_the_headline_puts_the_real_rate_beside_the_judges():
    said = reading(check="pass rate the judge reports", value=0.87, low=0.82, high=0.91, limit=None, state="reported")
    text = words(scorecard.build([{"readings": [reading(), said]}], "T"))
    assert "The judge says 87%. It is really about 74%, and the 95% interval runs from 62% to 83%." in text


def test_undefined_and_unknown_readings_are_still_shown():
    empty = reading(check="position bias", value=None, low=None, high=None, kind="within", state="undefined",
                    note="it called every pair a tie")
    odd = reading(check="something new", subject="x", limit=0.1, kind="ceiling")
    text = words(scorecard.build([{"readings": [empty, odd]}], "T"))
    assert "nothing to measure" in text and "That is not a pass." in text and "Something new: x." in text


@pytest.mark.parametrize("content", ["not json", "[]", "{}", '{"readings": []}'])
def test_a_report_without_gated_readings_is_an_error(tmp_path, content):
    path = tmp_path / "r.json"
    path.write_text(content)
    assert scorecard.main([str(path), "--title", "T", "--out", str(tmp_path / "o.html")]) == 2


def test_the_plot_puts_out_of_bounds_on_the_right():
    def dot(**over):
        return float(re.search(r'cx="([\d.]+)"', scorecard.plot(reading(**over)))[1])
    assert dot(value=0.7) > 100 > dot(value=0.9)                            # a floor
    assert dot(kind="ceiling", limit=0.1, value=0.2, low=0.1, high=0.3) > 100
    for value, low, high in ((-0.2, -0.3, -0.1), (0.2, 0.1, 0.3)):
        assert dot(kind="within", limit=0.15, value=value, low=low, high=high) > 100


# --- prove ------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def beta(tmp_path_factory):
    """judge_beta alone: it passes the gate below as it is."""
    folder, out = tmp_path_factory.mktemp("beta"), []
    for name, source in (("v.jsonl", BINARY), ("p.jsonl", PAIRS)):
        with open(source, encoding="utf-8") as f:
            (folder / name).write_text("".join(x for x in f if '"judge": "judge_beta"' in x), encoding="utf-8")
        out.append(str(folder / name))
    return out


GATE = ["--", sys.executable, os.path.join(ROOT, "judge_audit.py"), "--quiet"]


def test_a_working_gate_is_proven(beta, tmp_path):
    out = tmp_path / "o.json"
    limits = ["--binary", "{}", "--fail-fpr", "0.2", "--fail-fnr", "0.2", "--fail-drift", "0.12"]
    assert prove.main(["--verdicts", beta[0], "--json", str(out), *GATE, *limits]) == 0
    runs = {r["fault"]: r["exit"] for r in json.loads(out.read_text())["runs"]}
    assert runs == {"none": 0, "passes-everything": 1, "lenient": 1, "strict": 1, "late-drift": 1, "cut-short": 2,
                    "empty-file": 2, "column-gone": 2}


def test_a_gate_with_a_blind_spot_is_named(beta, capsys):
    blind = [*GATE, "--binary", "{}", "--fail-fpr", "0.2"]
    assert prove.main(["--verdicts", beta[0], *blind]) == 1
    assert "does not see: strict" in capsys.readouterr().out
    assert prove.main(["--verdicts", beta[0], "--faults", "lenient,empty-file", *blind]) == 0


def test_faults_in_pairs(beta):
    assert prove.main(["--pairs", beta[1], "--faults", "first-answer,all-ties", *GATE, "--pairwise", "{}",
                       "--fail-position-bias", "0.1"]) == 0


def test_a_gate_that_never_passes_proves_nothing(beta, capsys):
    assert prove.main(["--verdicts", beta[0], "--faults", "lenient", *GATE, "--binary", "{}", "--fail-fpr", "0.01"]) == 1
    assert "Start from a clean file" in capsys.readouterr().out


@pytest.mark.parametrize("args", [["--verdicts", BINARY], ["--verdicts", BINARY, "--", "true"],
                                  ["--verdicts", BINARY, "--faults", "nonsense", "--", "true", "{}"],
                                  ["--labels", BINARY, "--", "true", "{}"]])
def test_a_proof_that_cannot_run_exits_two(args):
    assert prove.main(args) == 2
