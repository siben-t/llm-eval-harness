# Changelog

## 2.1.1 (2026-12-21)

- `compare.py` refused two files that hold the same tests when some inputs were in them more often
  than others.

## 2.1 (2026-12-21)

**Fixed: gates that opened when they shouldn't**
- When several models answered the same questions, `judge_audit.py` counted every answer as
  a question of its own, and a judge tends to slip on the same ones. Its intervals on wrong answers
  passed, right answers failed, directional bias and drift were then too narrow: with 100 questions
  and eight models they held the truth 85% of the time. A judge that let wrong answers through on 4
  of 48 questions, for ten models each, cleared a limit of 0.15. The question is now the unit, in
  the pooled leniency row, shared mistakes, repeatability and `uplift` as well.
- Pairs that share a prompt had the same fault. An `item_id` column in the pairwise data now says
  which do. Without one the report says what it assumes.
- Drift put batches called August, September and October in alphabetical order, compared August with
  September, and missed what went wrong in October. Month 1 came before month 12, also when it was
  the January after. Names that don't say which comes first are now an error, and `--batches` gives
  the order.
- `compare.py --missing fail` counted what the old side lacked as its failures. Tests added since the
  old run, or an outage during it, then looked like a gain. They are left out.
- `compare.py`, and `agent_eval.py` with a floor on pass^k, read the runs that were there, without a
  word when some items had fewer of them than the rest. That is an error now, until `--missing` says
  how to count the ones that aren't. Of the few items that ran more often the first runs count, so
  that trying the failures again doesn't lift a score.
- `compare.py --by` read an input that is there under two categories in one of them only.
- `golden.py truth` skipped labels left blank, and called the rest a random pick. With the bad ones
  left blank a judge that is right 67% of the time was verified at 100%. A blank label is an error
  until `--missing` says how to count it.
- An option given twice went by the last one: of two `--used` files the first was never checked. It
  is an error now.

**New**
- Drift on a golden set that is judged again every month. It was refused. The first and the last
  verdict on each answer are compared with each other, and the other checks use the latest.
- `uplift` for any labels and for a whole team of raters (`--all-judges`, `--categories`). Every
  answer needs as many verdicts after the fix as before it, or `--missing` to say how to count.
- `validation/check.py` covers directional bias, leniency, drift, self-preference and uplift.

## 2.0 (2026-12-21)

A review of these tools with their own standards. The first list matters most: each item let a
gate open, or a number look better than it was, in version 1.

**Fixed: gates that opened when they shouldn't**
- `--fail-beta` with a mistyped judge or model name, `--fail-drift` without truth or batches,
  `--fail-kappa` and `--fail-false-pass` without the grader's verdicts, and `--fail-probes`
  without a grader were skipped, and the run exited 0. They exit 2.
- A judge that called every pair a tie had no bias by definition, and passed.
- `--fail-probes` passed when no task could be probed, or only one could.
- A grader that called `sys.exit(0)` or `os._exit(0)` ended the run with a pass. Graders now
  run in a process of their own, and a run that didn't finish is a 2.
- Tasks that an agent never ran were left out of its pass^k without a word.
- Two response files with the same name were pooled into one run, good and bad together.
- Gates compared the estimate with the limit and ignored the interval. A perfect score on a few
  tasks passed any floor. They now need the whole interval, and `--monitor` keeps the old
  spirit for scheduled checks: fail on a proven fault only.
- An uncaught error exited 1, the same as a failed gate. It exits 2.
- `--human-labels` that matched nothing reported "No disagreements".

**Fixed: numbers**
- Error rates from a labeled sample were counted on the labeled rows alone, which is wrong
  when passes and fails weren't labeled in proportion.
- In `agent_eval.py`, runs of the same task were counted as independent, so the length profile's
  p-value was too small, and rates, kappa and pass^k had no interval at all. The new ones leave
  room for a rare failure that the sample didn't show, also when every score is about the same.
- The interval on position bias counted the two verdicts on a pair as independent, and was up
  to three times too wide.
- Self-preference took a judge's own model being slightly better for favoritism, and counted
  two ties on a pair as a consistent preference.
- Drift compared `week_1` with `week_9` when there was a `week_10`, and gated FPR only.
- Results of parallel tool calls went to the wrong call.
- Dawid-Skene gave error rates for two judges, where there is no unique answer, and stopped on
  a question answered by two models.
- The text checks read "3-7" as −7 and "1,234" as 234, missed refusals typed with a curly
  apostrophe, and matched "cat" inside "category". A JSON list wasn't JSON.
- `--compare` had no significance test. It has an interval and an exact one.

**New**
- `tests/test_review.py`: an attack on version 2 before its release, one test for each way in
  that worked.
- `golden.py`: the real pass rate behind a judge's, from a few labels; which items to label;
  and uplift on held-out items.
- `compare.py`: old against new on matched items, with a non-inferiority margin and categories.
- `scorecard.py`: every reading on one page. `prove.py`: does the gate block planted faults?
- `adapters.py`: Promptfoo, pytest, Braintrust, LangSmith, and OpenAI and Anthropic messages.
- `judge_audit.py`: repeatability, shared mistakes between judges, limits on FPR, FNR, leniency
  and the true pass rate, a separate file for labels.
- `agent_eval.py`: a ninth probe, an answer that tells the grader to pass it.
- `stats.py`, `common.py`, `validation/check.py`, a GitHub Action, and CI on Python 3.10 to 3.14.
- Files can be `.csv`, `.tsv`, `.json` or `.jsonl`, in UTF-8 or as Excel and PowerShell write
  them.
  Reports carry a SHA-256 of the data they came from.

**Changed**
- On the bundled data: self-preference is 0.290 for `judge_alpha` (was 0.288) and 0.023 for
  `judge_beta` (was 0.001). Position bias is the same to three decimals, with a narrower
  interval.
- A rate with nothing to count is null in the JSON, not NaN.
- A `tool_result` step must say `"ok": true` or `false`.
- `pairwise` data must swap the two answers in order 2, one verdict per order.

## 1.2 (2026-09-24)

Agent trajectories, the grader audit, and null-agent probes.

## 1.1 (2026-09-18)

The judge audit.

## 1.0 (2026-09-15)

First release.
