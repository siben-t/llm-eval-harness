# Changelog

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
