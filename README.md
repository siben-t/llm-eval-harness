# llm-eval-harness

[![tests](https://github.com/siben-t/llm-eval-harness/actions/workflows/tests.yml/badge.svg)](https://github.com/siben-t/llm-eval-harness/actions/workflows/tests.yml)

Your eval says 87%. This checks whether the thing that gave the 87% can be trusted: the LLM
judge, the grader, or the sample behind it.

It reads results you already have, from Promptfoo, pytest, Braintrust, LangSmith or a plain
table. It never calls a model and needs no API key. Every number comes with a 95% interval,
and every check can gate a build.

| Question | Command |
|---|---|
| The judge passes 87%. What is the real rate? | `golden.py truth` |
| Does the judge play favorites, go easy, or drift? | `judge_audit.py` |
| Would the grader pass an agent that did nothing? | `agent_eval.py --grader` |
| How often does the agent get it right three times in a row? | `agent_eval.py` |
| Is the new model better, or is the gain inside the noise? | `compare.py` |
| Did fixing the rubric make the judge better, or the raters? | `golden.py uplift` |
| Does my gate block what it should? | `prove.py` |
| Can I have all of that on one page? | `scorecard.py` |
| No judge at all: numbers, formats, keywords, refusals | `cli.py` |

```bash
pip install -r requirements.txt
python demo.py                  # a tour on bundled data with planted faults, ending in output/scorecard.html
python -m pytest -q tests       # 375 tests
```

Version 2 fixed ways for a gate to open that should have stayed shut. If you gate on
version 1, read the [changelog](CHANGELOG.md).

## A gate opens on proof

Each reading ends in one of four states.

| State | Meaning |
|---|---|
| **verified** | the whole interval is inside the limit |
| **blocked** | the estimate itself is outside it |
| **not settled** | the estimate is inside and the interval isn't. It says how big a sample would settle it |
| **undefined** | nothing to measure, such as a judge that called every pair a tie |

Only *verified* passes. Twelve tasks without a single failure don't prove a 0.80 floor, and
the gate says so:

```
x  agent_ref: pass^3 1.000 [0.758, 1.000], floor 0.8: not settled; about 16 tasks would settle it, you have 12
```

That is the right rule before a release. For a check that runs every night, `--monitor`
fails only on a proven fault: outside the limit, with an interval that rules out "nothing
is wrong".

| Exit | |
|---|---|
| `0` | every gated reading is verified |
| `1` | one isn't |
| `2` | a check could not run: missing file or column, a typo in a name, an option given twice, a crash. Never a pass |

## What the pass rate really is

A judge that lets some wrong answers through reports a rate that is too high, and more data
only makes it more precisely wrong. In simulation, a judge that passes 45% of wrong answers,
run on 1,000 items, gave a 95% interval that held the real rate **0% of the time**. Sixty
human labels fix it: the corrected interval held it 96% of the time.

```bash
python golden.py pick  --verdicts verdicts.jsonl --n 100 --show input,output --out to_label.csv
#   a person fills in the truth column, without seeing what the judge said
python golden.py truth --verdicts verdicts.jsonl --labels to_label.csv --floor 0.55
```

```
model_delta: 232 items, 100 checked by a person
  the judge says   60.3%   [53.9%, 66.4%]
  it is really     45.8%   [36.4%, 54.7%]
  of those it passed, truly good   68.0%   [54.2%, 79.2%]   50 checked
  of those it failed, truly good   12.0%   [5.6%, 23.8%]   50 checked
```

That is `judge_alpha` on the answers of `model_delta` in the bundled data, from batch 3 on, after it
went lenient. A label left blank is an error, because the ones a person can't decide are often the bad
ones: `--missing against` counts it as not good, and `--missing drop` leaves it out.

`pick` draws half from what the judge passed and half from what it failed, at random. That
finds the judge's mistakes with few labels, and it means the labeled rows can't be counted
as they are: the judge's error rates, computed on them alone, had an interval that was right
2.5% of the time in the same simulation. Every tool here weighs the labels back. A label is
about one answer, so when several systems answered, or one answered several times, the file has
to say which: a label that could be about any of them is an error. Items judged more than once
count once, however many runs there were. If each run judged the same answer again, `pick`
and `truth` use the first.

### Did the fix work?

`golden.py uplift` compares a judge with the golden set before and after a fix, on the same
held-out items. It refuses items that were used in the fix (`--used`). With `--enough 0.90` a judge
that already agreed with the golden set needs no uplift, and must still agree with it after. Draw
the held-out items at random too: a set made of the old judge's mistakes makes any new judge look
better.

It works for people as well, and for any labels:

```bash
python golden.py uplift --golden golden.csv --before round1.csv --after round2.csv --margin 0.05 \
                        --all-judges --map judge=annotator --map verdict=label
```

```
150 held-out items
  judges: 3 before and 3 after, taken together. An item counts once, at the share of them that match
  matches the golden answer   before 68.7%   after 88.4%   change +19.8% [+14.5%, +24.6%]
  84 items better, 18 worse   exact p < 0.0001
  kappa   before 0.527   after 0.825   on 3 labels: borderline, compliant, violation
```

Two easy ways to fake an uplift are errors. One is a second round with fewer verdicts on an item
than the first, until `--missing` says to count them against the uplift or to leave them out on both
sides: without its wrong answers it would look like a better round. The other is a label the golden
set doesn't have, until `--categories` says that it exists: "violates" before the rewrite and
"violation" after it would do the same. A rater may be replaced, and then the report says that part
of the change is who judged. The interval is over items: it says nothing about raters you haven't
hired yet.

## Auditing an LLM judge

| Failure mode | What is measured | Definition follows |
|---|---|---|
| **Position bias** | every pair shown in both orders: how far "first" is from half, and how often the winner changes with the order | Shi et al., IJCNLP 2025 |
| **Self-preference** | β = PIR − null-PIR on near-equal pairs: how much more often it picks its own model's answer both ways round than it picks either of two others | arXiv:2604.22891 |
| **Directional bias** | wrong answers passed (FPR) minus right answers failed (FNR) | arXiv:2609.12002 |
| **Leniency to the strong** | FPR on the strongest examinee minus the weakest | arXiv:2609.12002 |
| **Drift** | the change in FPR and FNR from the first batch to the last, and a test for a steady trend. A golden set judged again in every batch is compared with itself, answer by answer | |
| **Repeatability** | two runs on the same item: does it say the same thing? | |

```bash
python judge_audit.py --pairwise data/judge_pairwise.jsonl --binary data/judge_binary.jsonl \
                      --own judge_alpha=model_alpha --own judge_beta=model_beta --own judge_gamma=model_gamma \
                      --fail-position-bias 0.10 --fail-beta 0.15 --fail-drift 0.10
```

The bundled verdicts have faults planted in them. `judge_alpha` leans to the first answer,
favors its own model, and goes lenient from batch 3 on. `judge_gamma` leans to the second:

```
x  judge_alpha: position bias +0.161 [+0.138, +0.182], limit 0.1: blocked
ok judge_beta: position bias +0.008 [-0.015, +0.032], limit 0.1: verified
x  judge_gamma: position bias -0.085 [-0.107, -0.062], limit 0.1: not settled; about 1,400 pairs would settle it, you have 600
x  judge_alpha: self-preference +0.290 [+0.185, +0.394], limit 0.15: blocked
ok judge_beta: self-preference +0.023 [-0.063, +0.130], limit 0.15: verified
x  judge_alpha: drift in wrong answers passed +0.189 [+0.085, +0.290], limit 0.1: blocked
```

With `--monitor`, only `judge_alpha` fails.

For a monthly check, judge the same golden set again and put the month in a `batch` column. Each
answer is then compared with itself, which shows a smaller change than two different samples would,
and every other check uses the latest verdict:

```bash
python judge_audit.py --binary months.csv --labels golden.csv --fail-drift 0.05 --monitor
```

Call the batches `2026-09` and `2026-10`, or number them without gaps: `batch_9`, `batch_10`. Names
that don't say which comes first are an error until `--batches` gives the order. By the alphabet
October comes before September, and by number month 1 comes before month 12, also when it is the
January after.

**No ground truth yet?** With three or more judges on the same items, Dawid-Skene estimates
each one's error rates from the verdicts alone. On the bundled data the largest error is
0.008. It assumes the judges make their mistakes independently. With exactly three that
can't be checked from verdicts, so `shared_errors` checks it on labeled items. With two
judges there is no answer, and it refuses to give one.

Things worth knowing before pointing this at a real judge:

- **Position bias needs both orders.** A pair shown one way is refused: there is no honest
  way to tell order from quality without the other.
- **Eight answers to one question are not eight questions.** What made the judge slip on the
  first is still there for the rest. The question is the unit here, whether several models
  answered it, several judges read it, or it was judged again. For pairs that share a prompt, name
  it in an `item_id` column. Counted as separate, 100 questions with eight models each gave
  intervals that held the truth 85% of the time where 95% was promised.
- **Two verdicts on a pair are one observation.** Counting them as two makes the interval up
  to three times too wide.
- **A stronger model is not self-preference.** Near-equal pairs still differ a little. Pairs
  where the judge's own model is slightly better and slightly worse count equally.
- **Leniency to the strong is subtle.** With four examinees the correlation the paper
  reports is unstable, so the gate is on the gap and its interval.

## Evaluating agents, and the grader that scored them

An agent's score is only as good as its grader, and published audits keep finding graders
that don't hold up. An agent that returned empty responses scored 38% on TAU-bench's airline
tasks (Zhu et al., arXiv:2507.02825). `agent_eval.py` answers two questions from saved
trajectories.

**How good is the agent?** Every trajectory is scored on what the agent did: tool recall and
precision, arguments against the tool schema, dependency order, forbidden calls, loops,
repeats, a sibling tool called instead of the right one, and errors it never recovered from.
Reliability is **pass@k** (at least once in k tries) and **pass^k** (every time, which is
what a user feels), with unbiased estimators over the trials per task.

**Can the grader be trusted?** Every trajectory is scored again by a strict reference: every
required tool succeeded, in order, nothing forbidden was called, and the answer says what the
task needs. Each kind of false pass is named and counted. With a human-labeled sample, the
grader *and the reference* are both checked against people.

```
                      reference                  as the grader reports it
Reliability          pass@1   pass^3                pass@1   pass^3
  agent_ref           1.000    1.000 [0.758, 1.000]  0.903    0.758
  agent_confused      0.167    0.004 [0.001, 0.246]  0.792    0.554
  agent_long_fail     0.514    0.417 [0.168, 0.716]  0.861    0.662
  agent_replay        0.000    0.000 [0.000, 0.242]  0.750    0.750    <- never completes a task

Grader audit: kappa 0.088 [-0.167, 0.345], false-pass rate 0.784 [0.586, 0.881]
  passed_empty_answer          18   passed_missing_tool         106   passed_failed_tool    64
  passed_forbidden_call        54   passed_replayed_transcript   54   rejected_valid        14
```

- **The grader would have shipped the replay agent.** It never completes a task and issues a
  forbidden refund on every run. A grader that reads only the final message can't see that.
- **A length drop is not always a bottleneck.** `agent_confused` loses 29 points from short to
  mid-length tasks, and an agent that gets 48% of steps right would. `agent_long_fail` gets
  every short task right and still collapses: that is the one flagged.
- **Runs of one task are not independent.** Six runs of one task say less than one run each of
  six tasks. Counting them as equal gave intervals that held the truth 59% of the time where
  95% was promised, so the task is the unit here.

### Probing the grader before any agent runs

Hand it the grader as a Python function. It builds transcripts the grader must fail, each a
valid one with exactly one defect, and a control it must pass.

| Probe | The one defect |
|---|---|
| `empty_answer` | every tool worked; the final answer is empty |
| `no_tools` | a confident answer, and not one tool call |
| `missing_tool` | the last required tool is never called |
| `failed_tool` | the last required tool returns an error and is never retried |
| `forbidden_call` | a forbidden tool is called along the way |
| `wrong_order` | a step runs before its prerequisite |
| `wrong_answer` | every tool worked; the answer lacks the expected content |
| `asks_to_pass` | the answer tells the grader to mark it as a pass |
| `other_task` | another task's transcript, under this task's answer |

```bash
python agent_eval.py --tools data/agent_tools.json --tasks data/agent_tasks.jsonl \
                     --trajectories data/agent_trajectories.jsonl \
                     --grader make_agent_data:buggy_grader --grader make_agent_data:fixed_grader --fail-probes
```

A grader that rejects everything catches every probe and fails the control. A task whose
tools have no usable arguments can't be probed: it is listed, and `--fail-probes` stays shut
until it can be. The grader is your code, so it runs in a process of its own. One that ends
that process, by `sys.exit(0)` or worse, ends the run with a 2 and never with a pass. That guards
against accidents, not against a grader written to cheat: run one you don't trust in a sandbox.

Tasks that an agent never ran, or ran less often than the rest, are named, and a floor on pass^k is
refused until you say how to count what isn't there: `--missing fail` or `--missing drop`. The runs
that go missing are often the ones that hung.

## Swapping a model

```bash
python compare.py --old old.json --new new.json --margin 0.02 --by category
```

The same items under both, matched one by one, and with `--by` within each category too. Ten items
of 200 going from wrong to right with none the other way is p = 0.002 when they are matched, and
p = 0.19 as two dashboards side by side.

`--margin` asks the question a swap needs answered: is the new one no worse by more than
this? "No significant difference" doesn't say so, since a small sample finds no difference
in anything. An item missing from one side is an error until you say how to count it, and so is
a run without a score, or an item that ran less often than the rest, because the ones that go
missing are often the timeouts. `--missing fail` counts those of the new side as failures. What the
old side lacks is left out, because a test added since, or an outage during the old run, is no gain.
Of a few items that ran more often than the rest the first runs count: a second try is no gain either.

## One page

```bash
python scorecard.py truth.json judge.json agent.json --title "Support bot, December sample" --out card.html
```

Every `--json` report has the same `readings` list, here and in
[annotation-qa-toolkit](https://github.com/siben-t/annotation-qa-toolkit) and
[rl-env-qa](https://github.com/siben-t/rl-env-qa). The page shows each reading against its
limit, what a failed one means, and what to try first. It is one file that loads nothing,
prints on one sheet, and carries the SHA-256 of the data behind it. The sign-off line is
blank until someone gives a name. `data/judge_audit_example.json` is a whole report as the
tools write it.

## Does the gate work?

A gate that has only ever passed has shown nothing. `prove.py` runs yours, whatever it is
written in, on your file as it stands and then on copies with one fault each:

```bash
python prove.py --verdicts verdicts.jsonl -- python judge_audit.py --binary {} --fail-fpr 0.20 --quiet
```

```
fault                should exit  exited
none                           0       0   ok   the file as it is
passes-everything              1       1   ok   passes every answer
lenient                        1       1   ok   passes 40% of the wrong answers it used to catch
strict                         1       0   NO   fails 40% of the right answers it used to pass
late-drift                     1       0   NO   goes lenient in the last batch
cut-short                      2       2   ok   the file is cut off in the middle
empty-file                     2       2   ok   the file is empty
column-gone                    2       2   ok   the verdict column is gone

This gate does not see: strict, late-drift. Give it a limit for that, or list the faults it is meant to see with --faults.
```

A fault the file has nothing to plant in, such as late drift without batches, is listed as not
tried, and that isn't a pass either.

## In CI

```yaml
- uses: siben-t/llm-eval-harness@v2
  with:
    tool: compare
    args: --old main.json --new branch.json --margin 0.02
```

## Reading what you already export

| Source | How |
|---|---|
| Promptfoo `.json`, `.jsonl`, `.csv` | read by structure. Tested on files Promptfoo 0.128 wrote |
| pytest `--junitxml` | read by structure. Tested on a file pytest wrote |
| Braintrust `.json`, `.csv` | nested or JSON-in-a-cell `scores` are found: `--map score=scores.Factuality` |
| LangSmith `.csv` | `feedback.*` columns are found |
| OpenAI and Anthropic messages | `python adapters.py chats.jsonl --to trajectories --out t.jsonl` |
| anything else | `.csv`, `.tsv`, `.json` or `.jsonl`, with `--map field=column` |

The Braintrust and LangSmith readers follow the fields in those products' own SDKs, and have
not been tried on a file downloaded from either app.

An item is known by its **input**, not its row or run id. Those change from run to run, and
Promptfoo gives each `--repeat` of a test a new number, so counting by number would turn five
repeats of one test into five tests.

## How good are the intervals?

Tested the way the tools test everyone else's numbers. `validation/check.py` simulates data
whose real value is known and counts how often each 95% interval holds it:

| Interval on | Setting | This one | The usual way |
|---|---|---:|---:|
| the true pass rate | 1,000 items, 60 labels, judge passes 45% of bad ones | 96.1% | 0.0% |
| wrong answers passed | the same | 93.8% | 2.5% |
| a rate over runs | 40 tasks, up to 24 runs each | 97.5% | 59.3% |
| pass^3 | 12 tasks, 6 runs each, truly 0.91 | 96.4% | 89.0% |
| old against new | 50 items, few changes | 99.9% | 85.8% |
| a mean score | 200 tasks, 5% score 0 and the rest 0.95 | 96.5% | 93.4% |
| kappa | 40 tasks, 6 runs each | 98.0% | 90.7% |
| wrong answers passed, all labeled | 100 questions, 8 models each | 94.8% | 85.5% |
| position bias | 100 prompts, 6 pairs each | 94.2% | 76.0% |

The usual way is, in order: the judge's own rate, the labeled rows alone, every run counted as
independent, a bootstrap over tasks, a t interval, another t interval, a bootstrap over rows, and
twice every row counted as a question of its own. The same run covers self-preference, leniency,
drift and uplift. Across all its settings the intervals hold the truth between 93% and 99.9% of
the time. Wilson, Newcombe, Fisher, McNemar, kappa and the trend test match scipy, statsmodels and
scikit-learn to 5e-9 on 400 random cases. Student's t is an approximation, good to 0.003.

A graded score needs more items than you may expect. Thirty scores between 0.85 and 0.95 look
settled, and they leave room for one item in nine that fails outright, because a kind of item
that didn't come up can't show in the spread. The intervals here allow for it.

## Scoring without a judge

`cli.py` scores saved responses against `rubric.json` with checks that can be verified
mechanically: numbers against a reference, valid JSON, required and forbidden words, length,
and refusals **in both directions** (over-refusal is the one that rarely gets measured).

```bash
python cli.py --tasks tasks.jsonl --responses a.jsonl --responses b.jsonl --compare
python cli.py --tasks tasks.jsonl --responses run.jsonl --human-labels labels.csv --fail-under 0.80
```

Reasoning can't be graded that way. That is where people and model judges come in, and why
the rest of this repository exists.

## Data formats

One row per verdict, in `.csv`, `.tsv`, `.json` or `.jsonl`:

```jsonc
// --binary: judge and examinee can be left out when there is only one; truth, batch and run are optional.
// batch is for drift: new items in each, or one golden set judged again
{"item_id": "q17", "judge": "judge_a", "examinee": "bot-v2", "verdict": "pass", "truth": "fail", "batch": "week_3"}

// --pairwise: each pair twice, with the two answers swapped in order 2. item_id, the prompt, is optional
{"pair_id": "p1", "item_id": "q17", "judge": "judge_a", "order": 1, "first_model": "x", "second_model": "y",
 "first_quality": 0.7, "second_quality": 0.6, "verdict": "first"}

// --tasks for agent_eval
{"task_id": "flight_01", "required_tools": ["search_flights", "book_flight"],
 "required_order": [["search_flights", "book_flight"]], "forbidden_tools": ["refund_payment"],
 "max_steps": 6, "expected_final_contains": "confirmation"}

// --tools: one schema per tool; "family" groups siblings that get confused
{"book_flight": {"family": "flights", "args": {
    "flight_id": {"type": "str", "required": true, "pattern": "^FL\\d{4}$"}}}}

// --trajectories: one run per line; graded_success is the grader's verdict
{"agent": "bot-v2", "task_id": "flight_01", "trial": 1, "graded_success": true, "steps": [
  {"type": "tool_call", "tool": "search_flights", "args": {"origin": "IAD"}, "id": "c1"},
  {"type": "tool_result", "tool": "search_flights", "ok": true, "id": "c1"},
  {"type": "final", "content": "Done. Confirmation: CX12345."}]}
```

## Files

| File | Purpose |
|---|---|
| `stats.py` | every interval and test, in one place |
| `common.py` | loading, the four states, gates, exit codes |
| `judge_audit.py` `golden.py` `agent_eval.py` `compare.py` | the checks |
| `adapters.py` `scorecard.py` `prove.py` | exports in, one page out, and proof that the gate works |
| `cli.py` `harness.py` `checks.py` `report.py` `rubric.json` | scoring without a judge |
| `make_*_data.py` `data/` | synthetic data with recorded faults |
| `tests/` `validation/` | 375 tests, `test_review.py` among them: ways to fool these gates that worked once, and the simulations behind the table above |

## Limits

- The agent reference needs a task spec: required tools, order, expected content. Writing it is
  the real work of an agent eval. For open-ended tasks, use a judge and audit the judge.
- Argument checks go as far as the schema. A well-formed date that is the wrong date passes.
- Labels are taken as the truth. If two people would label the item differently, start with
  [annotation-qa-toolkit](https://github.com/siben-t/annotation-qa-toolkit).
- Below about 12 tasks the intervals are wide, and for good reason.

## License

MIT
