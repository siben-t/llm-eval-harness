"""Command-line interface: score your own runs without editing the code.

Point it at your tasks and responses. Nothing here calls a model API — you
generate responses however you like, save them as JSONL, and this scores them.
That makes a run reproducible and free to repeat.

    python cli.py --tasks data/tasks.jsonl --responses data/responses_model_a.jsonl
    python cli.py --tasks t.jsonl --responses a.jsonl --responses b.jsonl --compare
    python cli.py --tasks t.jsonl --responses a.jsonl --human-labels labels.csv
    python cli.py --tasks t.jsonl --responses a.jsonl --json scores.json --fail-under 0.8

Response files are named by their filename stem, so `responses_model_a.jsonl`
becomes the run `responses_model_a` unless you pass `--name`.

Exit codes:
    0  scored, and the whole 95% interval clears any --fail-under floor
    1  scored, but the floor is not cleared: missed, or too few tasks to tell
       (--monitor fails only when the interval shows it is missed)
    2  the check could not run -- missing file, malformed JSONL, rubric naming
       unknown checks, labels that match nothing
"""

import argparse
import json
import os
import sys

import pandas as pd

from common import Gates, guarded
from harness import load_jsonl, load_rubric, overall_scores, score_run
from report import (
    category_summary,
    compare_runs,
    dimension_summary,
    review_queue,
    run_interval,
    validate_judge,
    win_rate,
)
from stats import like, mean_ci

EXIT_OK, EXIT_BELOW_THRESHOLD, EXIT_BAD_INPUT = 0, 1, 2


def bad_input(message: str):
    """Exit 2 on stderr. Kept distinct from 1 so a missing file and a
    low-scoring run are different signals to a build system."""
    print(message, file=sys.stderr)
    return SystemExit(EXIT_BAD_INPUT)


def read_jsonl(path: str, what: str) -> list:
    if not os.path.exists(path):
        raise bad_input(f"error: no such {what} file: {path}")
    try:
        return load_jsonl(path)
    except ValueError as exc:
        raise bad_input(f"error: {exc}")


def run_name(path: str, override: str = None) -> str:
    return override or os.path.splitext(os.path.basename(path))[0]


@guarded
def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="llm-eval",
        description="Rubric-driven offline scoring for saved LLM responses.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--tasks", required=True, help="JSONL of task definitions")
    p.add_argument("--responses", required=True, action="append",
                   metavar="PATH",
                   help="JSONL of responses; repeat the flag for a second run")
    p.add_argument("--name", action="append", metavar="NAME",
                   help="name for each responses file, in the same order")
    p.add_argument("--rubric", default="rubric.json")
    p.add_argument("--compare", action="store_true",
                   help="head-to-head between the first two runs")
    p.add_argument("--human-labels", metavar="CSV",
                   help="hand labels to validate the judge against")
    p.add_argument("--queue", metavar="PATH", help="write the review queue as CSV")
    p.add_argument("--queue-threshold", type=float, default=0.7)
    p.add_argument("--fail-under", type=float, metavar="SCORE",
                   help="floor on every run's mean weighted score")
    p.add_argument("--monitor", action="store_true",
                   help="for a scheduled check: fail only on a proven fault, not on an unsettled one")
    p.add_argument("--json", metavar="PATH", help="write all results as JSON")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    try:
        gates = Gates({"--fail-under": args.fail_under}, args.monitor)
    except ValueError as exc:
        raise bad_input(f"error: {exc}")
    if args.name and len(args.name) != len(args.responses):
        raise bad_input(
            f"error: {len(args.name)} --name values for "
            f"{len(args.responses)} --responses files"
        )
    if args.compare and len(args.responses) < 2:
        raise bad_input("error: --compare needs two --responses files")

    tasks = read_jsonl(args.tasks, "tasks")
    if not os.path.exists(args.rubric):
        raise bad_input(f"error: no such rubric: {args.rubric}")
    try:
        rubric = load_rubric(args.rubric)
    except (ValueError, json.JSONDecodeError) as exc:
        # rubric names a check that doesn't exist -- fail loudly rather than
        # silently scoring three dimensions and calling it four
        raise bad_input(f"error: {exc}")

    names, frames = [], []
    for i, path in enumerate(args.responses):
        name = run_name(path, args.name[i] if args.name else None)
        if name in names:                       # pooled under one name, a bad run could hide behind a good one
            raise bad_input(f"error: two runs are called {name!r}: give each its own --name, in the order of the files")
        responses = read_jsonl(path, "responses")
        try:
            frames.append(score_run(tasks, responses, rubric, name))
        except ValueError as exc:
            raise bad_input(f"error: {exc}")
        names.append(name)

    df = pd.concat(frames, ignore_index=True)
    results = {
        "rubric": rubric["name"],
        "n_tasks": len(tasks),
        "runs": names,
        "dimension_means": dimension_summary(df).round(4).to_dict(),
        "category_means": category_summary(df).round(4).to_dict(),
        "overall": {},
        "overall_ci": {},
    }
    for name in names:
        value, low, high, n = run_interval(df, rubric, name)
        results["overall"][name] = round(value, 4)
        results["overall_ci"][name] = {"low": low, "high": high, "n_tasks": n}
        scores = overall_scores(df[df["run"] == name], rubric)
        gates.add("mean weighted score", name, value, low, high, "--fail-under", "floor", n=n, unit="tasks",
                  at=lambda k, scores=scores: mean_ci(like(scores, k)))

    if not args.quiet:
        print("=" * 62)
        print(f"EVAL REPORT  |  rubric: {rubric['name']}  |  "
              f"{len(tasks)} tasks, {len(names)} run(s)")
        print("=" * 62)
        print("\nMean score by dimension:")
        print(dimension_summary(df).round(3).to_string())
        print("\nWeighted overall, with a 95% interval over the tasks:")
        for r in gates.readings:
            print(f"  {r['subject']:<28} {r['value']:.3f} [{r['low']:.3f}, {r['high']:.3f}]")

    if args.compare:
        comparison = compare_runs(df, rubric, names[0], names[1])
        wr = results["head_to_head"] = win_rate(comparison, names[0], names[1])
        if not args.quiet:
            print(f"\nHead-to-head {names[0]} vs {names[1]}: "
                  f"{wr['wins']}W / {wr['ties']}T / {wr['losses']}L of {wr['n']}")
            told = "shown" if wr["low"] > 0 or wr["high"] < 0 else "NOT shown: the interval includes zero"
            print(f"mean difference {wr['change']:+.3f} [{wr['low']:+.3f}, {wr['high']:+.3f}], "
                  f"exact p = {wr['p']:.4f}: a real difference is {told}")
            print("\nLargest per-task gaps:")
            print(comparison.round(3).head(5).to_string())
        gates.add(f"{names[0]} minus {names[1]}", "matched tasks", wr["change"], wr["low"], wr["high"],
                  None, "floor", n=wr["n"], unit="tasks", p=wr["p"], signed=True)

    if args.human_labels:
        if not os.path.exists(args.human_labels):
            raise bad_input(f"error: no such labels file: {args.human_labels}")
        target = names[-1]
        try:
            summary, merged = validate_judge(df, args.human_labels, target)
        except ValueError as exc:
            raise bad_input(f"error: {exc}")
        results["judge_validation"] = {
            "run": target,
            "per_dimension": summary.to_dict(),
            "n_checked": len(merged),
            "n_disagreements": int((~merged["agree"]).sum()),
        }
        if not args.quiet:
            print(f"\nJudge validation against hand labels ({target}):")
            print(summary.to_string())
            bad = merged[~merged["agree"]]
            if len(bad):
                print("\nDisagreements — each one is a lesson about the judge:")
                print(bad[["task_id", "dimension", "human_score", "score"]]
                      .to_string(index=False))
            else:
                print(f"No disagreements on the {len(merged)} labels checked.")

    if args.queue:
        queue = review_queue(df, rubric, names[-1], threshold=args.queue_threshold)
        queue.to_csv(args.queue, index=False)
        results["review_queue_size"] = int(len(queue))
        if not args.quiet:
            print(f"\nWrote {len(queue)} low-scoring tasks to {args.queue}")

    if gates.gated:
        failing = {r["subject"]: r["value"] for r in gates.gated if r["fails"]}
        results["fail_under"] = {"threshold": args.fail_under, "failing_runs": failing, "passed": not failing}
    return gates.close(results, (lambda *a: None) if args.quiet else print, args.json)


if __name__ == "__main__":
    sys.exit(main())
