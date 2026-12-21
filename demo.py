"""A tour on the bundled synthetic data: two model runs, three judges, four agents and a
grader, each with faults planted in it. It ends with the one-page scorecard.

Run:  python demo.py        (writes output/ and figures/, takes a few seconds)
"""

import json
import os

import pandas as pd

import agent_eval
import golden
import judge_audit
import scorecard
from compare import paired_change, verdict
from harness import load_jsonl, load_rubric, score_run
from report import (
    compare_runs,
    dimension_summary,
    plot_category_heatmap,
    plot_dimension_comparison,
    review_queue,
    validate_judge,
    win_rate,
)


def title(text: str) -> None:
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def two_runs() -> None:
    title("1. TWO MODEL RUNS, 24 TASKS   checks.py, compare.py")
    tasks, rubric = load_jsonl("data/tasks.jsonl"), load_rubric("rubric.json")
    df = pd.concat([score_run(tasks, load_jsonl(f"data/responses_{run}.jsonl"), rubric, run)
                    for run in ("model_a", "model_b")], ignore_index=True)
    print(dimension_summary(df).to_string())
    wr = win_rate(compare_runs(df, rubric, "model_a", "model_b"), "model_a", "model_b")
    print(f"\nmodel_a minus model_b, task by task: {wr['change']:+.3f} [{wr['low']:+.3f}, {wr['high']:+.3f}], "
          f"{wr['wins']} won, {wr['losses']} lost, exact p = {wr['p']:.4f}")
    print("Where is the gap? Intervals widened for four looks:")
    wide = df.pivot(index=["dimension", "task_id"], columns="run", values="score")
    for dim, g in wide.groupby("dimension"):
        c = paired_change(g["model_b"], g["model_a"], looks=4)
        print(f"  {dim:<12}{c['n']:>3} tasks   {c['change']:+.3f} [{c['low']:+.3f}, {c['high']:+.3f}]   {verdict(c)}")
    print("model_a is better overall, and 24 tasks can't show in which dimension.")

    queue = review_queue(df, rubric, "model_b", threshold=0.7)
    queue.to_csv("output/review_queue_model_b.csv", index=False)
    checked, merged = validate_judge(df, "data/human_labels.csv", "model_b")
    print(f"\n{len(queue)} low-scoring model_b tasks are in output/review_queue_model_b.csv.")
    print(f"The checks agree with {int(merged['agree'].sum())} of {len(merged)} hand labels.")
    plot_dimension_comparison(df, "figures/dimension_comparison.png")
    plot_category_heatmap(df, "model_b", "figures/category_heatmap.png")


def the_real_rate() -> None:
    title("2. WHAT DOES THE JUDGE'S PASS RATE REALLY WEIGH?   golden.py")
    rows = [r for r in load_jsonl("data/judge_binary.jsonl")
            if r["judge"] == "judge_alpha" and r["examinee"] == "model_delta" and r["batch"] >= 3]
    truth = {r["item_id"]: r["truth"] for r in rows}
    with open("output/verdicts.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({k: v for k, v in r.items() if k != "truth"}) + "\n" for r in rows)
    golden.main(["pick", "--verdicts", "output/verdicts.jsonl", "--n", "100", "--out", "output/to_label.csv"])
    picked = pd.read_csv("output/to_label.csv", dtype=str)              # here a person would read each item
    picked.assign(truth=[truth[i] for i in picked["item_id"]]).to_csv("output/labeled.csv", index=False)
    golden.main(["truth", "--verdicts", "output/verdicts.jsonl", "--labels", "output/labeled.csv",
                 "--floor", "0.55", "--json", "output/truth.json"])


def the_judges() -> None:
    title("3. THREE JUDGES   judge_audit.py")
    judge_audit.main(["--pairwise", "data/judge_pairwise.jsonl",
                      "--own", "judge_alpha=model_alpha", "--own", "judge_beta=model_beta",
                      "--own", "judge_gamma=model_gamma",
                      "--fail-position-bias", "0.10", "--fail-beta", "0.15", "--json", "output/judges.json"])


def the_agents() -> None:
    title("4. FOUR AGENTS, AND TWO GRADERS   agent_eval.py")
    agent_eval.main(["--tools", "data/agent_tools.json", "--tasks", "data/agent_tasks.jsonl",
                     "--trajectories", "data/agent_trajectories.jsonl", "--fail-false-pass", "0.20",
                     "--fail-pass-hat-k", "0.80", "--grader", "make_agent_data:buggy_grader",
                     "--grader", "make_agent_data:fixed_grader", "--fail-probes", "--json", "output/agents.json"])


def main() -> None:
    os.makedirs("output", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    two_runs()
    the_real_rate()
    the_judges()
    the_agents()
    title("5. ONE PAGE   scorecard.py")
    scorecard.main(["output/truth.json", "output/judges.json", "output/agents.json",
                    "--title", "Bundled synthetic data", "--stage", "As found", "--out", "output/scorecard.html"])


if __name__ == "__main__":
    main()
