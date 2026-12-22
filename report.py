"""Reporting layer: aggregate scores, compare runs, validate the judge.

The three questions an eval report must answer, in order:
1. How good is each model, per dimension and per category?
2. Where exactly does the weaker model lose -- uniformly, or in a
   pattern? (Patterned losses have specific fixes; uniform losses
   usually mean a capability gap.)
3. Can we trust the judge? Automated checks are only as good as their
   agreement with careful human labels on an audited subset.
"""

import numpy as np
import pandas as pd

from common import as_id, load_rows
from harness import overall_scores
from stats import NAN, mean_ci


def dimension_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mean score per (run, dimension), wide format for reading."""
    return (df.groupby(["dimension", "run"])["score"].mean()
              .unstack("run").round(3))


def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mean score per (run, category), wide format."""
    return (df.groupby(["category", "run"])["score"].mean()
              .unstack("run").round(3))


def compare_runs(df: pd.DataFrame, rubric: dict,
                 run_a: str, run_b: str) -> pd.DataFrame:
    """Per-task overall scores side by side, largest win for run_a first. Round for display
    only: rounding first turns a small win into a tie."""
    a = overall_scores(df[df["run"] == run_a], rubric).rename(run_a)
    b = overall_scores(df[df["run"] == run_b], rubric).rename(run_b)
    out = pd.concat([a, b], axis=1)
    out["delta"] = out[run_a] - out[run_b]
    return out.sort_values("delta", ascending=False)


def win_rate(comparison: pd.DataFrame, run_a: str, run_b: str) -> dict:
    """Wins, ties and losses for run_a, with the mean difference, its 95% interval and an
    exact p-value: see compare.py."""
    from compare import paired_change
    c = paired_change(comparison[run_b], comparison[run_a])
    return {"wins": c["wins"], "ties": c["ties"], "losses": c["losses"], "n": c["n"],
            "change": c["change"], "low": c["low"], "high": c["high"], "p": c["p"]}


def review_queue(df: pd.DataFrame, rubric: dict, run: str,
                 threshold: float = 0.7) -> pd.DataFrame:
    """Lowest-scoring tasks for a run -- the human-review queue."""
    overall = overall_scores(df[df["run"] == run], rubric)
    low = overall[overall < threshold].sort_values()
    return low.rename("overall_score").reset_index()


def validate_judge(df: pd.DataFrame, human_path: str, run: str) -> tuple:
    """Agreement between the programmatic judge and hand labels on an audited subset: per
    dimension, how many were checked, the mean absolute difference, and the share within
    0.25 with a 95% interval. Returns (summary, every checked row).

    A label that matches nothing in the run is an error. Dropped quietly, a file of labels
    for the wrong run would report no disagreements at all.
    """
    human = pd.DataFrame(load_rows(human_path))
    need = ["task_id", "dimension", "human_score"]
    missing = [c for c in need if c not in human.columns]
    if missing:
        raise ValueError(f"{human_path}: missing columns {missing}; it has {list(human.columns)}")
    if human[need].isna().any().any():
        raise ValueError(f"{human_path}: {int(human[need].isna().any(axis=1).sum())} row(s) have a blank cell")
    human["human_score"] = pd.to_numeric(human["human_score"])
    human["task_id"] = [as_id(v) for v in human["task_id"]]
    if human.duplicated(["task_id", "dimension"]).any():
        raise ValueError(f"{human_path}: some task and dimension is labeled more than once")
    judge = df[df["run"] == run][["task_id", "dimension", "score"]]
    judge = judge.assign(task_id=[as_id(v) for v in judge["task_id"]])
    merged = human.merge(judge, on=["task_id", "dimension"], how="left")
    strays = merged[merged["score"].isna()]
    if len(strays):
        first = strays.iloc[0]
        raise ValueError(f"{human_path}: {len(strays)} label(s) match nothing scored in {run}, e.g. "
                         f"{first['task_id']} / {first['dimension']}")
    merged["abs_diff"] = (merged["human_score"] - merged["score"]).abs()
    merged["agree"] = merged["abs_diff"] <= 0.25
    rows = {}
    for dim, g in merged.groupby("dimension"):
        share, low, high = mean_ci(g["agree"].astype(float))
        rows[dim] = {"n": len(g), "mean_abs_diff": g["abs_diff"].mean(), "agreement": share,
                     "agreement_low": low, "agreement_high": high}
    return pd.DataFrame(rows).T.astype({"n": int}).rename_axis("dimension").round(3), merged


def run_interval(df: pd.DataFrame, rubric: dict, run: str) -> tuple:
    """(mean weighted score, low, high, tasks) for one run, with the task as the unit."""
    scores = overall_scores(df[df["run"] == run], rubric)
    return (*mean_ci(scores), len(scores)) if len(scores) else (NAN, NAN, NAN, 0)


def _figure(**size):
    """matplotlib is only loaded when a figure is asked for, so a gate in CI doesn't need it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt, *plt.subplots(**size)


def plot_dimension_comparison(df: pd.DataFrame, path: str) -> None:
    plt, fig, ax = _figure(figsize=(7, 4))
    dimension_summary(df).plot.bar(ax=ax, rot=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("mean score")
    ax.set_title("Mean score by dimension")
    ax.legend(title="run")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_category_heatmap(df: pd.DataFrame, run: str, path: str) -> None:
    pivot = (df[df["run"] == run]
             .groupby(["category", "dimension"])["score"].mean()
             .unstack("dimension"))
    plt, fig, ax = _figure(figsize=(7, 4))
    im = ax.imshow(pivot.values, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=8)
    ax.set_title(f"{run}: mean score by category x dimension")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
