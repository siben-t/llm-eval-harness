"""Harness core: score a run of model responses against a rubric.

The rubric lives in rubric.json as data, not code -- dimensions map to
check functions by name, with a weight per dimension. Scores come out
in long format (task_id, category, dimension, score), the same tidy
shape used in annotation-qa-toolkit, so the same aggregation habits
apply.
"""

import json

import pandas as pd

from checks import CHECKS
from common import as_id, load_rows, read_text


def load_jsonl(path: str) -> list:
    return load_rows(path)


def load_rubric(path: str = "rubric.json") -> dict:
    rubric = json.loads(read_text(path))
    if not isinstance(rubric, dict) or not rubric.get("dimensions"):
        raise ValueError(f"{path}: a rubric needs a name and at least one dimension")
    unknown = set(rubric["dimensions"]) - set(CHECKS)
    if unknown:
        raise ValueError(f"rubric names unknown checks: {sorted(unknown)}")
    for name, spec in rubric["dimensions"].items():
        weight = spec.get("weight") if isinstance(spec, dict) else None
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not weight > 0:
            raise ValueError(f"rubric dimension {name!r}: weight must be a number above 0, got {weight!r}")
    return rubric


def score_run(tasks: list, responses: list, rubric: dict,
              run_name: str) -> pd.DataFrame:
    """Score one model run. Returns long-format DataFrame with columns:
    run, task_id, category, dimension, score. Dimensions that don't
    apply to a task are simply absent (None scores are dropped)."""
    tasks, responses = ([{**r, "task_id": as_id(r.get("task_id"))} for r in rows] for rows in (tasks, responses))
    for rows, what, need in ((tasks, "task", ("task_id",)), (responses, "response", ("task_id", "response"))):
        for n, r in enumerate(rows, 1):
            absent = [c for c in need if r.get(c) is None]
            if absent:
                raise ValueError(f"{what} row {n}: missing {absent}")
        ids = [r["task_id"] for r in rows]
        if len(set(ids)) < len(ids):
            raise ValueError(f"run '{run_name}': {what} {next(i for i in ids if ids.count(i) > 1)!r} appears more than once")
    by_id = {r["task_id"]: r["response"] for r in responses}
    missing = [t["task_id"] for t in tasks if t["task_id"] not in by_id]
    if missing:
        raise ValueError(f"run '{run_name}' missing responses for: {missing}")
    known = {t["task_id"] for t in tasks}
    strays = [i for i in by_id if i not in known]
    if strays:
        raise ValueError(f"run '{run_name}' has responses to unknown tasks: {strays[:5]}")

    rows = []
    for task in tasks:
        response = str(by_id[task["task_id"]])
        for dim in rubric["dimensions"]:
            score = CHECKS[dim](task, response)
            if score is None:
                continue
            rows.append({
                "run": run_name,
                "task_id": task["task_id"],
                "category": task.get("category") or "uncategorized",
                "dimension": dim,
                "score": float(score),
            })
    if not rows:
        raise ValueError("no dimension of the rubric applies to any task")
    return pd.DataFrame(rows)


def overall_scores(df: pd.DataFrame, rubric: dict) -> pd.Series:
    """Weighted overall score per task: weighted mean over the
    dimensions that applied, re-normalizing weights to those present."""
    weight = df["dimension"].map({d: spec["weight"] for d, spec in rubric["dimensions"].items()})
    totals = pd.DataFrame({"score": df["score"] * weight, "weight": weight}).groupby(df["task_id"]).sum()
    return totals["score"] / totals["weight"]
