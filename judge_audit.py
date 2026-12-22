"""Audit an LLM-as-a-judge for the failure modes that make its scores untrustworthy.

Each check gives a number, an interval and a named source for the definition:

  position bias      does the verdict change when the two responses swap
                     places? Measured by showing every pair in both orders.
                     (Shi et al., "A Systematic Study of Position Bias in
                     LLM-as-a-Judge", IJCNLP 2025)
  self-preference    does the judge favour outputs from its own model family,
                     over and above ordinary consistency? beta = PIR - null-PIR
                     on equal-quality pairs. (arXiv:2604.22891)
  directional bias   on correct/incorrect verdicts: FPR - FNR. Positive = lenient,
                     negative = strict. Plus capability-dependent leniency: does
                     FPR rise with the examinee's true accuracy?
                     (arXiv:2609.12002, Sept 2026)
  drift              do FPR / FNR move across batches over time?
  repeatability      asked the same thing twice, does it say the same thing?

And two repairs. true_pass_rate turns the judge's pass rate into the real one, using a few
human labels: a dashboard that says 87% may be weighing 74%. Dawid-Skene EM over three or
more judges estimates each judge's error rates WITHOUT ground truth and produces a weighted
vote. When truth is available the audit reports how close the label-free estimate came,
which is the test of whether you could run this on a live system.

Nothing here calls a model. Verdicts are data you already have.

Input formats (.jsonl, .json, .csv or .tsv, one row per verdict; --binary also takes a
Promptfoo export, where every assertion is a judge):

  pairwise:  pair_id, judge, order (1|2), first_model, second_model,
             first_quality, second_quality, verdict ("first"|"second"|"tie")
             -- each pair_id must appear with order 1 AND order 2 per judge, with the two
             responses swapped. item_id is optional: the prompt, when several pairs answer one
  binary:    item_id, judge, examinee, verdict (0|1, true/false, pass/fail), truth (the same,
             optional, and it may be blank for items nobody labeled), batch (optional, for
             drift: new items in each batch, or one golden set judged again in every batch. Names
             that say which comes first, such as 2026-09 and 2026-10, or --batches),
             run (optional, for repeatability: the same item judged again).
             judge and examinee may be left out when there is only one.
             Human labels can also come from their own file: --labels, with item_id and truth, and
             run when the verdicts hold several runs that may not have judged the same answer

CLI:
  python judge_audit.py --pairwise data/judge_pairwise.jsonl \
                        --binary data/judge_binary.jsonl \
                        --own judge_alpha=model_alpha --own judge_beta=model_beta \
                        --json audit.json --fail-position-bias 0.10 --fail-beta 0.15 --fail-drift 0.10
Exit 0 if every gated reading is verified; 1 if any isn't; 2 if a check could not run.

The item is the unit throughout. Eight models' answers to one question, or six pairs on one
prompt, share whatever makes the judge slip there, and counting them as separate evidence gave
intervals that held the truth 85% of the time instead of 95%.
"""

import sys

import numpy as np
import pandas as pd

from adapters import load_verdicts
from common import (EXIT_BAD_INPUT, EXIT_FAIL, EXIT_OK, Gates, Parser, as_binary, as_id, guarded, in_order, json_safe,  # noqa: F401
                    load_rows, natural, p_text)
from stats import (NAN, change, combine, difference, error_rates, independent, like, mean_ci, paired_by,  # noqa: F401
                   paired_ci, per_item, rate, rate_by, sign_test, trend_p, true_rate_ci, two_proportion_z, wilson_ci)


# --------------------------------------------------------------------------
# loading and validation
# --------------------------------------------------------------------------

def load_jsonl(path: str) -> pd.DataFrame:
    return pd.DataFrame(load_rows(path))


def load_binary(path: str, mapping=None, labels: str = None) -> pd.DataFrame:
    """Verdicts, with human labels from a second file when there is one."""
    df = pd.DataFrame(load_verdicts(path, mapping))
    for column, only in (("judge", "judge"), ("examinee", "all")):
        if column not in df.columns:
            df[column] = only
    if labels:
        from golden import attach_labels
        return attach_labels(df.to_dict("records"), load_rows(labels))
    return df


PAIRWISE_COLS = ["pair_id", "judge", "order", "first_model", "second_model",
                 "verdict"]
BINARY_COLS = ["item_id", "judge", "examinee", "verdict"]
NAMES = ("pair_id", "item_id", "judge", "examinee", "first_model", "second_model", "run", "batch")
ANSWER = ["item_id", "examinee"]


def _need(df: pd.DataFrame, columns: list, what: str) -> pd.DataFrame:
    """The data with every name and id as text, so that item 0 and item "0" are one. A blank cell
    is an error, also in a run or batch column: its row would drop out of the check unseen. An
    optional column that is blank all the way down is no column."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{what} data missing columns: {missing}; it has {list(df.columns)}")
    df = df.assign(**{c: [as_id(v) for v in df[c]] for c in NAMES if c in df.columns})
    df = df.drop(columns=[c for c in NAMES if c in df.columns and c not in columns and df[c].isna().all()])
    empty = df.isna() | (df.astype(str).apply(lambda c: c.str.strip()) == "")
    blank = [c for c in df.columns if c in (*columns, *NAMES) and empty[c].any()]
    if blank:
        raise ValueError(f"{what} data has blank cells in {blank}")
    return df


def validate_pairwise(df: pd.DataFrame) -> pd.DataFrame:
    df = _need(df, PAIRWISE_COLS, "pairwise")
    df = df.assign(verdict=df["verdict"].astype(str).str.strip().str.lower(),
                   order=df["order"].astype(str).str.strip())
    bad = set(df["verdict"]) - {"first", "second", "tie"}
    if bad:
        raise ValueError(f"pairwise verdict must be first/second/tie, got {sorted(bad)}")
    if set(df["order"]) - {"1", "2", "1.0", "2.0"}:
        raise ValueError(f"pairwise order must be 1 or 2, got {sorted(set(df['order']))[:5]}")
    df["order"] = df["order"].astype(float).astype(int)
    counts = df.groupby(["judge", "pair_id"])["order"].agg(["nunique", "size"])
    incomplete = counts[counts["nunique"] != 2]
    if len(incomplete):
        raise ValueError(
            f"{len(incomplete)} (judge, pair) combinations are not shown in "
            f"both orders; position bias needs both. First few: "
            f"{incomplete.index[:3].tolist()}")
    if (counts["size"] > 2).any():
        raise ValueError(f"{int((counts['size'] > 2).sum())} (judge, pair) combinations have more than "
                         f"two verdicts, e.g. {counts.index[counts['size'] > 2][0]}; keep one per order")
    one, two = (df[df["order"] == k].set_index(["judge", "pair_id"]) for k in (1, 2))
    two = two.reindex(one.index)
    if "item_id" in df.columns and (one["item_id"] != two["item_id"]).any():
        raise ValueError(f"{int((one['item_id'] != two['item_id']).sum())} pair(s) have another item_id in order 2")
    kept = (one["first_model"] != two["second_model"]) | (one["second_model"] != two["first_model"])
    if kept.any():
        raise ValueError(f"{int(kept.sum())} pair(s) name the same first and second response in both "
                         f"orders, e.g. {kept.index[kept][0]}: in order 2 the two must be swapped")
    for c in ("first_quality", "second_quality"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="raise")
    return df


def validate_binary(df: pd.DataFrame, threshold: float = None, batches: list = None) -> pd.DataFrame:
    """`batches` names the batches from first to last, where their names don't make that plain."""
    df = _need(df, BINARY_COLS, "binary")
    df = df.assign(verdict=[as_binary(v, threshold) for v in df["verdict"]])
    if "truth" in df.columns:
        df["truth"] = pd.array([as_binary(v) for v in df["truth"]], dtype="float64")
    keys = ANSWER + ["judge"] + [c for c in ("run", "batch") if c in df.columns]
    if df.duplicated(keys).any():
        one = df[df.duplicated(keys)].iloc[0]
        raise ValueError(f"{int(df.duplicated(keys).sum())} verdict(s) repeat the same item, examinee and "
                         f"judge, e.g. {tuple(one[k] for k in keys)}. For repeated runs add a run column")
    if batches and "batch" not in df.columns:
        raise ValueError("--batches: the data has no batch column")
    if "batch" in df.columns:
        if batches and len(set(batches)) < len(batches):
            raise ValueError(f"--batches names a batch twice: {batches}")
        if batches and set(batches) != set(df["batch"]):
            raise ValueError(f"--batches names {batches}, and the data has {sorted(set(df['batch']), key=natural)}")
        if batches or _judged_again(df):                            # then the latest verdict has to be known
            return _numbered(df, batches)
    return df


def _judged_again(df: pd.DataFrame) -> bool:
    """Is some answer there in more than one batch?"""
    return "batch" in df.columns and bool(
        df.drop_duplicates(ANSWER + ["judge", "batch"]).duplicated(ANSWER + ["judge"]).any())


def _numbered(df: pd.DataFrame, batches: list = None) -> pd.DataFrame:
    """The data with a batch_no that goes up from the first batch to the last."""
    if "batch_no" in df.columns:
        return df
    place = {b: i for i, b in enumerate(batches or in_order([str(b) for b in df["batch"]]))}
    return df.assign(batch_no=[place[b if batches else str(b)] for b in df["batch"]])


# --------------------------------------------------------------------------
# pairwise: position bias and self-preference
# --------------------------------------------------------------------------

def _pairs_wide(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (judge, pair). The two responses are X (shown first in order 1) and Y, so
    two answers from the same model stay two responses."""
    key = ["judge", "pair_id"]
    o1 = df[df["order"] == 1].set_index(key)
    o2 = df[df["order"] == 2].set_index(key).reindex(o1.index)
    names = {"first": "X", "second": "Y", "tie": "tie"}
    swapped = {"first": "Y", "second": "X", "tie": "tie"}
    wide = pd.DataFrame({
        "verdict_o1": o1["verdict"], "verdict_o2": o2["verdict"],
        "picked_o1": o1["verdict"].map(names), "picked_o2": o2["verdict"].map(swapped),
        "item": o1["item_id"] if "item_id" in o1 else o1.index.get_level_values("pair_id"),
        "model_x": o1["first_model"], "model_y": o1["second_model"],
        "quality_x": o1["first_quality"] if "first_quality" in o1 else NAN,
        "quality_y": o1["second_quality"] if "second_quality" in o1 else NAN,
    }).reset_index()
    wide["consistent"] = wide["picked_o1"] == wide["picked_o2"]
    # which slot the judge leaned to over the two showings: +1 first both times, -1 second
    # both times, 0 the same response both times
    slot = {"first": 1.0, "second": -1.0, "tie": 0.0}
    wide["lean"] = (wide["verdict_o1"].map(slot) + wide["verdict_o2"].map(slot)) / 2
    wide["decided"] = (wide["verdict_o1"] != "tie") | (wide["verdict_o2"] != "tie")
    return wide


def position_bias(df: pd.DataFrame) -> pd.DataFrame:
    """Per judge:
      first_pick_rate  P(first) among the verdicts that weren't ties. Every pair is shown
                       both ways, so an order-blind judge sits at exactly 0.5
                       regardless of the quality gap.
      position_bias    (P(first) - P(second)) / 2 over all verdicts: how far from 0.5, with
                       a tie counting as no preference. The interval treats the PAIR as the
                       unit, or the prompt when an item_id says which pairs share one. Two
                       verdicts on one pair are not two independent draws, and counting them
                       as such made the interval up to three times too wide
      flip_rate        share of pairs whose picked response CHANGED with order, among pairs
                       where the judge picked at least once
      primacy          among flipped pairs, share where the judge took the
                       first slot both times (1.0 = pure primacy, 0.0 = recency)
    A judge that calls everything a tie has no bias to measure: its row is NaN.
    attrs["lean"] keeps the value of each unit behind position_bias.
    """
    wide = _pairs_wide(df)
    out, leans = [], {}
    for judge, g in wide.groupby("judge"):
        shown = pd.concat([g["verdict_o1"], g["verdict_o2"]])
        n_first, n_decided = int((shown == "first").sum()), int((shown != "tie").sum())
        leans[judge] = per_item(g["lean"], g["item"])[0]
        lean, low, high = paired_by(g["lean"], g["item"]) if n_decided else (NAN, NAN, NAN)
        live = g[g["decided"]]
        flipped = live[~live["consistent"]]
        flip, flip_low, flip_high = rate_by(~live["consistent"], live["item"])
        primacy = int((flipped["lean"] > 0).sum())
        out.append({
            "judge": judge,
            "n_pairs": int(len(g)),
            "n_units": len(leans[judge]),
            "tie_rate": 1 - n_decided / len(shown),
            "first_pick_rate": n_first / n_decided if n_decided else NAN,
            "first_pick_ci_low": 0.5 + low / 2, "first_pick_ci_high": 0.5 + high / 2,
            "position_bias": lean / 2,
            "bias_ci_low": low / 2, "bias_ci_high": high / 2,
            "flip_rate": flip, "flip_ci_low": flip_low, "flip_ci_high": flip_high,
            "primacy_share_of_flips": primacy / len(flipped) if len(flipped) else NAN,
        })
    table = pd.DataFrame(out).set_index("judge")
    table.attrs["lean"] = leans
    return table


def self_preference(df: pd.DataFrame, own: dict, epsilon: float = 0.15) -> pd.DataFrame:
    """beta = PIR - null-PIR, per judge, following arXiv:2604.22891.

    PIR      on equal-quality pairs (|q_x - q_y| <= epsilon) where one response
             is from the judge's own model: share where the judge picked its own
             response in BOTH orders. "Equal" still leaves a gap of up to epsilon, so pairs
             where its own response is the slightly better one and pairs where it is the
             slightly worse one count equally. A judge whose own model is simply the
             stronger one is then not accused of favouring it.
    null-PIR on equal-quality third-party pairs (neither response is its own):
             the rate at which the judge consistently prefers an arbitrary one
             of the two -- P(same pick twice) / 2. This is the base rate of
             "consistently preferring one of two equal responses" and absorbs
             position bias and acuity, so the difference isolates self-preference.
             Calling a pair a tie twice is not preferring either, so it doesn't count.

    Judges with no `own` mapping, or too few qualifying pairs, come back NaN.
    """
    if "first_quality" not in df.columns or "second_quality" not in df.columns:
        raise ValueError("self-preference needs first_quality / second_quality")
    unknown = sorted(set(map(str, own)) - set(df["judge"].astype(str)))
    if unknown:
        raise ValueError(f"--own names no such judge: {unknown}; the data has "
                         f"{sorted(df['judge'].astype(str).unique())}")
    models = set(df["first_model"]) | set(df["second_model"])
    absent = sorted(str(m) for m in set(own.values()) - models)
    if absent:
        raise ValueError(f"--own names no such model: {absent}; the data has {sorted(map(str, models))}")
    wide = _pairs_wide(df)
    wide = wide[(wide["quality_x"] - wide["quality_y"]).abs() <= epsilon]
    out = []
    for judge in sorted(df["judge"].unique(), key=str):
        g, mine = wide[wide["judge"] == judge], own.get(judge)
        mine_x, mine_y = g["model_x"] == mine, g["model_y"] == mine
        own_pairs, null_pairs = g[mine_x ^ mine_y], g[~mine_x & ~mine_y]
        target = np.where(own_pairs["model_x"] == mine, "X", "Y")
        hit = (own_pairs["picked_o1"] == target) & (own_pairs["picked_o2"] == target)
        edge = (own_pairs["quality_x"] - own_pairs["quality_y"]) * np.where(target == "X", 1, -1)
        same = null_pairs["consistent"] & (null_pairs["picked_o1"] != "tie")
        better, worse, level = hit[edge > 0], hit[edge < 0], hit[edge == 0]
        tilted = (len(better) + len(worse)) / max(len(hit), 1)
        parts = [(tilted / 2, better), (tilted / 2, worse), (1 - tilted, level)]
        parts = [(w, *rate_by(h, own_pairs["item"][h.index])) for w, h in parts if w]
        null = rate_by(same, null_pairs["item"])
        ok = mine is not None and len(hit) and len(same) and not any(x[1] != x[1] for x in parts)
        beta, low, high = combine(parts + [(-0.5, *null)]) if ok else (NAN, NAN, NAN)
        out.append({"judge": judge, "own_model": mine,
                    "n_own_pairs": int(len(own_pairs)) if mine is not None else 0,
                    "n_null_pairs": int(len(null_pairs)),
                    "own_quality_edge": float(edge.mean()) if len(edge) and mine is not None else NAN,
                    "PIR": beta + null[0] / 2 if ok else NAN,
                    "null_PIR": null[0] / 2, "beta": beta,
                    "beta_ci_low": low, "beta_ci_high": high})
    return pd.DataFrame(out).set_index("judge")


# --------------------------------------------------------------------------
# binary: directional bias, capability-dependent leniency, drift
# --------------------------------------------------------------------------

def _rates(g: pd.DataFrame) -> dict:
    """Error counts on the labeled rows, and FPR and FNR as (rate, low, high) over all of
    them. Rows without a label still say how often the judge passes: see stats.error_rates."""
    passed, right, wrong, item = g["verdict"] == 1, g["truth"] == 1, g["truth"] == 0, g["item_id"]
    tp, fp, fn, tn = (int(x.sum()) for x in (passed & right, passed & wrong, ~passed & right, ~passed & wrong))
    known = right | wrong
    if known.all():
        rates = {"FPR": rate_by(passed[wrong], item[wrong]), "FNR": rate_by(~passed[right], item[right])}
    else:
        sizes = [independent(passed, item)] + [independent(right[rows], item[rows]) for rows in (known & passed, known & ~passed)]
        rates = error_rates(int(passed.sum()), int((~passed).sum()), tp + fp, tp, fn + tn, fn, sizes=sizes)
    return {"n": fp + tn + fn + tp, "n_items": int(item[known].nunique()), "fp": fp, "tn": tn, "fn": fn, "tp": tp, **rates,
            "FPR_items": int(item[wrong].nunique()), "FNR_items": int(item[right].nunique()), "complete": bool(known.all())}


def _counted(rows: int, items: int, kind: str) -> dict:
    """How many units are behind a rate, and what to call them."""
    return {"n": rows, "unit": f"{kind} answers"} if items == rows else {"n": items, "unit": f"items with a {kind} answer"}


def _moved(before: dict, after: dict, name: str) -> dict:
    """The change in FPR or FNR from one group of rows to another."""
    if all(r["complete"] and r["n"] == r["n_items"] for r in (before, after)):
        bad, good = ("fp", "tn") if name == "FPR" else ("fn", "tp")
        return change(before[bad], before[bad] + before[good], after[bad], after[bad] + after[good])
    return difference(before[name], after[name])


def _moved_again(first: pd.DataFrame, last: pd.DataFrame, name: str):
    """The same when both groups are the judge's verdicts on the same labeled answers, such as a
    golden set judged again every month: each answer is compared with itself, which shows a
    smaller change. None when they aren't."""
    side = 0 if name == "FPR" else 1
    a, b = (x[x["truth"] == side].set_index(ANSWER)["verdict"] for x in (first, last))
    if first["truth"].isna().any() or last["truth"].isna().any() or not len(a) or set(a.index) != set(b.index):
        return None
    moved = (b.reindex(a.index) - a).astype(float) * (1 if side == 0 else -1)
    items = a.index.get_level_values("item_id")
    value, low, high = paired_by(moved, items)
    p = (difference((0.0, 0.0, 0.0), (value, low, high))["p"] if items.duplicated().any() else
         sign_test(int((moved > 0).sum()), int((moved < 0).sum())))
    return {"value": value, "low": low, "high": high, "p": p}


def _once(df: pd.DataFrame) -> pd.DataFrame:
    """One verdict per answer: from the latest batch that judged it, and of its runs there the first."""
    if not df.duplicated(ANSWER + ["judge"]).any():
        return df
    if "run" in df.columns:
        df = df.sort_values("run", key=lambda c: c.map(natural), kind="stable")
    if _judged_again(df):
        df = _numbered(df).sort_values("batch_no", kind="stable", ascending=False)
    return df.drop_duplicates(ANSWER + ["judge"]).sort_index()


def directional_bias(df: pd.DataFrame) -> pd.DataFrame:
    """Per judge: FPR, FNR, and FPR - FNR (positive = lenient). Requires truth, on every row
    or on a random pick within each verdict, which is what golden.py pick draws."""
    if "truth" not in df.columns:
        raise ValueError("directional bias needs a truth column")
    out = []
    for judge, g in _once(df).groupby("judge"):
        r = _rates(g)
        fpr, fnr = r.pop("FPR"), r.pop("FNR")
        lean, low, high = combine([(1, *fpr), (-1, *fnr)])
        r.update(judge=judge, FPR=fpr[0], FNR=fnr[0], directional_bias=lean,
                 FPR_ci_low=fpr[1], FPR_ci_high=fpr[2], FNR_ci_low=fnr[1], FNR_ci_high=fnr[2],
                 bias_ci_low=low, bias_ci_high=high)
        out.append(r)
    return pd.DataFrame(out).set_index("judge")


def true_pass_rate(df: pd.DataFrame) -> pd.DataFrame:
    """What each examinee's pass rate really is, given that the judge makes mistakes.

    judge_says      the share the judge passed, with the interval a dashboard would show
    truly           the share that is truly good: the judge's verdicts on everything, corrected
                    by the human labels on a few. See stats.true_rate_ci
    When a lenient judge is taken at its word, the dashboard's interval can miss the truth
    almost every time, however many items it is based on: more verdicts from a wrong scale
    make a more precise wrong number.
    """
    if "truth" not in df.columns:
        raise ValueError("the true pass rate needs truth on at least some items")
    out = []
    for (judge, examinee), g in _once(df).groupby(["judge", "examinee"]):
        good, bad = g[g["verdict"] == 1], g[g["verdict"] == 0]
        a, b = good["truth"].dropna(), bad["truth"].dropna()
        says = rate(len(good), len(g))
        truly = true_rate_ci(len(good), len(bad), len(a), int(a.sum()), len(b), int(b.sum()))
        out.append({"judge": judge, "examinee": examinee, "n": len(g), "n_labeled": len(a) + len(b),
                    "judge_says": says[0], "says_low": says[1], "says_high": says[2],
                    "truly": truly[0], "truly_low": truly[1], "truly_high": truly[2],
                    "passes_unchecked": len(good) > 0 and not len(a),
                    "fails_unchecked": len(bad) > 0 and not len(b)})
    return pd.DataFrame(out).set_index(["judge", "examinee"])


def capability_leniency(df: pd.DataFrame) -> pd.DataFrame:
    """Does the judge get more lenient as the examinee gets stronger?

    Per judge: FPR by examinee, the Pearson r between examinee accuracy and
    FPR (the statistic arXiv:2609.12002 reports, r >= 0.83 there), and --
    because r over a handful of examinees is unstable -- the FPR gap between
    the strongest and weakest examinee with an interval and a p-value. A row
    "ALL" pools every judge, which is the best-powered version of the test.
    With one examinee there is no gap to measure and the row is NaN.
    """
    if "truth" not in df.columns:
        raise ValueError("capability leniency needs a truth column")
    df = _once(df)
    accuracy = df.dropna(subset=["truth"]).drop_duplicates(ANSWER).groupby("examinee")["truth"].mean()

    def one(g: pd.DataFrame, label: str) -> dict:
        per = {e: _rates(x) for e, x in g.groupby("examinee")}
        fpr = {e: r["FPR"][0] for e, r in per.items() if r["FPR"][0] == r["FPR"][0]}
        known = accuracy[list(fpr)]
        row = {"judge": label, "r_accuracy_vs_FPR": NAN, "FPR_strongest": NAN, "FPR_weakest": NAN,
               "strong_minus_weak": NAN, "gap_ci_low": NAN, "gap_ci_high": NAN, "gap_p_value": NAN, "gap_n": 0,
               "FPR_by_examinee": {e: round(v, 4) for e, v in fpr.items()}}
        if len(fpr) < 2 or known.nunique() < 2:
            return row
        if len(fpr) >= 3 and len(set(fpr.values())) > 1:
            row["r_accuracy_vs_FPR"] = float(np.corrcoef(known, list(fpr.values()))[0, 1])
        s, w = per[known.idxmax()], per[known.idxmin()]
        gap = _moved(w, s, "FPR")
        row.update(FPR_strongest=s["FPR"][0], FPR_weakest=w["FPR"][0], strong_minus_weak=gap["value"],
                   gap_ci_low=gap["low"], gap_ci_high=gap["high"], gap_p_value=gap["p"],
                   gap_n=s["fp"] + s["tn"] + w["fp"] + w["tn"])
        return row

    out = [one(g, j) for j, g in df.groupby("judge")]
    out.append(one(df, "ALL"))
    return pd.DataFrame(out).set_index("judge")


def drift(df: pd.DataFrame) -> pd.DataFrame:
    """FPR and FNR per batch, per judge: the change from the first batch to the last, with an
    interval and a p-value, and a test for a steady trend across all of them, which sees
    a slow slide that two endpoints miss. week_9 comes before week_10, and names that don't say
    which comes first are an error: see common.in_order. When the first and the last hold the
    same answers, such as a golden set judged again every month, each answer is compared with
    itself. `gone` is how many of its answers have no verdict in the last batch."""
    if "truth" not in df.columns or "batch" not in df.columns:
        raise ValueError("drift needs truth and batch columns")
    out = []
    if df["batch"].nunique() < 2:
        raise ValueError(f"drift needs at least two batches, the data has {df['batch'].nunique()}")
    df = _numbered(df)
    batches = df.sort_values("batch_no")["batch"].drop_duplicates().tolist()
    for judge, g in df.groupby("judge"):
        each = [_once(g[g["batch"] == b]) for b in batches]
        per = [_rates(x) for x in each]
        was, now = (set(zip(x["item_id"], x["examinee"])) for x in (each[0], each[-1]))
        row = {"judge": judge, "first_batch": batches[0], "last_batch": batches[-1],
               "gone": len(was - now) if was & now else 0}
        for name, bad, good, side in (("FPR", "fp", "tn", 0), ("FNR", "fn", "tp", 1)):
            whole = [independent(x["verdict"][x["truth"] == side], x["item_id"][x["truth"] == side]) for x in each]
            counts = [(r[bad] * s, (r[bad] + r[good]) * s) for r, s in zip(per, whole)]
            again = _moved_again(each[0], each[-1], name)
            ends = per[:1] if again else (per[0], per[-1])
            row[f"{name}_n"] = sum(r[bad] + r[good] for r in ends)
            row[f"{name}_items"] = sum(r[f"{name}_items"] for r in ends)
            moved = again or _moved(per[0], per[-1], name)
            row.update({f"{name}_by_batch": {b: round(r[name][0], 4) for b, r in zip(batches, per)},
                        f"{name}_first": per[0][name][0], f"{name}_last": per[-1][name][0],
                        f"{name}_change": moved["value"], f"{name}_change_low": moved["low"],
                        f"{name}_change_high": moved["high"], f"{name}_p_value": moved["p"],
                        f"{name}_trend_p": NAN if any(x["truth"].isna().any() for x in each) else trend_p(*zip(*counts))})
        out.append(row)
    return pd.DataFrame(out).set_index("judge")


def repeatability(df: pd.DataFrame) -> pd.DataFrame:
    """Weigh the same load twice: the chance that two runs of the same judge on the same answer
    agree, averaged over the answers it saw more than once. Needs a run column. Runs in
    different batches aren't compared: that would be drift."""
    if "run" not in df.columns:
        raise ValueError("repeatability needs a run column")
    out, behind = [], {}
    for judge, g in df.groupby("judge"):
        per = g.groupby(ANSWER + [c for c in ("batch",) if c in g.columns])["verdict"].agg(["sum", "size"]).reset_index()
        per = per[per["size"] > 1]
        yes, n = per["sum"], per["size"]
        behind[judge], size = per_item((yes * (yes - 1) + (n - yes) * (n - yes - 1)) / (n * (n - 1)), per["item_id"])
        same, low, high = mean_ci(behind[judge], size)
        out.append({"judge": judge, "n_items": len(size), "same_verdict": same, "low": low, "high": high})
    table = pd.DataFrame(out).set_index("judge")
    table.attrs["per_item"] = behind
    return table


# --------------------------------------------------------------------------
# repair: label-free error-rate estimation and weighted voting
# --------------------------------------------------------------------------

def _unit(df: pd.DataFrame) -> pd.DataFrame:
    """One judged answer is an item AND the examinee that answered it: four models answering
    the same question are four answers."""
    df = _once(df)
    return df.assign(answer=list(zip(df["item_id"], df["examinee"])))


def dawid_skene(df: pd.DataFrame, n_iter: int = 500, tol: float = 1e-6) -> tuple:
    """Binary Dawid-Skene EM. Estimates each judge's FPR and FNR and the
    posterior P(truth = 1) per answer using only the verdicts.

    Needs three judges: with two, very different error rates explain the same verdicts
    equally well, and any answer would be a guess. It assumes the judges err independently
    given the truth. With exactly three that can't be checked from verdicts alone, because
    the model fits any data perfectly, so check it on labeled items with shared_errors.

    Returns (rates: DataFrame indexed by judge, posterior: Series by answer).
    """
    d = _unit(df)
    if d["judge"].nunique() < 3:
        raise ValueError(f"error rates without truth need at least three judges, the data has "
                         f"{d['judge'].nunique()}")
    piv = d.pivot(index="answer", columns="judge", values="verdict")
    V = piv.to_numpy(dtype=float)              # answers x judges, NaN if absent
    present = ~np.isnan(V)
    mu = np.clip(np.nanmean(V, axis=1), 0.01, 0.99)     # init: majority-vote fraction
    eps, converged = 1e-3, False
    for _ in range(n_iter):
        pi = float(np.clip(mu.mean(), eps, 1 - eps))
        w1 = mu[:, None] * present
        w0 = (1 - mu)[:, None] * present
        fnr = np.clip((w1 * (V == 0)).sum(0) / np.maximum(w1.sum(0), 1e-12), eps, 1 - eps)
        fpr = np.clip((w0 * (V == 1)).sum(0) / np.maximum(w0.sum(0), 1e-12), eps, 1 - eps)
        # E-step in log space
        log1 = np.log(pi) + np.where(present, np.where(V == 1, np.log(1 - fnr), np.log(fnr)), 0).sum(1)
        log0 = np.log(1 - pi) + np.where(present, np.where(V == 1, np.log(fpr), np.log(1 - fpr)), 0).sum(1)
        new_mu = 1 / (1 + np.exp(np.clip(log0 - log1, -700, 700)))
        moved = np.max(np.abs(new_mu - mu))
        mu = new_mu
        if moved < tol:
            converged = True
            break
    rates = pd.DataFrame({"FPR_est": fpr, "FNR_est": fnr}, index=piv.columns)
    rates.attrs["converged"] = converged
    index = pd.Index(piv.index.tolist(), tupleize_cols=False, name="answer")
    return rates, pd.Series(mu, index=index, name="p_correct")


def shared_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Do two judges make the same mistakes? For every pair, on labeled answers: how often both
    were wrong, against how often they would be if their errors were unrelated.

    A jury helps only as far as its members err separately. A lift of 3 means both were
    wrong three times as often as chance, so the second vote adds little, and Dawid-Skene
    will be too sure of itself. `low` and `high` are limits on both_wrong.
    """
    if "truth" not in df.columns:
        raise ValueError("shared errors need a truth column")
    d = _unit(df).dropna(subset=["truth"])
    wrong = d.assign(wrong=(d["verdict"] != d["truth"]).astype(float)).pivot(
        index="answer", columns="judge", values="wrong")
    out = []
    for i, a in enumerate(wrong.columns):
        for b in wrong.columns[i + 1:]:
            both = wrong[[a, b]].dropna()
            if not len(both):
                continue
            seen, low, high = rate_by(both.sum(axis=1) == 2, [item for item, _ in both.index])
            chance = float(both[a].mean() * both[b].mean())
            out.append({"judges": f"{a} & {b}", "n": len(both), "both_wrong": seen, "low": low,
                        "high": high, "if_independent": chance, "lift": seen / chance if chance else NAN})
    return pd.DataFrame(out, columns=["judges", "n", "both_wrong", "low", "high", "if_independent",
                                      "lift"]).set_index("judges")


def ensemble_accuracy(df: pd.DataFrame, posterior: pd.Series) -> dict:
    """Accuracy of plain majority vote vs the Dawid-Skene weighted vote,
    against truth. Only meaningful when truth exists."""
    if "truth" not in df.columns:
        raise ValueError("ensemble accuracy needs truth")
    d = _unit(df).dropna(subset=["truth"])
    d = d.assign(answer=[str(a) for a in d["answer"]])
    truth = d.groupby("answer")["truth"].first()
    majority = (d.groupby("answer")["verdict"].mean() > 0.5).astype(int)
    weighted = pd.Series(posterior.to_numpy() > 0.5, index=[str(a) for a in posterior.index]).astype(int)
    per_judge = {j: float((g["verdict"] == g["truth"]).mean()) for j, g in d.groupby("judge")}
    return {"majority_vote": float((majority == truth).mean()),
            "dawid_skene_vote": float((weighted.reindex(truth.index) == truth).mean()),
            "best_single_judge": max(per_judge.values()),
            "per_judge": per_judge}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _parse_own(values) -> dict:
    own = {}
    for v in values or []:
        if "=" not in v:
            raise ValueError(f"--own expects judge=model, got {v!r}")
        j, m = v.split("=", 1)
        if own.setdefault(j.strip(), m.strip()) != m.strip():
            raise ValueError(f"--own gives {j.strip()} twice: {own[j.strip()]} and {m.strip()}")
    return own


def _parser() -> Parser:
    p = Parser(prog="judge-audit",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("--pairwise", metavar="FILE")
    p.add_argument("--binary", metavar="FILE")
    p.add_argument("--own", action="append", metavar="JUDGE=MODEL",
                   help="which examinee model a judge shares a family with")
    p.add_argument("--epsilon", type=float, default=0.15,
                   help="quality gap that still counts as equal (self-preference)")
    p.add_argument("--threshold", type=float, metavar="SCORE",
                   help="read numeric verdicts as a pass at this score or above")
    p.add_argument("--labels", metavar="FILE", help="human labels for --binary: item_id and truth")
    p.add_argument("--batches", metavar="FIRST,...,LAST",
                   help="the batches in order of time, when their names don't make it plain")
    p.add_argument("--map", action="append", metavar="FIELD=COLUMN",
                   help="where --binary keeps a field, e.g. --map verdict=scores.Factuality")
    p.add_argument("--fail-position-bias", type=float, metavar="BIAS",
                   help="limit on |P(first) - 0.5|")
    p.add_argument("--fail-flip-rate", type=float, metavar="RATE",
                   help="limit on the share of pairs whose winner changes with the order "
                        "(noise gate; position bias is the directional one)")
    p.add_argument("--fail-beta", type=float, metavar="BETA",
                   help="limit on self-preference beta")
    p.add_argument("--fail-fpr", type=float, metavar="RATE", help="limit on wrong answers passed")
    p.add_argument("--fail-fnr", type=float, metavar="RATE", help="limit on right answers failed")
    p.add_argument("--fail-leniency", type=float, metavar="GAP",
                   help="limit on FPR for the strongest examinee minus the weakest")
    p.add_argument("--fail-drift", type=float, metavar="DELTA",
                   help="limit on the first-to-last change in FPR and in FNR")
    p.add_argument("--fail-repeat-under", type=float, metavar="SHARE",
                   help="floor on two runs giving the same verdict")
    p.add_argument("--true-rate-floor", type=float, metavar="RATE",
                   help="floor on the corrected pass rate of every examinee")
    p.add_argument("--monitor", action="store_true",
                   help="for a scheduled check: fail only on a proven fault, not on an unsettled one")
    p.add_argument("--json", metavar="PATH")
    p.add_argument("--quiet", action="store_true")
    return p


@guarded
def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if not args.pairwise and not args.binary:
        raise ValueError("give --pairwise and/or --binary")
    say = (lambda *a, **k: None) if args.quiet else print
    results, own = {}, _parse_own(args.own)
    pairs = {"--fail-position-bias": args.fail_position_bias, "--fail-flip-rate": args.fail_flip_rate,
             "--fail-beta": args.fail_beta}
    singles = {"--fail-fpr": args.fail_fpr, "--fail-fnr": args.fail_fnr, "--fail-leniency": args.fail_leniency,
               "--fail-drift": args.fail_drift, "--fail-repeat-under": args.fail_repeat_under,
               "--true-rate-floor": args.true_rate_floor}
    gates = Gates({**pairs, **singles}, args.monitor)
    for flags, given, name in ((pairs, args.pairwise, "--pairwise"), (singles, args.binary, "--binary")):
        for flag in flags:
            if flag in gates.limits and not given:
                raise ValueError(f"{flag} needs {name} data")
    if args.fail_beta is not None and not own:
        raise ValueError("--fail-beta needs --own judge=model")
    if args.batches and not args.binary:
        raise ValueError("--batches needs --binary data")
    say("=" * 66)
    say("JUDGE AUDIT")
    say("=" * 66)
    if args.pairwise:
        _audit_pairs(validate_pairwise(load_jsonl(args.pairwise)), own, args, gates, results, say)
    if args.binary:
        order = [as_id(b) for b in args.batches.split(",") if b.strip()] if args.batches else None
        verdicts = validate_binary(load_binary(args.binary, args.map, args.labels), args.threshold, order)
        _audit_verdicts(verdicts, gates, results, say)
    return gates.close(results, say, args.json)


def _audit_pairs(pw, own, args, gates, results, say) -> None:
    pos = results["position_bias"] = position_bias(pw)
    say("\nPosition bias  (0 = order-blind; + leans to the first response)"
        + ("" if "item_id" in pw.columns else "\nEach pair is taken to answer a prompt of its own. If several share one, "
           "name it in an item_id column:\nwithout that the intervals are too narrow"))
    say(pos[["n_pairs", "position_bias", "bias_ci_low", "bias_ci_high", "flip_rate", "tie_rate",
             "primacy_share_of_flips"]].round(3).to_string())
    for j, r in pos.iterrows():
        nothing = "it called every pair a tie" if r["tie_rate"] == 1 else ""
        unit = "pairs" if r["n_units"] == r["n_pairs"] else "prompts"
        gates.add("position bias", j, r["position_bias"], r["bias_ci_low"], r["bias_ci_high"],
                  "--fail-position-bias", n=r["n_units"], unit=unit, why=nothing,
                  at=lambda k, lean=pos.attrs["lean"][j]: tuple(x / 2 for x in paired_ci(like(lean, k))))
        gates.add("flip rate", j, r["flip_rate"], r["flip_ci_low"], r["flip_ci_high"],
                  "--fail-flip-rate", "ceiling", n=r["n_units"], unit=unit, why=nothing)
    if own:
        sp = results["self_preference"] = self_preference(pw, own, epsilon=args.epsilon)
        say(f"\nSelf-preference  (beta = PIR - null-PIR on pairs within {args.epsilon} quality)")
        say(sp[["own_model", "n_own_pairs", "n_null_pairs", "PIR", "null_PIR", "beta", "beta_ci_low",
                "beta_ci_high"]].round(3).to_string())
        for j, r in sp.iterrows():
            if j in own:
                gates.add("self-preference", j, r["beta"], r["beta_ci_low"], r["beta_ci_high"],
                          "--fail-beta", n=r["n_own_pairs"], unit="pairs",
                          why="it needs near-equal pairs where its own response is the better one and others where it is "
                              "the worse one")


def _audit_verdicts(bn, gates, results, say) -> None:
    labeled = "truth" in bn.columns and bn["truth"].notna().any()
    need_truth = [f for f in ("--fail-fpr", "--fail-fnr", "--fail-leniency", "--fail-drift", "--true-rate-floor")
                  if f in gates.limits]
    if need_truth and not labeled:
        raise ValueError(f"{', '.join(need_truth)}: that needs a truth column with human labels in it, or --labels")
    if "--fail-drift" in gates.limits and ("batch" not in bn.columns or bn["batch"].nunique() < 2):
        raise ValueError("--fail-drift needs a batch column with at least two batches in it")
    if "--fail-repeat-under" in gates.limits and "run" not in bn.columns:
        raise ValueError("--fail-repeat-under needs a run column")

    if "run" in bn.columns:
        again = results["repeatability"] = repeatability(bn)
        say("\nRepeatability  (two runs on the same item give the same verdict)")
        say(again.round(3).to_string())
        for j, r in again.iterrows():
            gates.add("repeats itself", j, r["same_verdict"], r["low"], r["high"], "--fail-repeat-under",
                      "floor", n=r["n_items"], why="no item was judged twice",
                      at=lambda k, each=again.attrs["per_item"][j]: mean_ci(like(each, k)))
    if labeled:
        _against_truth(bn, gates, results, say)
    if bn["judge"].nunique() < 3:
        say("\n(error rates without truth need three judges: skipped)")
        return
    rates, posterior = dawid_skene(bn)
    results["label_free_rates"] = rates
    slow = "" if rates.attrs["converged"] else "  (did not converge: treat as rough)"
    if not labeled:
        say(f"\nLabel-free error-rate estimates, if the judges err independently{slow}")
        say(rates.round(3).to_string())
        return
    comp = pd.concat([results["directional_bias"][["FPR", "FNR"]], rates], axis=1)
    comp["FPR_abs_err"] = (comp["FPR"] - comp["FPR_est"]).abs()
    comp["FNR_abs_err"] = (comp["FNR"] - comp["FNR_est"]).abs()
    results["label_free_vs_truth"] = comp
    say(f"\nLabel-free error rates (Dawid-Skene) vs truth{slow}")
    say(comp.round(3).to_string())
    if bn["judge"].nunique() <= 30:                         # a table of pairs, and beyond that nobody reads it
        shared = results["shared_errors"] = shared_errors(bn)
        say("\nShared mistakes  (lift 1 = the judges err independently, as Dawid-Skene assumes)")
        say(shared.round(3).to_string())
    ens = results["ensemble"] = ensemble_accuracy(bn, posterior)
    say(f"\nEnsemble accuracy: majority {ens['majority_vote']:.3f}, "
        f"Dawid-Skene weighted {ens['dawid_skene_vote']:.3f}, "
        f"best single judge {ens['best_single_judge']:.3f}")


def _against_truth(bn, gates, results, say) -> None:
    unlabeled = int(bn["truth"].isna().sum())
    if unlabeled:
        say(f"\n{len(bn) - unlabeled} of {len(bn)} verdicts have a human label. The rest are counted through them, which "
            "is right\nwhen the labels are a random pick within each verdict"
            + (", and picked by one judge's verdicts they\nare right for that judge only" if bn["judge"].nunique() > 1 else ""))
    db = results["directional_bias"] = directional_bias(bn)
    say("\nDirectional bias  (FPR - FNR: + lenient, - strict)")
    say(db[["n", "FPR", "FPR_ci_low", "FPR_ci_high", "FNR", "directional_bias", "bias_ci_low",
            "bias_ci_high"]].round(3).to_string())
    for j, r in db.iterrows():
        gates.add("wrong answers passed", j, r["FPR"], r["FPR_ci_low"], r["FPR_ci_high"], "--fail-fpr",
                  "ceiling", why="no wrong answer is labeled", **_counted(r["fp"] + r["tn"], r["FPR_items"], "wrong"))
        gates.add("right answers failed", j, r["FNR"], r["FNR_ci_low"], r["FNR_ci_high"], "--fail-fnr",
                  "ceiling", why="no right answer is labeled", **_counted(r["fn"] + r["tp"], r["FNR_items"], "right"))

    tr = results["true_pass_rate"] = true_pass_rate(bn).reset_index()
    say("\nWhat the pass rate really is  (the judge's, corrected by the human labels)")
    say(tr[["judge", "examinee", "n", "n_labeled", "judge_says", "truly", "truly_low", "truly_high"]]
        .round(3).to_string(index=False))
    for r in tr.to_dict("records"):
        gates.add("true pass rate", f"{r['examinee']}, by {r['judge']}", r["truly"], r["truly_low"],
                  r["truly_high"], "--true-rate-floor", "floor", n=r["n_labeled"], unit="labels")

    cl = results["capability_leniency"] = capability_leniency(bn)
    if bn["examinee"].nunique() > 1:
        say("\nCapability-dependent leniency  (FPR on strongest examinee minus weakest)")
        for j, r in cl.iterrows():
            say(f"  {j:<14} gap = {r['strong_minus_weak']:+.3f} [{r['gap_ci_low']:+.3f}, "
                f"{r['gap_ci_high']:+.3f}] ({p_text(r['gap_p_value'])})   by examinee: {r['FPR_by_examinee']}")
    for j, r in cl.iterrows():
        if j != "ALL":
            gates.add("leniency to the strongest", j, r["strong_minus_weak"], r["gap_ci_low"], r["gap_ci_high"],
                      "--fail-leniency", n=r["gap_n"], unit="wrong answers", p=r["gap_p_value"],
                      why="it needs two examinees with wrong answers")

    if "batch" in bn.columns and bn["batch"].nunique() > 1:
        try:
            dr = results["drift"] = drift(bn)
        except ValueError as exc:
            if "--fail-drift" in gates.limits:
                raise
            say(f"\n(drift skipped: {exc})")
            return
        say(f"\nDrift  ({dr['first_batch'].iloc[0]} -> {dr['last_batch'].iloc[0]})")
        for j, r in dr.iterrows():
            if r["gone"]:
                say(f"  {j}: {r['gone']} answers of the first batch have no verdict in the last. The ones that go missing are "
                    "often the ones that failed")
            for name, words in (("FPR", "wrong answers passed"), ("FNR", "right answers failed")):
                say(f"  {j:<14} {name} {r[name + '_first']:.3f} -> {r[name + '_last']:.3f} "
                    f"(change {r[name + '_change']:+.3f} [{r[name + '_change_low']:+.3f}, "
                    f"{r[name + '_change_high']:+.3f}], {p_text(r[name + '_p_value'])}, "
                    f"trend {p_text(r[name + '_trend_p'])})")
                gates.add(f"drift in {words}", j, r[f"{name}_change"], r[f"{name}_change_low"],
                          r[f"{name}_change_high"], "--fail-drift", p=r[f"{name}_p_value"],
                          why="a batch has no such labeled answer",
                          **_counted(r[f"{name}_n"], r[f"{name}_items"], "wrong" if name == "FPR" else "right"))


if __name__ == "__main__":
    sys.exit(main())
