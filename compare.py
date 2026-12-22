"""Is the new one better, or is the gain inside the noise?

For a model swap, a prompt change or a new judge: the same items, scored under the old setup
and the new one. Two dashboards side by side treat the runs as strangers and throw away most
of the evidence. Matching them item by item cancels how hard each item is.

  change          new minus old, with a 95% interval on the paired differences
  wins, losses    how many items moved each way, with an exact test (McNemar's, for pass/fail)
  --margin M      is the new one no worse than the old by more than M? "No significant
                  difference" doesn't answer that: a small sample finds no difference in
                  anything
  --by COLUMN     the same for each category, with intervals widened for the number of
                  categories. A gain overall can hide a loss in the one that matters

An item scored several times counts once, at its mean. An item missing from one side is an
error, and so is a run without a score, or an item that ran less often than the rest: the ones
that go missing are often the timeouts and the crashes. --missing fail counts those of the new
side as failures; --missing drop leaves them out. What the old side lacks is left out either way: a
test added since, or an outage during the old run, would otherwise look like a gain. --fail-under
is about everything the new side ran, compared or not.

Reads what adapters.py reads: Promptfoo, pytest, Braintrust and LangSmith exports, or a
plain table with an id and a score per row. Nothing here calls a model.

    python compare.py --old old.csv --new new.csv --margin 0.02 --by category
Exit 0 if every gated reading is verified; 1 if any isn't; 2 if a check could not run.
"""

import statistics
import sys

import pandas as pd

from adapters import load_results, parse_map
from common import Gates, Parser, guarded, p_text
from stats import NAN, Z_95, like, mean_ci, paired_ci, sign_test


class Nothing(ValueError):
    """There is nothing to compare."""


def item_scores(rows: list, what: str, missing: str = "error") -> pd.DataFrame:
    """One row per item: its mean score, and the first value of every other column. `missing`
    says what becomes of a row without a score; attrs["unscored"] says how many there were."""
    blank = [r for r in rows if r["score"] is None]
    if len(blank) == len(rows):
        raise Nothing(f"{what}: no row has a score")
    if blank and missing == "error":
        why = blank[0].get("why_no_score")
        raise ValueError(f"{what}: {len(blank)} result(s) have no score, e.g. {blank[0]['item_id']!r}"
                         f"{f' ({why})' if why else ''}. Say what to do with them: --missing fail or --missing drop")
    df = pd.DataFrame([r if r["score"] is not None else {**r, "score": 0.0} for r in rows
                       if r["score"] is not None or missing == "fail"])
    if not df["score"].between(0, 1).all():
        worst = df.loc[~df["score"].between(0, 1), "score"].iloc[0]
        raise ValueError(f"{what}: scores must lie between 0 and 1, got {worst:g}; divide by the top of the scale")
    first, each = df.drop(columns="score").groupby("item_id", sort=False).first(), df.groupby("item_id")["score"]
    out = first.assign(score=each.mean(), runs=each.size(), each=each.agg(list))
    out.attrs["unscored"] = len(blank)
    return out


def pair_up(old: pd.DataFrame, new: pd.DataFrame, missing: str = "error") -> tuple:
    """(paired scores, {what was missing: how many items}). An item that one side lacks, or ran less
    often than its other items, is an error until `missing` says how to count it. Of the few that the
    new side ran more often than the rest, such as failures tried again, the first runs count."""
    joined = pd.DataFrame({"old": old["score"], "new": new["score"]})
    gone, added = joined["new"].isna(), joined["old"].isna()
    if (gone | added).all():
        raise Nothing(f"no item is on both sides, e.g. {old.index[0]!r} against {new.index[0]!r}. Say what "
                      "identifies an item with --map item_id=COLUMN")
    if (gone | added).any() and missing == "error":
        raise ValueError(f"{int((gone | added).sum())} item(s) are missing from one side, e.g. {joined.index[gone | added][0]!r}. "
                         "Say what to do with them: --missing fail or --missing drop")
    both = joined.index[~gone & ~added]
    ran_old, ran_new = old["runs"][both], new["runs"][both]
    full = ran_old.clip(lower=ran_old.mode().max())             # an input that is there twice has twice the runs
    times = (ran_new / full).sort_values(ascending=False)       # how often the new side ran an item for each run it had before
    rule = times.mode().min() if missing == "drop" else times.iloc[len(times) // 10]       # the usual, or what a tenth reach
    due = (full * rule).round().clip(lower=1).astype(int)
    if (ran_new / ran_old).nunique() == 1:                      # the same tests on both sides, however often each is there
        full, due = ran_old, ran_new
    short, extra = {"old": ran_old < full, "new": ran_new < due}, ran_new > due
    if missing == "error" and (short["old"] | short["new"]).any():
        side = "new" if short["new"].any() else "old"
        one = short[side].idxmax()
        raise ValueError(f"the {side} side ran {int(short[side].sum())} of {len(both)} items less often than the rest, e.g. "
                         f"{one!r}: {(ran_new if side == 'new' else ran_old)[one]} time(s), where {(due if side == 'new' else full)[one]} "
                         "were due. Say what to do with them: --missing fail or --missing drop")
    joined.loc[both, "new"] = [sum(x[:n]) / (n if missing == "fail" else min(n, len(x))) for x, n in zip(new["each"][both], due)]
    if missing == "fail":
        joined = joined[~added].fillna(0.0)
    lacking = {"items_only_old": int(gone.sum()), "items_only_new": int(added.sum()),
               "items_short_of_runs": {side: int(x.sum()) for side, x in short.items()}, "items_with_extra_runs": int(extra.sum())}
    return joined.dropna(), lacking


def match(sides: list, files: list, missing: str) -> tuple:
    """(old items, new items, paired scores, what was missing) from the rows of the two files."""
    old = item_scores(sides[0], files[0], "drop" if missing == "fail" else missing)
    new = item_scores(sides[1], files[1], missing)
    return (old, new, *pair_up(old, new, missing))


def categories(sides: list, files: list, column: str, missing: str) -> dict:
    """{category: its paired scores, or None if no item of it has a score on both sides}. Matched
    within each category, because one input can be a test in two of them."""
    blank = sum(r.get(column) is None for rows in sides for r in rows)
    if blank:
        raise ValueError(f"--by {column}: {blank} row(s) have no value for it")
    was, now = {}, {}
    for held, rows in zip((was, now), sides):
        for r in rows:
            held.setdefault(r["item_id"], set()).add(str(r[column]))
    moved = [i for i in was.keys() & now.keys() if was[i] - now[i] and now[i] - was[i]]
    if moved:                                               # it would be missing from one and new in the other
        one = min(moved, key=str)
        raise ValueError(f"--by {column}: {len(moved)} item(s) changed it from the old side to the new, e.g. {one!r}: "
                         f"{', '.join(sorted(was[one]))} and then {', '.join(sorted(now[one]))}. Give both files the same")
    out = {}
    for name in sorted({str(r[column]) for rows in sides for r in rows}):
        try:
            out[name] = match([[r for r in rows if str(r[column]) == name] for rows in sides], files, missing)[2]
        except Nothing:
            out[name] = None
        except ValueError as exc:
            raise ValueError(f"--by {column}, {name}: {exc}") from None
    return out


def z_for(looks: int) -> float:
    return Z_95 if looks <= 1 else statistics.NormalDist().inv_cdf(1 - 0.025 / looks)


def at_size(old, new, looks: int = 1):
    """What the interval on the change would be with k items like these."""
    d = pd.Series(new, dtype=float).to_numpy() - pd.Series(old, dtype=float).to_numpy()
    return lambda k: paired_ci(like(d, k), z_for(looks))


def paired_change(old, new, looks: int = 1) -> dict:
    """The change from old to new on matched items. `looks` widens the interval when this is
    one of several comparisons made at once, so that 95% covers all of them together."""
    d = pd.Series(new, dtype=float).to_numpy() - pd.Series(old, dtype=float).to_numpy()
    wins, losses = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    value, low, high = paired_ci(d, z_for(looks))
    return {"n": len(d), "old": float(pd.Series(old, dtype=float).mean()),
            "new": float(pd.Series(new, dtype=float).mean()), "change": value, "low": low, "high": high,
            "wins": wins, "losses": losses, "ties": len(d) - wins - losses, "p": sign_test(wins, losses)}


def verdict(change: dict) -> str:
    if change["low"] > 0:
        return "better"
    if change["high"] < 0:
        return "worse"
    return "no difference shown"


@guarded
def main(argv=None) -> int:
    p = Parser(prog="compare", description=__doc__.split("\n\n")[0])
    p.add_argument("--old", required=True, metavar="FILE")
    p.add_argument("--new", required=True, metavar="FILE")
    p.add_argument("--map", action="append", metavar="FIELD=COLUMN",
                   help="where to find item_id, score or a category, e.g. --map score=scores.Factuality")
    p.add_argument("--old-only", action="append", metavar="FIELD=VALUE",
                   help="keep the old file's rows of one system, e.g. --old-only examinee=gpt-x")
    p.add_argument("--new-only", action="append", metavar="FIELD=VALUE", help="the same for the new file")
    p.add_argument("--by", metavar="COLUMN", help="also compare within each value of this column")
    p.add_argument("--missing", choices=["error", "fail", "drop"], default="error",
                   help="what to do with an item that only one side has, and with a run that has no score")
    p.add_argument("--margin", type=float, metavar="M", help="the new one may be worse by at most M")
    p.add_argument("--margin-by", type=float, metavar="M", help="the same, for every category of --by")
    p.add_argument("--fail-under", type=float, metavar="SCORE", help="floor on the new one's mean score")
    p.add_argument("--monitor", action="store_true",
                   help="for a scheduled check: fail only on a proven fault, not on an unsettled one")
    p.add_argument("--json", metavar="PATH")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    say = (lambda *a, **k: None) if args.quiet else print
    gates = Gates({"--margin": args.margin, "--margin-by": args.margin_by, "--fail-under": args.fail_under}, args.monitor)
    if args.margin_by is not None and not args.by:
        raise ValueError("--margin-by needs --by")

    files = [args.old, args.new]
    sides = [load_results(f, args.map, [args.by] if args.by else [], parse_map(only))
             for f, only in zip(files, (args.old_only, args.new_only))]
    old, new, pairs, lacking = match(sides, files, args.missing)
    total = paired_change(pairs["old"], pairs["new"])
    unscored = {"old": old.attrs["unscored"], "new": new.attrs["unscored"]}
    results = {"items": len(pairs), "items_on_one_side": lacking["items_only_old"] + lacking["items_only_new"], **lacking,
               "runs_without_a_score": unscored, "missing": args.missing, "overall": total, "verdict": verdict(total)}
    say(f"{len(pairs)} items")
    counted = "each counts as a failure" if args.missing == "fail" else "left out"
    for n, what, fate in ((lacking["items_only_old"], "items only the old side has", counted),
                          (lacking["items_only_new"], "items only the new side has", "left out of the comparison"),
                          (unscored["old"], "old results have no score", "left out"),
                          (unscored["new"], "new results have no score", counted),
                          (lacking["items_short_of_runs"]["old"], "items were run less often than the rest on the old side", "left out"),
                          (lacking["items_short_of_runs"]["new"], "items were run less often than the rest on the new side", counted),
                          (lacking["items_with_extra_runs"], "items were run more often than the rest on the new side",
                           "only the first runs count, because a second try flatters")):
        if n:
            say(f"  {n} {what}: {fate}")
    say(f"  old {total['old']:.3f}   new {total['new']:.3f}   change {total['change']:+.3f} "
        f"[{total['low']:+.3f}, {total['high']:+.3f}]   {verdict(total)}")
    say(f"  {total['wins']} better, {total['losses']} worse, {total['ties']} the same   exact {p_text(total['p'])}")
    gates.add("new minus old", "all items", total["change"], total["low"], total["high"], "--margin", "floor",
              n=total["n"], p=total["p"], signed=True, margin=True, at=at_size(pairs["old"], pairs["new"]))
    if args.by:
        groups, results["by"] = categories(sides, files, args.by, args.missing), {}
        say(f"\nBy {args.by}  (intervals widened for {len(groups)} looks at once)")
        for name, g in groups.items():
            if g is None:
                say(f"  {name:<24}    0   no item with a score on both sides")
                if args.margin_by is not None:
                    gates.add("new minus old", name, NAN, NAN, NAN, "--margin-by", "floor", n=0, signed=True, margin=True,
                              why="no item of it has a score on both sides")
                continue
            c = results["by"][name] = paired_change(g["old"], g["new"], looks=len(groups))
            say(f"  {name:<24}{c['n']:>5}   {c['old']:.3f} -> {c['new']:.3f}   {c['change']:+.3f} "
                f"[{c['low']:+.3f}, {c['high']:+.3f}]   {verdict(c)}")
            gates.add("new minus old", name, c["change"], c["low"], c["high"],
                      "--margin-by", "floor", n=c["n"], p=c["p"], signed=True, margin=True,
                      at=at_size(g["old"], g["new"], len(groups)))
    if args.fail_under is not None:                         # a floor is about everything the new one was asked
        every = pd.concat([pairs["new"], new["score"][~new.index.isin(pairs.index)]])
        value, low, high = mean_ci(every)
        gates.add("mean score", "new", value, low, high, "--fail-under", "floor", n=len(every),
                  at=lambda k: mean_ci(like(every, k)))
    return gates.close(results, say, args.json)


if __name__ == "__main__":
    sys.exit(main())
