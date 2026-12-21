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

An item scored several times counts once, at its mean. An item missing from one side, or
there without a score, is an error, because the ones that go missing are often the timeouts
and the crashes. --missing fail counts it as a failure; --missing drop leaves it out and
says how many.

Reads what adapters.py reads: Promptfoo, pytest, Braintrust and LangSmith exports, or a
plain table with an id and a score per row. Nothing here calls a model.

    python compare.py --old old.csv --new new.csv --margin 0.02 --by category
Exit 0 if every gated reading is verified; 1 if any isn't; 2 if a check could not run.
"""

import argparse
import statistics
import sys

import pandas as pd

from adapters import load_results, parse_map
from common import Gates, guarded, write_json
from stats import Z_95, mean_ci, paired_ci, sign_test


def item_scores(rows: list, what: str) -> pd.DataFrame:
    """One row per item: its mean score, and the first value of every other column. A row
    without a score is left out, and its item is then missing from this side."""
    df = pd.DataFrame([r for r in rows if r["score"] is not None])
    if not len(df):
        raise ValueError(f"{what}: no row has a score")
    if not df["score"].between(0, 1).all():
        worst = df.loc[~df["score"].between(0, 1), "score"].iloc[0]
        raise ValueError(f"{what}: scores must lie between 0 and 1, got {worst:g}; divide by the top of the scale")
    first = df.drop(columns="score").groupby("item_id", sort=False).first()
    return first.assign(score=df.groupby("item_id")["score"].mean())


def pair_up(old: pd.DataFrame, new: pd.DataFrame, missing: str = "error") -> tuple:
    """(paired scores, how many items were on one side only)."""
    joined = pd.DataFrame({"old": old["score"], "new": new["score"]})
    alone = joined[joined.isna().any(axis=1)]
    if len(alone) == len(joined):
        raise ValueError(f"no item is on both sides, e.g. {old.index[0]!r} against {new.index[0]!r}. Say what "
                         "identifies an item with --map item_id=COLUMN")
    if len(alone) and missing == "error":
        raise ValueError(f"{len(alone)} item(s) are missing from one side, e.g. {alone.index[0]!r}. Say what to do "
                         "with them: --missing fail or --missing drop")
    return (joined.fillna(0.0) if missing == "fail" else joined.dropna()), len(alone)


def paired_change(old, new, looks: int = 1) -> dict:
    """The change from old to new on matched items. `looks` widens the interval when this is
    one of several comparisons made at once, so that 95% covers all of them together."""
    d = pd.Series(new, dtype=float).to_numpy() - pd.Series(old, dtype=float).to_numpy()
    wins, losses = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    z = Z_95 if looks <= 1 else statistics.NormalDist().inv_cdf(1 - 0.025 / looks)
    value, low, high = paired_ci(d, z)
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
    p = argparse.ArgumentParser(prog="compare", description=__doc__.split("\n\n")[0])
    p.add_argument("--old", required=True, metavar="FILE")
    p.add_argument("--new", required=True, metavar="FILE")
    p.add_argument("--map", action="append", metavar="FIELD=COLUMN",
                   help="where to find item_id, score or a category, e.g. --map score=scores.Factuality")
    p.add_argument("--old-only", action="append", metavar="FIELD=VALUE",
                   help="keep the old file's rows of one system, e.g. --old-only examinee=gpt-x")
    p.add_argument("--new-only", action="append", metavar="FIELD=VALUE", help="the same for the new file")
    p.add_argument("--by", metavar="COLUMN", help="also compare within each value of this column")
    p.add_argument("--missing", choices=["error", "fail", "drop"], default="error",
                   help="what to do with an item that only one side has")
    p.add_argument("--margin", type=float, metavar="M", help="the new one may be worse by at most M")
    p.add_argument("--margin-by", type=float, metavar="M", help="the same, for every category of --by")
    p.add_argument("--fail-under", type=float, metavar="SCORE", help="floor on the new one's mean score")
    p.add_argument("--monitor", action="store_true",
                   help="for a scheduled check: fail only on a proven fault, not on an unsettled one")
    p.add_argument("--json", metavar="PATH")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    say = (lambda *a, **k: None) if args.quiet else print
    for flag, value in (("--margin", args.margin), ("--margin-by", args.margin_by)):
        if value is not None and value < 0:
            raise ValueError(f"{flag} is how much worse is acceptable, so it can't be negative")
    if args.margin_by is not None and not args.by:
        raise ValueError("--margin-by needs --by")

    keep = [args.by] if args.by else []
    old, new = (item_scores(load_results(f, args.map, keep, parse_map(only)), f)
                for f, only in ((args.old, args.old_only), (args.new, args.new_only)))
    pairs, alone = pair_up(old, new, args.missing)
    gates = Gates(args.monitor)
    total = paired_change(pairs["old"], pairs["new"])
    results = {"items": len(pairs), "items_on_one_side": alone, "missing": args.missing, "overall": total,
               "verdict": verdict(total)}
    say(f"{len(pairs)} matched items" + (f", {alone} on one side only ({args.missing})" if alone else ""))
    say(f"  old {total['old']:.3f}   new {total['new']:.3f}   change {total['change']:+.3f} "
        f"[{total['low']:+.3f}, {total['high']:+.3f}]   {verdict(total)}")
    say(f"  {total['wins']} better, {total['losses']} worse, {total['ties']} the same   exact p = {total['p']:.4f}")
    floor = None if args.margin is None else -args.margin
    gates.add("new minus old", "all items", total["change"], total["low"], total["high"], floor, "floor",
              n=total["n"], p=total["p"], signed=True)
    if args.by:
        labels = old[args.by].combine_first(new[args.by]).reindex(pairs.index)
        if labels.isna().any():
            raise ValueError(f"--by {args.by}: {int(labels.isna().sum())} item(s) have no value for it")
        groups = list(pairs.groupby(labels.astype(str)))
        results["by"] = {}
        say(f"\nBy {args.by}  (intervals widened for {len(groups)} looks at once)")
        for name, g in groups:
            c = results["by"][name] = paired_change(g["old"], g["new"], looks=len(groups))
            say(f"  {name:<24}{c['n']:>5}   {c['old']:.3f} -> {c['new']:.3f}   {c['change']:+.3f} "
                f"[{c['low']:+.3f}, {c['high']:+.3f}]   {verdict(c)}")
            gates.add("new minus old", name, c["change"], c["low"], c["high"],
                      None if args.margin_by is None else -args.margin_by, "floor", n=c["n"], p=c["p"], signed=True)
    if args.fail_under is not None:
        value, low, high = mean_ci(pairs["new"])
        gates.add("mean score", "new", value, low, high, args.fail_under, "floor", n=len(pairs))
    results["readings"] = gates.readings
    if gates.gated:
        results["gates"] = gates.report()
        gates.show(say)
    if args.json:
        write_json(args.json, results)
        say(f"\nWrote {args.json}")
    return gates.exit_code()


if __name__ == "__main__":
    sys.exit(main())
