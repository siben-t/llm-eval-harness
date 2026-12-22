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
error, and so is a run without a score, because the ones that go missing are often the
timeouts and the crashes. --missing fail counts them as failures; --missing drop leaves them
out and says how many.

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
from common import Gates, guarded
from stats import Z_95, like, mean_ci, paired_ci, sign_test


def item_scores(rows: list, what: str, missing: str = "error") -> pd.DataFrame:
    """One row per item: its mean score, and the first value of every other column. `missing`
    says what becomes of a row without a score; attrs["unscored"] says how many there were."""
    blank = [r for r in rows if r["score"] is None]
    if len(blank) == len(rows):
        raise ValueError(f"{what}: no row has a score")
    if blank and missing == "error":
        why = blank[0].get("why_no_score")
        raise ValueError(f"{what}: {len(blank)} result(s) have no score, e.g. {blank[0]['item_id']!r}"
                         f"{f' ({why})' if why else ''}. Say what to do with them: --missing fail or --missing drop")
    df = pd.DataFrame([r if r["score"] is not None else {**r, "score": 0.0} for r in rows
                       if r["score"] is not None or missing == "fail"])
    if not df["score"].between(0, 1).all():
        worst = df.loc[~df["score"].between(0, 1), "score"].iloc[0]
        raise ValueError(f"{what}: scores must lie between 0 and 1, got {worst:g}; divide by the top of the scale")
    first = df.drop(columns="score").groupby("item_id", sort=False).first()
    out = first.assign(score=df.groupby("item_id")["score"].mean())
    out.attrs["unscored"] = len(blank)
    return out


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

    keep = [args.by] if args.by else []
    old, new = (item_scores(load_results(f, args.map, keep, parse_map(only)), f, args.missing)
                for f, only in ((args.old, args.old_only), (args.new, args.new_only)))
    pairs, alone = pair_up(old, new, args.missing)
    total = paired_change(pairs["old"], pairs["new"])
    unscored = {"old": old.attrs["unscored"], "new": new.attrs["unscored"]}
    results = {"items": len(pairs), "items_on_one_side": alone, "runs_without_a_score": unscored,
               "missing": args.missing, "overall": total, "verdict": verdict(total)}
    say(f"{len(pairs)} matched items" + (f", {alone} on one side only ({args.missing})" if alone else ""))
    if any(unscored.values()):
        say(f"  without a score: {unscored['old']} old and {unscored['new']} new results ({args.missing})")
    say(f"  old {total['old']:.3f}   new {total['new']:.3f}   change {total['change']:+.3f} "
        f"[{total['low']:+.3f}, {total['high']:+.3f}]   {verdict(total)}")
    say(f"  {total['wins']} better, {total['losses']} worse, {total['ties']} the same   exact p = {total['p']:.4f}")
    gates.add("new minus old", "all items", total["change"], total["low"], total["high"], "--margin", "floor",
              n=total["n"], p=total["p"], signed=True, margin=True, at=at_size(pairs["old"], pairs["new"]))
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
                      "--margin-by", "floor", n=c["n"], p=c["p"], signed=True, margin=True,
                      at=at_size(g["old"], g["new"], len(groups)))
    if args.fail_under is not None:
        value, low, high = mean_ci(pairs["new"])
        gates.add("mean score", "new", value, low, high, "--fail-under", "floor", n=len(pairs),
                  at=lambda k: mean_ci(like(pairs["new"], k)))
    return gates.close(results, say, args.json)


if __name__ == "__main__":
    sys.exit(main())
