"""Three questions a golden set answers.

  pick     Which items should a person label? A random draw from what the judge passed and
           another from what it failed, shuffled, without the judge's verdict in sight.
  truth    What is the pass rate really? The judge weighed everything and people weighed a
           few. Together they give the real rate, with an interval. A dashboard's own
           interval only covers the sample size: a lenient judge's 87% stays wrong at any
           number of items, and its interval shrinks around the wrong number.
  uplift   Is the judge better than it was? The same held-out items, the verdicts before the
           fix and after it, and how often each matches the golden answer.

    python golden.py pick   --verdicts verdicts.jsonl --n 60 --show input,output --out to_label.csv
    python golden.py truth  --verdicts verdicts.jsonl --labels labeled.csv --floor 0.80
    python golden.py uplift --golden golden.csv --before before.jsonl --after after.jsonl --margin 0.05

verdicts: item_id, judge, examinee, verdict (or a Promptfoo export). labels and golden:
item_id and truth (yes/no words or 0/1), with examinee when several systems answered the
same items. Nothing here calls a model.

Exit 0 if every gated reading is verified; 1 if any isn't; 2 if a check could not run.
"""

import argparse
import csv
import random
import sys

import pandas as pd

from adapters import load_verdicts
from common import EXIT_OK, Gates, as_binary, guarded, load_rows, write_json
from compare import paired_change
from stats import cohen_kappa, mean_ci, rate, true_rate_ci

BLANK = "truth"


# --------------------------------------------------------------------------
# pick
# --------------------------------------------------------------------------

def pick(rows: list, n: int, seed: int = 0) -> list:
    """n items to label: half from what the judge passed and half from what it failed, or all
    there are of the smaller half. Random within each, so `truth` can weigh them back."""
    rng = random.Random(seed)
    sides = {side: [r for r in rows if r["verdict"] == side] for side in (1, 0)}
    fewer = min(sides, key=lambda k: len(sides[k]))
    take = {fewer: min(len(sides[fewer]), n // 2)}
    take[1 - fewer] = min(len(sides[1 - fewer]), n - take[fewer])
    chosen = [r for side, group in sides.items() for r in rng.sample(group, take[side])]
    rng.shuffle(chosen)
    return chosen


# --------------------------------------------------------------------------
# truth
# --------------------------------------------------------------------------

def attach_labels(rows: list, labels: list) -> pd.DataFrame:
    """Verdicts with the human label beside them. A label that fits no verdict is an error:
    dropped quietly, it would leave a smaller check than the one that was asked for."""
    df, lab = pd.DataFrame(rows), pd.DataFrame(labels)
    keys = ["item_id"] + (["examinee"] if "examinee" in df.columns and "examinee" in lab.columns else [])
    column = next((c for c in (BLANK, "human", "label", "human_success") if c in lab.columns), None)
    if "item_id" not in lab.columns or column is None:
        raise ValueError(f"the labels need item_id and {BLANK} columns; they have {list(lab.columns)}")
    lab = lab.assign(truth=[as_binary(v) for v in lab[column]])[keys + ["truth"]].dropna(subset=["truth"])
    if not len(lab):
        raise ValueError(f"no label is filled in: the {column} column is blank")
    for frame in (df, lab):
        frame[keys] = frame[keys].astype(str)
    if lab.duplicated(keys).any():
        one = lab[lab.duplicated(keys, keep=False)]
        if one.groupby(keys)["truth"].nunique().max() > 1:
            raise ValueError(f"{one.iloc[0][keys[0]]!r} is labeled both ways: settle it first")
        lab = lab.drop_duplicates(keys)
    known = set(map(tuple, df[keys].to_numpy()))
    strays = [k for k in map(tuple, lab[keys].to_numpy()) if k not in known]
    if strays:
        raise ValueError(f"{len(strays)} label(s) match no verdict, e.g. {strays[0]}")
    return df.drop(columns="truth", errors="ignore").merge(lab, on=keys, how="left")


def true_rate(verdict: pd.Series, truth: pd.Series) -> dict:
    """The judge's pass rate, the real one, and how the judge errs, from verdicts on every item
    and labels on some."""
    passed, failed = truth[verdict == 1].dropna(), truth[verdict == 0].dropna()
    n1, n0 = int((verdict == 1).sum()), int((verdict == 0).sum())
    says = rate(n1, n1 + n0)
    truly = true_rate_ci(n1, n0, len(passed), int(passed.sum()), len(failed), int(failed.sum()))
    good, missed = rate(int(passed.sum()), len(passed)), rate(int(failed.sum()), len(failed))
    share = n1 / (n1 + n0)
    table = (share * good[0], share * (1 - good[0]), (1 - share) * missed[0], (1 - share) * (1 - missed[0]))
    return {"n": n1 + n0, "n_labeled": len(passed) + len(failed),
            "judge_says": says[0], "says_low": says[1], "says_high": says[2],
            "truly": truly[0], "truly_low": truly[1], "truly_high": truly[2],
            "good_among_passed": good[0], "good_among_passed_low": good[1], "good_among_passed_high": good[2],
            "good_among_failed": missed[0], "good_among_failed_low": missed[1], "good_among_failed_high": missed[2],
            "labeled_passed": len(passed), "labeled_failed": len(failed), "kappa": cohen_kappa(*table)}


# --------------------------------------------------------------------------
# uplift
# --------------------------------------------------------------------------

def uplift(golden: list, before: list, after: list, used=()) -> dict:
    """Agreement with the golden answer before and after, on the same items. An item used while
    fixing the rubric can't also test it, so any overlap with `used` is an error.

    Draw the held-out items at random. A set made of the items the old judge got wrong makes
    any new judge look better, even one that is worse everywhere else."""
    seen = {str(u) for u in used}
    leaked = sorted(seen & {str(g["item_id"]) for g in golden})
    if leaked:
        raise ValueError(f"{len(leaked)} golden item(s) were used in the rewrite, e.g. {leaked[0]!r}: they are not "
                         "held out")
    joined = {}
    for when, rows in (("before", before), ("after", after)):
        df = attach_labels(rows, golden)
        df = df[df["truth"].notna()]
        keys = ["item_id"] + (["examinee"] if "examinee" in df.columns else [])
        match = (df["verdict"] == df["truth"]).astype(float)
        joined[when] = match.groupby([df[k] for k in keys]).mean()
        joined[when + "_kappa"] = cohen_kappa(*(int(((df["verdict"] == v) & (df["truth"] == t)).sum())
                                                for v, t in ((1, 1), (1, 0), (0, 1), (0, 0))))
    both = pd.DataFrame({k: joined[k] for k in ("before", "after")})
    if both.isna().any().any():
        raise ValueError(f"{int(both.isna().any(axis=1).sum())} golden item(s) have a verdict on one side only, e.g. "
                         f"{both.index[both.isna().any(axis=1)][0]}")
    _, low, high = mean_ci(both["before"])
    return {**paired_change(both["before"], both["after"]), "before_low": low, "before_high": high,
            "kappa_before": joined["before_kappa"], "kappa_after": joined["after_kappa"]}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _verdicts(path: str, args) -> list:
    rows = load_verdicts(path, args.map)
    for n, r in enumerate(rows, 1):
        if r.get("item_id") is None or r.get("verdict") is None:
            raise ValueError(f"{path} row {n}: needs item_id and verdict; it has {list(r)}")
        r["item_id"], r["verdict"] = str(r["item_id"]), as_binary(r["verdict"], args.threshold)
    judges = sorted({str(r.get("judge")) for r in rows if r.get("judge") is not None})
    if args.judge:
        rows = [r for r in rows if str(r.get("judge")) == args.judge]
        if not rows:
            raise ValueError(f"{path} has no judge {args.judge!r}; it has {judges}")
    elif len(judges) > 1:
        raise ValueError(f"{path} holds {len(judges)} judges: {judges}. Choose one with --judge")
    return rows


def _pick(args, say) -> int:
    rows = _verdicts(args.verdicts, args)
    show = [c.strip() for c in args.show.split(",") if c.strip()] if args.show else []
    absent = [c for c in show if not any(c in r for r in rows)]
    if absent:
        raise ValueError(f"--show: no column {absent}; there are {sorted({k for r in rows for k in r})}")
    chosen = pick(rows, args.n, args.seed)
    systems = len({r.get("examinee") for r in rows}) > 1
    columns = ["item_id"] + (["examinee"] if systems else []) + show + [BLANK]
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:       # the mark tells Excel it is UTF-8
        out = csv.DictWriter(f, columns, extrasaction="ignore")
        out.writeheader()
        out.writerows({**r, BLANK: ""} for r in chosen)
    passed = sum(r["verdict"] for r in chosen)
    say(f"{len(chosen)} of {len(rows)} items: {passed} the judge passed, {len(chosen) - passed} it failed, shuffled")
    say(f"Wrote {args.out}. Fill in the {BLANK} column with pass or fail. The judge's verdict is left out on purpose")
    return EXIT_OK


def _truth(args, say) -> int:
    df = attach_labels(_verdicts(args.verdicts, args), load_rows(args.labels))
    gates, results = Gates(args.monitor), {"rates": {}}
    if "examinee" not in df.columns:
        df["examinee"] = "all items"
    for name, g in df.groupby("examinee"):
        r = results["rates"][name] = true_rate(g["verdict"], g["truth"])
        say(f"\n{name}: {r['n']} items, {r['n_labeled']} checked by a person")
        say(f"  the judge says   {r['judge_says']:.1%}   [{r['says_low']:.1%}, {r['says_high']:.1%}]")
        say(f"  it is really     {r['truly']:.1%}   [{r['truly_low']:.1%}, {r['truly_high']:.1%}]")
        for side, words in (("passed", "of those it passed, truly good"), ("failed", "of those it failed, truly good")):
            n, key = r[f"labeled_{side}"], f"good_among_{side}"
            say(f"  {words}   " + (f"{r[key]:.1%}   [{r[key + '_low']:.1%}, {r[key + '_high']:.1%}]   {n} checked"
                                   if n else "nobody checked, so it could be anything from 0% to 100%"))
        gates.add("true pass rate", name, r["truly"], r["truly_low"], r["truly_high"], args.floor, "floor",
                  n=r["n_labeled"], unit="labels")
        gates.add("pass rate the judge reports", name, r["judge_says"], r["says_low"], r["says_high"], None, "floor",
                  n=r["n"])
    return _finish(args, gates, results, say)


def _uplift(args, say) -> int:
    used = [str(r.get("item_id")) for r in load_rows(args.used)] if args.used else ()
    r = uplift(load_rows(args.golden), _verdicts(args.before, args), _verdicts(args.after, args), used)
    gates = Gates(args.monitor)
    say(f"{r['n']} held-out items" + (f", none of them among the {len(used)} used in the rewrite" if used else ""))
    say(f"  matches the golden answer   before {r['old']:.1%}   after {r['new']:.1%}   change {r['change']:+.1%} "
        f"[{r['low']:+.1%}, {r['high']:+.1%}]")
    say(f"  {r['wins']} items put right, {r['losses']} now wrong   exact p = {r['p']:.4f}")
    say(f"  kappa   before {r['kappa_before']:.3f}   after {r['kappa_after']:.3f}")
    enough = args.enough is not None and r["before_low"] >= args.enough
    if enough:
        say(f"  it already agreed with the golden set at {args.enough:.0%} or better before, so no uplift is needed")
    gates.add("uplift on held-out items", args.judge or "judge", r["change"], r["low"], r["high"],
              None if enough else args.margin, "floor", n=r["n"], p=r["p"], signed=True)
    return _finish(args, gates, {"uplift": r, "already_enough": enough}, say)


def _finish(args, gates, results, say) -> int:
    results["readings"] = gates.readings
    if gates.gated:
        results["gates"] = gates.report()
        gates.show(say)
    if args.json:
        write_json(args.json, results)
        say(f"\nWrote {args.json}")
    return gates.exit_code()


@guarded
def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="golden", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--judge", help="which judge, when the file holds several")
    shared.add_argument("--map", action="append", metavar="FIELD=COLUMN")
    shared.add_argument("--threshold", type=float, metavar="SCORE", help="read a numeric verdict as a pass at this score")
    shared.add_argument("--quiet", action="store_true")
    gated = argparse.ArgumentParser(add_help=False)
    gated.add_argument("--json", metavar="PATH")
    gated.add_argument("--monitor", action="store_true", help="fail only on a proven fault")
    c = sub.add_parser("pick", parents=[shared], help="choose items for a person to label")
    c.add_argument("--verdicts", required=True, metavar="FILE")
    c.add_argument("--n", type=int, default=60)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--show", metavar="COLUMNS", help="what the person needs to see, e.g. input,output")
    c.add_argument("--out", required=True, metavar="CSV")
    c = sub.add_parser("truth", parents=[shared, gated], help="the real pass rate behind the judge's")
    c.add_argument("--verdicts", required=True, metavar="FILE")
    c.add_argument("--labels", required=True, metavar="FILE")
    c.add_argument("--floor", type=float, metavar="RATE")
    c = sub.add_parser("uplift", parents=[shared, gated], help="agreement with the golden set, before and after")
    c.add_argument("--golden", required=True, metavar="FILE")
    c.add_argument("--before", required=True, metavar="FILE")
    c.add_argument("--after", required=True, metavar="FILE")
    c.add_argument("--used", metavar="FILE", help="the items that were used in the rewrite, to prove these were not")
    c.add_argument("--margin", type=float, metavar="M", help="the uplift that has to be proven, e.g. 0.05")
    c.add_argument("--enough", type=float, metavar="RATE", help="agreement above which no uplift is needed")
    args = p.parse_args(argv)
    say = (lambda *a, **k: None) if args.quiet else print
    return {"pick": _pick, "truth": _truth, "uplift": _uplift}[args.command](args, say)


if __name__ == "__main__":
    sys.exit(main())
