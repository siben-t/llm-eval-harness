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
item_id and truth (yes/no words or 0/1). A label is about one answer, so the file needs an
examinee column when several systems answered the same items, and a run column when one
answered them more than once. If every run judged the same answer again (the output column
shows it), the first run counts and the labels need no run. Nothing here calls a model.

Exit 0 if every gated reading is verified; 1 if any isn't; 2 if a check could not run.
"""

import argparse
import collections
import csv
import random
import sys

import pandas as pd

from adapters import load_verdicts
from common import EXIT_OK, Gates, as_binary, as_id, guarded, load_rows, natural
from compare import at_size, paired_change
from stats import NAN, cohen_kappa, corrected_rate, like, mean_ci, rate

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

def one_run(rows: list, labels: list = ()) -> list:
    """One run of each item whose runs all judged the same answer again: the one its label names, or
    the first. Items whose runs hold different answers, or don't show what they hold, are left
    alone. A label on such an item is about the answer, so it is moved to the run that is kept."""
    groups, named = {}, {}
    for r in rows:
        groups.setdefault((r["item_id"], r.get("examinee"), r.get("judge")), []).append(r)
    for x in labels:
        if as_id(x.get("run")):
            named.setdefault((as_id(x.get("item_id")), as_id(x.get("examinee"))), []).append(x)
    kept = []
    for (item, examinee, _), group in groups.items():
        if len(group) > 1 and all(r.get("output") is not None and r["output"] == group[0]["output"] for r in group):
            about = named.get((item, examinee), named.get((item, None), []))
            runs = {as_id(x["run"]) for x in about}
            one = min([r for r in group if r.get("run") in runs] or group, key=lambda r: natural(r.get("run") or ""))
            for x in about:
                if any(r.get("run") == as_id(x["run"]) for r in group):
                    x["run"] = one["run"]
            group = [one]
        kept += group
    return kept


def attach_labels(rows: list, labels: list, drawn: bool = True) -> pd.DataFrame:
    """Verdicts with the human label beside them. A label that fits no verdict is an error:
    dropped quietly, it would leave a smaller check than the one that was asked for. So is a
    label that could be about any of several answers, or, when the labels were `drawn` from what
    the judge passed and what it failed, about any of several verdicts."""
    df, lab = pd.DataFrame(rows), pd.DataFrame(labels)
    keys = ["item_id"] + [c for c in ("examinee", "run") if c in df.columns and c in lab.columns]
    column = next((c for c in (BLANK, "human", "label", "human_success") if c in lab.columns), None)
    if "item_id" not in lab.columns or column is None:
        raise ValueError(f"the labels need item_id and {BLANK} columns; they have {list(lab.columns)}")
    lab = lab.assign(truth=[as_binary(v) for v in lab[column]])[keys + ["truth"]].dropna(subset=["truth"])
    if not len(lab):
        raise ValueError(f"no label is filled in: the {column} column is blank")
    for frame, what in ((df, "verdict"), (lab, "label")):
        for c in keys:
            frame[c] = [as_id(v) for v in frame[c]]
            if frame[c].isna().any():
                raise ValueError(f"{int(frame[c].isna().sum())} {what}(s) have a blank {c}")
    if "examinee" not in keys:
        for frame, what, other in ((df, "verdicts", "labels"), (pd.DataFrame(labels), "labels", "verdicts")):
            if "examinee" in frame.columns and frame["examinee"].nunique() > 1:
                raise ValueError(f"the {what} cover {frame['examinee'].nunique()} examinees and the {other} don't say whose "
                                 "answer each one is about: add an examinee column")
    if "run" in df.columns and "run" not in keys:
        text = df["output"] if "output" in df.columns else pd.Series([None] * len(df), index=df.index, dtype=object)
        runs = df.assign(output=text)[df["item_id"].isin(lab["item_id"])].groupby(
            ["item_id"] + [c for c in ("examinee", "judge") if c in df.columns], dropna=False)["output"]
        answers, unclear = runs.nunique(), (runs.size() > 1) & ((runs.count() < runs.size()) | (runs.nunique() > 1))
        if (answers > 1).any():
            raise ValueError("some labeled items got another answer in each run, and the labels don't say which one they are "
                             "about: add a run column")
        if drawn and unclear.any():
            raise ValueError(f"{int(unclear.sum())} labeled item(s) have several runs, and the labels don't say which one they "
                             "are about: add a run column to them. If each run judged the same answer again, leave only the "
                             "first run in the verdicts, or give them the output column that shows it")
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


def true_rate(verdict: pd.Series, truth: pd.Series, item: pd.Series = None) -> dict:
    """The judge's pass rate, the real one, and how the judge errs, from verdicts on every item
    and labels on some. `item` says which rows are about the same item. When some are, the
    item is the unit: ten verdicts on one item don't make ten items, labeled or not."""
    again = item is not None and item.duplicated().any()

    def share_of(hit: pd.Series, among: pd.Series) -> tuple:
        if not among.any():
            return (NAN,) * 3
        if not again:
            return rate(int(hit[among].sum()), int(among.sum()))
        per = hit[among].astype(float).groupby(item[among]).agg(["mean", "size"])
        return mean_ci(per["mean"], per["size"])
    known = truth.notna()
    passed, failed = known & (verdict == 1), known & (verdict == 0)
    says = share_of(verdict == 1, verdict.notna())
    good, missed = share_of(truth == 1, passed), share_of(truth == 1, failed)
    truly, share = corrected_rate(says, good, missed), says[0]
    table = (share * good[0], share * (1 - good[0]), (1 - share) * missed[0], (1 - share) * (1 - missed[0]))
    return {"n": len(verdict), "n_labeled": int(known.sum()),
            "n_items": int(item.nunique()) if again else len(verdict),
            "n_items_labeled": int(item[known].nunique()) if again else int(known.sum()),
            "judge_says": says[0], "says_low": says[1], "says_high": says[2],
            "truly": truly[0], "truly_low": truly[1], "truly_high": truly[2],
            "good_among_passed": good[0], "good_among_passed_low": good[1], "good_among_passed_high": good[2],
            "good_among_failed": missed[0], "good_among_failed_low": missed[1], "good_among_failed_high": missed[2],
            "labeled_passed": int(passed.sum()), "labeled_failed": int(failed.sum()), "kappa": cohen_kappa(*table)}


# --------------------------------------------------------------------------
# uplift
# --------------------------------------------------------------------------

def uplift(golden: list, before: list, after: list, used=()) -> tuple:
    """(summary, one row per item) of the agreement with the golden answer before and after, on the
    same items. An item used while fixing the rubric can't also test it, so any overlap with
    `used` is an error.

    Draw the held-out items at random. A set made of the items the old judge got wrong makes
    any new judge look better, even one that is worse everywhere else."""
    seen = {as_id(u) for u in used}
    leaked = sorted(seen & {as_id(g.get("item_id")) for g in golden})
    if leaked:
        raise ValueError(f"{len(leaked)} golden item(s) were used in the rewrite, e.g. {leaked[0]!r}: they are not "
                         "held out")
    joined = {}
    named = all(any(r.get("examinee") is not None for r in rows) for rows in (before, after))
    for when, rows in (("before", before), ("after", after)):
        df = attach_labels(rows, golden, drawn=False)
        df = df[df["truth"].notna()]
        keys = ["item_id"] + (["examinee"] if named else [])
        match = (df["verdict"] == df["truth"]).astype(float)
        joined[when] = match.groupby([df[k] for k in keys]).mean()
        joined[when + "_kappa"] = cohen_kappa(*(int(((df["verdict"] == v) & (df["truth"] == t)).sum())
                                                for v, t in ((1, 1), (1, 0), (0, 1), (0, 0))))
    both = pd.DataFrame({k: joined[k] for k in ("before", "after")})
    if both.isna().any().any():
        raise ValueError(f"{int(both.isna().any(axis=1).sum())} golden item(s) have a verdict on one side only, e.g. "
                         f"{both.index[both.isna().any(axis=1)][0]}")
    _, low, high = mean_ci(both["before"])
    _, after_low, after_high = mean_ci(both["after"])
    return {**paired_change(both["before"], both["after"]), "before_low": low, "before_high": high,
            "after_low": after_low, "after_high": after_high,
            "kappa_before": joined["before_kappa"], "kappa_after": joined["after_kappa"]}, both


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _verdicts(path: str, args) -> list:
    rows = load_verdicts(path, args.map)
    named = [c for c in ("judge", "examinee", "run") if any(as_id(r.get(c)) for r in rows)]
    for n, r in enumerate(rows, 1):
        r["verdict"] = as_binary(r.get("verdict"), args.threshold)
        for c in ["item_id"] + named:
            r[c] = as_id(r.get(c))
        blank = [c for c in ["item_id", "verdict"] + named if r[c] is None]
        if blank:
            raise ValueError(f"{path} row {n}: no {blank[0]}. A row without one can't be left out quietly: give it one, "
                             "or take the row out")
    seen = collections.Counter((r["item_id"], *(r[c] for c in named)) for r in rows)
    twice = [k for k, n in seen.items() if n > 1]
    if twice:
        raise ValueError(f"{path}: {len(twice)} item(s) are there more than once, e.g. {twice[0][0]!r}, with nothing to "
                         "tell the rows apart. Add an examinee column if several systems answered, or a run column if one "
                         "answered several times")
    judges = sorted({r["judge"] for r in rows if "judge" in named})
    if args.judge:
        rows = [r for r in rows if r.get("judge") == args.judge]
        if not rows:
            raise ValueError(f"{path} has no judge {args.judge!r}; it has {judges}")
    elif len(judges) > 1:
        raise ValueError(f"{path} holds {len(judges)} judges: {judges}. Choose one with --judge")
    return rows


def _pick(args, say) -> int:
    if args.n < 2:
        raise ValueError("--n must be at least 2: some of what the judge passed and some of what it failed")
    rows = one_run(_verdicts(args.verdicts, args))
    show = [c.strip() for c in args.show.split(",") if c.strip()] if args.show else []
    absent = [c for c in show if not any(c in r for r in rows)]
    if absent:
        raise ValueError(f"--show: no column {absent}; there are {sorted({k for r in rows for k in r})}")
    chosen = pick(rows, args.n, args.seed)
    several = [c for c in ("examinee", "run") if len({r.get(c) for r in rows}) > 1]
    columns = ["item_id"] + several + [c for c in show if c not in several] + [BLANK]
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:       # the mark tells Excel it is UTF-8
        out = csv.DictWriter(f, columns, extrasaction="ignore")
        out.writeheader()
        out.writerows({**r, BLANK: ""} for r in chosen)
    passed = sum(r["verdict"] for r in chosen)
    say(f"{len(chosen)} of {len(rows)} items: {passed} the judge passed, {len(chosen) - passed} it failed, shuffled")
    say(f"Wrote {args.out}. Fill in the {BLANK} column with pass or fail. The judge's verdict is left out on purpose")
    return EXIT_OK


def _truth(args, say) -> int:
    gates, results = Gates({"--floor": args.floor}, args.monitor), {"rates": {}}
    labels = load_rows(args.labels)
    df = attach_labels(one_run(_verdicts(args.verdicts, args), labels), labels)
    if "examinee" not in df.columns:
        df["examinee"] = "all items"
    for name, g in df.groupby("examinee"):
        r = results["rates"][name] = true_rate(g["verdict"], g["truth"], g["item_id"])
        say(f"\n{name}: {r['n_items']} items, {r['n_items_labeled']} checked by a person"
            + (f"   ({r['n']} verdicts: the item is the unit)" if r["n"] > r["n_items"] else ""))
        say(f"  the judge says   {r['judge_says']:.1%}   [{r['says_low']:.1%}, {r['says_high']:.1%}]")
        say(f"  it is really     {r['truly']:.1%}   [{r['truly_low']:.1%}, {r['truly_high']:.1%}]")
        for side, words in (("passed", "of those it passed, truly good"), ("failed", "of those it failed, truly good")):
            n, key = r[f"labeled_{side}"], f"good_among_{side}"
            say(f"  {words}   " + (f"{r[key]:.1%}   [{r[key + '_low']:.1%}, {r[key + '_high']:.1%}]   {n} checked"
                                   if n else "nobody checked, so it could be anything from 0% to 100%"))
        gates.add("true pass rate", name, r["truly"], r["truly_low"], r["truly_high"], "--floor", "floor",
                  n=r["n_items_labeled"], unit="labels" if r["n"] == r["n_items"] else "labeled items")
        gates.add("pass rate the judge reports", name, r["judge_says"], r["says_low"], r["says_high"], None, "floor",
                  n=r["n_items"])
    return gates.close(results, say, args.json)


def _uplift(args, say) -> int:
    if args.enough is not None and args.margin is None:
        raise ValueError("--enough needs --margin: the uplift to prove when the agreement was not enough before")
    used = [as_id(r.get("item_id")) for r in load_rows(args.used)] if args.used else ()
    if None in used:
        raise ValueError(f"{args.used}: {used.count(None)} row(s) have no item_id, so nothing shows that the golden items "
                         "are held out")
    gates = Gates({"--margin": args.margin, "--enough": args.enough}, args.monitor)
    r, both = uplift(load_rows(args.golden), _verdicts(args.before, args), _verdicts(args.after, args), used)
    say(f"{r['n']} held-out items" + (f", none of them among the {len(used)} used in the rewrite" if used else ""))
    say(f"  matches the golden answer   before {r['old']:.1%}   after {r['new']:.1%}   change {r['change']:+.1%} "
        f"[{r['low']:+.1%}, {r['high']:+.1%}]")
    say(f"  {r['wins']} items put right, {r['losses']} now wrong   exact p = {r['p']:.4f}")
    say(f"  kappa   before {r['kappa_before']:.3f}   after {r['kappa_after']:.3f}")
    enough, who = args.enough is not None and r["before_low"] >= args.enough, args.judge or "judge"
    if enough:                              # one of the two limits decides, and the other is let go
        say(f"  it already agreed with the golden set at {args.enough:.0%} or better before, so no uplift is needed;\n"
            "  after the fix it must still do so")
    gates.limits.pop("--margin" if enough else "--enough", None)
    for when, value in (("before", r["old"]), ("after", r["new"])):
        gates.add(f"agreement {when} the fix", who, value, r[f"{when}_low"], r[f"{when}_high"], "--enough", "floor",
                  n=r["n"], at=lambda k, x=both[when]: mean_ci(like(x, k)))
    gates.add("uplift on held-out items", who, r["change"], r["low"], r["high"], "--margin", "floor", n=r["n"], p=r["p"],
              signed=True, at=at_size(both["before"], both["after"]))
    return gates.close({"uplift": r, "already_enough": enough}, say, args.json)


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
    c.add_argument("--enough", type=float, metavar="RATE",
                   help="agreement before the fix at which no uplift is needed, as long as it is still there after")
    args = p.parse_args(argv)
    say = (lambda *a, **k: None) if args.quiet else print
    return {"pick": _pick, "truth": _truth, "uplift": _uplift}[args.command](args, say)


if __name__ == "__main__":
    sys.exit(main())
