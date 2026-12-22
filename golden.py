"""Three questions a golden set answers.

  pick     Which items should a person label? A random draw from what the judge passed and
           another from what it failed, shuffled, without the judge's verdict in sight.
  truth    What is the pass rate really? The judge weighed everything and people weighed a
           few. Together they give the real rate, with an interval. A dashboard's own
           interval only covers the sample size: a lenient judge's 87% stays wrong at any
           number of items, and its interval shrinks around the wrong number.
  uplift   Is the judge better than it was? The same held-out items, the verdicts before the
           fix and after it, and how often each matches the golden answer. The same goes for a
           grader, for one rater (--judge) and for a whole team of them (--all-judges).

    python golden.py pick   --verdicts verdicts.jsonl --n 60 --show input,output --out to_label.csv
    python golden.py truth  --verdicts verdicts.jsonl --labels labeled.csv --floor 0.80
    python golden.py uplift --golden golden.csv --before before.jsonl --after after.jsonl --margin 0.05
    python golden.py uplift --golden golden.csv --before v1.csv --after v2.csv --margin 0.05 \
                            --all-judges --map judge=annotator --map verdict=label

verdicts: item_id, judge, examinee, verdict (or a Promptfoo export). labels and golden:
item_id and truth (yes/no words or 0/1). For uplift the golden answers can be any labels, such as
compliant, borderline and violation. A label is about one answer, so the file needs an
examinee column when several systems answered the same items, and a run column when one
answered them more than once. If every run judged the same answer again (the output column
shows it), the first run counts and the labels need no run. Nothing here calls a model.

Exit 0 if every gated reading is verified; 1 if any isn't; 2 if a check could not run.
"""

import collections
import csv
import random
import sys

import pandas as pd

from adapters import load_verdicts
from common import EXIT_OK, NO, YES, Gates, Parser, as_binary, as_id, guarded, load_rows, natural, p_text
from compare import at_size, paired_change
from stats import cohen_kappa, corrected_rate, kappa_of, like, mean_by, mean_ci, paired_by, rate_by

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


def _label_column(columns):
    return next((c for c in (BLANK, "human", "label", "human_success") if c in columns), None)


def attach_labels(rows: list, labels: list, drawn: bool = True, read=as_binary) -> pd.DataFrame:
    """Verdicts with the human label beside them. A label that fits no verdict is an error:
    dropped quietly, it would leave a smaller check than the one that was asked for. So is a
    label that could be about any of several answers, or, when the labels were `drawn` from what
    the judge passed and what it failed, about any of several verdicts."""
    df, lab = pd.DataFrame(rows), pd.DataFrame(labels)
    keys = ["item_id"] + [c for c in ("examinee", "run") if c in df.columns and c in lab.columns]
    column = _label_column(lab.columns)
    if "item_id" not in lab.columns or column is None:
        raise ValueError(f"the labels need item_id and {BLANK} columns; they have {list(lab.columns)}")
    lab = lab.assign(truth=[read(v) for v in lab[column]])[keys + ["truth"]]
    blank = int(lab["truth"].isna().sum())
    if blank == len(lab):
        raise ValueError(f"no label is filled in: the {column} column is blank")
    if blank and drawn:
        raise ValueError(f"{blank} of {len(lab)} labels are blank. The ones a person leaves blank are often the hard ones, and then "
                         "the rest are no random pick. Fill them in, or take the rows out if nobody looked at them")
    lab = lab.dropna(subset=["truth"])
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
    item = pd.Series(range(len(verdict)), index=verdict.index) if item is None else item

    def share_of(hit: pd.Series, among: pd.Series) -> tuple:
        return rate_by(hit[among], item[among])
    known = truth.notna()
    passed, failed = known & (verdict == 1), known & (verdict == 0)
    says = share_of(verdict == 1, verdict.notna())
    good, missed = share_of(truth == 1, passed), share_of(truth == 1, failed)
    truly, share = corrected_rate(says, good, missed), says[0]
    table = (share * good[0], share * (1 - good[0]), (1 - share) * missed[0], (1 - share) * (1 - missed[0]))
    return {"n": len(verdict), "n_labeled": int(known.sum()),
            "n_items": int(item.nunique()), "n_items_labeled": int(item[known].nunique()),
            "judge_says": says[0], "says_low": says[1], "says_high": says[2],
            "truly": truly[0], "truly_low": truly[1], "truly_high": truly[2],
            "good_among_passed": good[0], "good_among_passed_low": good[1], "good_among_passed_high": good[2],
            "good_among_failed": missed[0], "good_among_failed_low": missed[1], "good_among_failed_high": missed[2],
            "labeled_passed": int(passed.sum()), "labeled_failed": int(failed.sum()), "kappa": cohen_kappa(*table)}


# --------------------------------------------------------------------------
# uplift
# --------------------------------------------------------------------------

def _plain(value):
    """A label as text: "Violation " and "violation" are one label, and so are 3 and 3.0."""
    text = as_id(value)
    return " ".join(text.split()).casefold() if text else None


def label_reader(golden: list, categories: str = None):
    """(what turns a cell into a number, or None for a blank one; the labels, or None for yes and
    no). A label that the golden set doesn't have is an error. It may be one that a judge used
    where nobody else would, and then --categories says that it exists. It may also be another
    spelling, and then every item that has it would count as wrong before the fix and right after."""
    column = _label_column({c for g in golden for c in g})
    answers = {a for a in (_plain(g.get(column)) for g in golden) if a}
    if not categories and answers <= YES | NO:
        return as_binary, None
    names = sorted(answers) if not categories else list(dict.fromkeys(filter(None, map(_plain, categories.split(",")))))
    strays = sorted(answers - set(names))
    if strays:
        raise ValueError(f"--categories leaves out {strays}, which the golden set has")
    code = {name: float(k) for k, name in enumerate(names)}

    def read(value, *_):
        text = _plain(value)
        if text is not None and text not in code:
            raise ValueError(f"{value!r} is not a label of the golden set, which has {names}. If it is one, name them all "
                             "with --categories")
        return None if text is None else code[text]
    return read, names


def uplift(golden: list, before: list, after: list, used=(), read=as_binary, team: bool = False,
           missing: str = "error") -> tuple:
    """(summary, one row per item) of the agreement with the golden answer before and after, on the
    same items. An item used while fixing the rubric can't also test it, so any overlap with
    `used` is an error. An item with several verdicts, because several systems answered it, a `team`
    labeled it or it was judged more than once, counts once, at the share of them that match.

    Every answer needs as many verdicts after the fix as before it. Leaving the wrong ones out of the
    second round would be the easiest uplift there is. Where some are missing, `missing` says to
    count each against the uplift ("against": a miss after the fix, a match before it) or to compare
    only what both sides have ("drop").

    Draw the held-out items at random. A set made of the items the old judge got wrong makes
    any new judge look better, even one that is worse everywhere else."""
    seen = {as_id(u) for u in used}
    leaked = sorted(seen & {as_id(g.get("item_id")) for g in golden})
    if leaked:
        raise ValueError(f"{len(leaked)} golden item(s) were used in the rewrite, e.g. {leaked[0]!r}: they are not "
                         "held out")

    def has(rows, column):
        return any(as_id(r.get(column)) for r in rows)
    keys = ["item_id"] + ["examinee"] * all(has(rows, "examinee") for rows in (golden, before, after))
    judged = [{tuple(as_id(r.get(k)) for k in keys) for r in rows} for rows in (before, after)]
    labels = [(g, [tuple(as_id(g.get(k)) for k in keys) in there for there in judged]) for g in golden]
    answer, sides = ["item_id"] + ["examinee"] * (has(before, "examinee") and has(after, "examinee")), []
    for i, rows in enumerate((before, after)):
        mine = [g for g, there in labels if there[i] or not any(there)]          # a label that fits neither side is an error
        df = attach_labels(rows, mine, drawn=False, read=read).dropna(subset=["truth"])
        who, blank = answer + ["judge"] * (team and "judge" in df), pd.Series("", index=df.index)
        df["who"] = [" / ".join(map(str, x)) for x in df[who].to_numpy()]
        df["which"] = df["who"] + " / " + (df["run"] if "run" in df else blank).astype(str)
        sides.append(df.assign(hit=(df["verdict"] == df["truth"]).astype(float)))
    alone = len(set(sides[0]["who"]) ^ set(sides[1]["who"]))
    if missing == "drop":
        common = set(sides[0]["which"]) & set(sides[1]["which"])
        if not common:
            raise ValueError("no verdict has a counterpart on the other side, so --missing drop leaves nothing")
        sides = [df[df["which"].isin(common)] for df in sides]
    was, now = (df.groupby(answer)["hit"].agg(["sum", "size"]) for df in sides)
    was, now = (x.reindex(was.index.union(now.index), fill_value=0) for x in (was, now))
    uneven = was["size"] != now["size"]
    if uneven.any() and missing == "error":
        one = uneven.idxmax()
        raise ValueError(f"{int(uneven.sum())} golden answer(s) have more verdicts on one side than on the other, e.g. "
                         f"{one if isinstance(one, str) else ' / '.join(one)}: {was['size'][one]:g} before and {now['size'][one]:g} "
                         "after. --missing against counts what isn't there against the uplift, --missing drop compares only what "
                         "both sides have")
    most = was["size"].combine(now["size"], max)
    each = pd.DataFrame({"before": (was["sum"] + most - was["size"]) / most, "after": now["sum"] / most})
    items, both = each.index.get_level_values("item_id"), each.groupby(level="item_id").mean()
    (old, low, high), (new, after_low, after_high) = (mean_by(each[side], items) for side in ("before", "after"))
    change, least, best = paired_by(each["after"] - each["before"], items)
    kappa = [kappa_of(df["verdict"], df["truth"]) for df in sides]
    return {**paired_change(both["before"], both["after"]), "answers": len(each), "old": old, "new": new, "change": change,
            "low": least, "high": best, "before_low": low, "before_high": high, "after_low": after_low,
            "after_high": after_high, "kappa_before": kappa[0], "kappa_after": kappa[1], "missing": missing,
            "answers_with_missing_verdicts": int(uneven.sum()), "on_one_side_only": alone}, both


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _verdicts(path: str, args, read=as_binary) -> list:
    rows = load_verdicts(path, args.map)
    named = [c for c in ("judge", "examinee", "run") if any(as_id(r.get(c)) for r in rows)]
    for n, r in enumerate(rows, 1):
        try:
            r["verdict"] = read(r.get("verdict"), args.threshold)
        except ValueError as exc:
            raise ValueError(f"{path} row {n}: {exc}") from None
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
                         "tell the rows apart. "
                         + ("If they were judged again in a later batch, keep one batch" if any(r.get("batch") for r in rows) else
                            "Add an examinee column if several systems answered, or a run column if one answered several times"))
    judges = sorted({r["judge"] for r in rows if "judge" in named})
    if args.judge:
        rows = [r for r in rows if r.get("judge") == args.judge]
        if not rows:
            raise ValueError(f"{path} has no judge {args.judge!r}; it has {judges}")
    elif len(judges) > 1 and not getattr(args, "all_judges", False):
        raise ValueError(f"{path} holds {len(judges)} judges: {judges}. Choose one with --judge"
                         + (", or take them together with --all-judges" if hasattr(args, "all_judges") else ""))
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
    column = _label_column({c for x in labels for c in x})
    blank = [x for x in labels if _plain(x.get(column)) is None] if column else []
    if 0 < len(blank) < len(labels):
        told = f"{len(blank)} of {len(labels)} labels are blank"
        if args.missing == "error":
            raise ValueError(f"{told}. The ones a person leaves blank are often the hard ones, and then the rest are no random "
                             "pick. Fill them in, or say --missing against to count each as not good, or --missing drop if nobody "
                             "looked at them")
        say(f"{told}: " + ("each counts as not good" if args.missing == "against" else "left out, as if nobody had looked at them"))
        labels = [{**x, column: "fail"} if _plain(x.get(column)) is None else x for x in labels
                  if args.missing == "against" or _plain(x.get(column)) is not None]
    results["blank_labels"], results["missing"] = len(blank), args.missing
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
    if args.judge and args.all_judges:
        raise ValueError("--judge takes one and --all-judges takes them all: choose")
    gates, golden = Gates({"--margin": args.margin, "--enough": args.enough}, args.monitor), load_rows(args.golden)
    read, labels = label_reader(golden, args.categories)
    if labels and args.threshold is not None:
        raise ValueError(f"--threshold turns a score into yes or no, and the golden set has other labels: {labels}")
    sides = [_verdicts(path, args, read) for path in (args.before, args.after)]
    r, both = uplift(golden, *sides, used, read, args.all_judges, args.missing)
    column = _label_column({c for g in golden for c in g})
    blank = sum(_plain(g.get(column)) is None for g in golden)
    if blank:
        say(f"{blank} of {len(golden)} golden rows have no answer yet: left out")
    r["labels"] = labels
    say(f"{r['n']} held-out items" + (f" with {r['answers']} answers" if r["answers"] > r["n"] else "") + (f", none of them among the {len(used)} used in the rewrite" if used else ""))
    if args.all_judges:
        r["judges"] = {when: sorted({str(x.get("judge")) for x in rows}) for when, rows in zip(("before", "after"), sides)}
        say(f"  judges: {len(r['judges']['before'])} before and {len(r['judges']['after'])} after, taken together. An item "
            "counts once, at the share of them that match")
    if args.missing == "drop" and r["on_one_side_only"]:
        say(f"  {r['on_one_side_only']} verdicts have no counterpart on the other side: left out")
    elif r["answers_with_missing_verdicts"]:
        say(f"  {r['answers_with_missing_verdicts']} answers have fewer verdicts on one side: what isn't there counts against the "
            "uplift")
    elif r["on_one_side_only"]:
        say(f"  {r['on_one_side_only']} verdicts have no counterpart on the other side: part of the change is who judged what")
    say(f"  matches the golden answer   before {r['old']:.1%}   after {r['new']:.1%}   change {r['change']:+.1%} "
        f"[{r['low']:+.1%}, {r['high']:+.1%}]")
    better, worse = ("put right", "now wrong") if set(both.to_numpy().ravel()) <= {0.0, 1.0} else ("better", "worse")
    say(f"  {r['wins']} items {better}, {r['losses']} {worse}   exact {p_text(r['p'])}")
    say(f"  kappa   before {r['kappa_before']:.3f}   after {r['kappa_after']:.3f}"
        + (f"   on {len(labels)} labels: {', '.join(labels)}" if labels else ""))
    enough, who = args.enough is not None and r["before_low"] >= args.enough, args.judge or (
        "all judges" if args.all_judges else "judge")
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
    p = Parser(prog="golden", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    shared = Parser(add_help=False)
    shared.add_argument("--judge", help="which judge, when the file holds several")
    shared.add_argument("--map", action="append", metavar="FIELD=COLUMN")
    shared.add_argument("--threshold", type=float, metavar="SCORE", help="read a numeric verdict as a pass at this score")
    shared.add_argument("--quiet", action="store_true")
    gated = Parser(add_help=False)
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
    c.add_argument("--missing", choices=["error", "against", "drop"], default="error",
                   help="what to do with a label left blank: count it as not good, or leave it out")
    c = sub.add_parser("uplift", parents=[shared, gated], help="agreement with the golden set, before and after")
    c.add_argument("--golden", required=True, metavar="FILE")
    c.add_argument("--before", required=True, metavar="FILE")
    c.add_argument("--after", required=True, metavar="FILE")
    c.add_argument("--used", metavar="FILE", help="the items that were used in the rewrite, to prove these were not")
    c.add_argument("--all-judges", action="store_true", help="take every judge or rater in the file together")
    c.add_argument("--missing", choices=["error", "against", "drop"], default="error",
                   help="what to do with a verdict that only one side has: count it against the uplift, or leave it out")
    c.add_argument("--categories", metavar="A,B,C", help="every label there is, if the golden set doesn't happen to use them all")
    c.add_argument("--margin", type=float, metavar="M", help="the uplift that has to be proven, e.g. 0.05")
    c.add_argument("--enough", type=float, metavar="RATE",
                   help="agreement before the fix at which no uplift is needed, as long as it is still there after")
    args = p.parse_args(argv)
    say = (lambda *a, **k: None) if args.quiet else print
    return {"pick": _pick, "truth": _truth, "uplift": _uplift}[args.command](args, say)


if __name__ == "__main__":
    sys.exit(main())
