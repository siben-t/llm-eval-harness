"""One page from any number of reports: what was measured, against which limit, and what to do.

    python judge_audit.py --pairwise p.jsonl --fail-position-bias 0.10 --json judge.json
    python golden.py truth --verdicts v.jsonl --labels l.csv --floor 0.80 --json truth.json
    python scorecard.py judge.json truth.json --title "Support bot, December sample" --out card.html

It reads the `readings` that every tool here writes, and those of annotation-qa-toolkit and
rl-env-qa. The page is a single file: no scripts, no fonts or images from elsewhere, nothing
to phone home. It prints on one sheet.

It adds no number of its own, and says nothing about who has checked it. The sign-off line
stays blank until someone gives a name with --signed.
"""

import argparse
import html
import json
import sys

from common import EXIT_OK, guarded, is_count, read_text, rounded

ORDER = ("blocked", "undefined", "not settled", "verified")
WORDS = {"blocked": "Blocked", "undefined": "Not measured", "not settled": "Not settled", "verified": "Verified"}

# What a failed check means, and the first thing to try. The longest name that fits wins.
ADVICE = {
    "position bias": ("It leans to one side of the page, whatever is written there.",
                      "Show every pair in both orders and count a win only when it holds both ways."),
    "flip rate": ("Its winner often changes when the two answers swap places.",
                  "Let it call a tie, or have it score each answer alone."),
    "self-preference": ("It favors answers from its own model family.",
                        "Give those comparisons to a judge from another family."),
    "wrong answers passed": ("It lets wrong answers through.",
                             "Put a failing example beside the criterion it misses, then measure on items held out."),
    "right answers failed": ("It turns good answers away.",
                             "Look for a format or wording it expects and the rubric never asked for."),
    "leniency to the strongest": ("It goes easier on the strongest model.",
                                  "Check it against human labels before ranking models with it."),
    "drift": ("Its error rate moved between the first batch and the last.",
              "Pin the judge's model version and recalibrate on a fresh sample."),
    "repeats itself": ("Asked the same thing twice, it changes its mind.",
                       "Set its temperature to 0, or take the majority of three."),
    "true pass rate": ("The number on the dashboard is the judge's, and the real one is out of bounds.",
                       "Quote the corrected rate until the judge is fixed."),
    "pass^": ("People who come back will see it fail.",
              "Start with the tasks that pass only sometimes: the agent can already do them."),
    "runs that call a forbidden tool": ("It used a tool it must not touch.",
                                        "Take the tool out of its reach. A line in the prompt is not a lock."),
    "kappa against the reference": ("The grader and a strict reading of the task part ways.",
                                    "Read the named disagreements: each one is a rule the grader lacks."),
    "failed runs it passes": ("The grader passes runs that did not do the job.",
                              "Grade the actions taken as well as the final text."),
    "good runs it fails": ("The grader turns good runs away.",
                           "Look for a phrase it insists on and the task never asked for."),
    "transcripts it must fail, passed": ("The grader passes work that was never done.",
                                         "Grade the actions taken as well as the final text."),
    "tasks it could not be probed on": ("Nobody knows how the grader does on them.",
                                        "Give each tool they need an example_args in the tool schema."),
    "valid transcripts, not passed": ("The grader rejects a run with nothing wrong in it.",
                                      "Fix this first: every score it gave is too low."),
    "transcripts that crash it": ("The grader falls over on input it will meet sooner or later.",
                                  "Make an empty or odd transcript a fail, not a crash."),
    "new minus old": ("The new one loses more than the margin allows.",
                      "Read the items that got worse before shipping it."),
    "agreement": ("The judge and the golden set part ways too often.",
                  "Read the items they differ on. Each one points at a criterion."),
    "uplift": ("The fix has not brought the gain agreed at the start.",
               "Go back to the items it still gets wrong. They point at the criterion."),
    "mean": ("The score itself is below the floor.", "Start with the lowest-scoring tasks."),
    "hackable graders": ("A policy in training will find these graders before it learns the task.",
                         "Fix each one, or take its tasks out."),
    "graders that crash": ("A crash in training is a lost rollout or a zero that nobody chose.",
                           "Make an odd output score 0."),
    "graders that fail the right answer": ("Nothing can pass these tasks.", "Fix the reference or the grader."),
    "graders that disagree with themselves": ("The policy would be trained on noise.",
                                              "Take the randomness out, or average several gradings."),
    "tasks that repeat another": ("Their signal counts twice.",
                                  "Keep one of each pair. Where the references differ, find out which is wrong."),
    "tasks that are also held out": ("The held-out score would measure memory.",
                                     "Take them out of training before the next run."),
    "tasks with no signal": ("Every rollout passes, or none does, so there is nothing to learn.",
                             "Check the reference first, then the difficulty."),
    "Krippendorff's alpha": ("The raters split more than the floor allows.",
                             "Settle the most disputed items with the raters, then rewrite the rule they expose."),
}


def advice(check: str) -> tuple:
    fits = [k for k in ADVICE if check.startswith(k)]
    return ADVICE[max(fits, key=len)] if fits else ("It is outside its limit.", "")


def load_report(path: str) -> dict:
    try:
        report = json.loads(read_text(path))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: not JSON ({exc.msg})") from None
    if not isinstance(report, dict) or not isinstance(report.get("readings"), list):
        raise ValueError(f"{path}: no readings in it. Use a report that one of the tools wrote with --json")
    return report


def number(x, r: dict) -> str:
    return "n/a" if x is None else f"{x:+.3f}".replace("-", "\u2212") if r.get("signed") else f"{x:.3f}"


def in_words(r: dict) -> str:
    """The limit, as a person would say it."""
    limit = f"{r['limit']:g}".replace("-", "\u2212")
    return {"floor": f"at least {limit}", "ceiling": "none" if r["limit"] == 0 else f"at most {limit}",
            "within": f"within \u00b1{limit}"}[r["kind"]]


def plot(r: dict) -> str:
    """The reading, its interval and the limit. Every row is turned so that right of the line
    is out of bounds, and the line falls at the same place in every row."""
    value, low, high, limit = (r.get(k) for k in ("value", "low", "high", "limit"))
    if value is None or low is None or high is None:
        return '<svg viewBox="0 0 200 20" aria-hidden="true"><path class="line" d="M100 0V20"/></svg>'
    if r["kind"] == "within":
        spans_zero = low <= 0 <= high
        value, low, high = abs(value), 0 if spans_zero else min(abs(low), abs(high)), max(abs(low), abs(high))
    turn = -1 if r["kind"] == "floor" else 1
    reach = max(abs(v - limit) for v in (value, low, high)) or 1
    x = [100 + 88 * turn * (v - limit) / reach for v in (low, value, high)]
    a, b = sorted((x[0], x[2]))
    beam = f'<path class="beam" d="M{a:.1f} 10H{b:.1f}"/>' if b - a > 0.5 else ""
    return (f'<svg viewBox="0 0 200 20" aria-hidden="true"><path class="line" d="M100 0V20"/>{beam}'
            f'<circle class="dot" cx="{x[1]:.1f}" cy="10" r="5"/></svg>')


def row(r: dict) -> str:
    e = html.escape
    n, unit = r.get("n"), e(r.get("unit") or "items")
    size = f"{n:,} {unit}" if n else ""
    span = "" if r.get("low") is None else f"{number(r['low'], r)} to {number(r['high'], r)}"
    read = number(r["value"], r) if r["state"] != "undefined" else "nothing to measure"
    if r["state"] == "undefined":
        span = ""
    elif is_count(r):
        read, span, size = f"{round(r['value'] * n):,} of {n:,}", "", unit
    return (f'<tr class="{r["state"].replace(" ", "-")}"><th scope="row">{e(r["check"][:1].upper() + r["check"][1:])} '
            f'<i>{e(r["subject"])}</i></th><td>{read}</td><td class="q">{span}</td><td class="q">{size}</td>'
            f'<td>{in_words(r)}</td><td class="plot">{plot(r)}</td><td class="state">{WORDS[r["state"]]}</td></tr>')


def next_steps(gated: list) -> list:
    """One line for each check that isn't verified, worst first."""
    out, seen = [], set()
    for r in gated:
        key = (r["check"], r["state"])
        if r["state"] == "verified" or key in seen:
            continue
        seen.add(key)
        who = [x["subject"] for x in gated if (x["check"], x["state"]) == key]
        names = who[0] if len(who) == 1 else ", ".join(who[:-1]) + " and " + who[-1]
        title = f"{r['check'][:1].upper() + r['check'][1:]}: {names}"
        if r["state"] == "blocked" and len(who) == 1 and r.get("note"):
            title += f" ({r['note']})"
        if r["state"] == "blocked":
            meaning, action = advice(r["check"])
            text = f"{meaning} {action}".strip()
        elif r["state"] == "undefined":
            text = f"Nothing to measure{': ' + r['note'] if r.get('note') else ''}. That is not a pass."
        elif r.get("note"):
            text = f"Not proven either way: {r['note']}."
        else:
            need = r.get("to_settle") or r.get("items_to_settle")
            unit = r.get("unit") or "items"
            text = f"Inside the limit, and {r['n']:,} {unit} can't prove it." if r.get("n") else \
                "Inside the limit, and the sample can't prove it."
            if len(who) == 1 and need:
                text += f" About {rounded(need):,} would." if need < 50 * (r.get("n") or 1) else \
                    " It sits on the limit, so a bigger sample won't help."
        out.append((title, text))
    return out


CSS = """
:root{--ink:#0B0E2A;--paper:#FBFAF6;--mute:#5C6280;--line:#DEDBD0;--gold:#F5C518;--red:#A3260F;--deep:#7A5200;--ok:#1D5B3A}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--paper);color:var(--ink);font:400 14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
 -webkit-print-color-adjust:exact;print-color-adjust:exact}
main{max-width:7.6in;margin:0 auto;padding:.5in 16px}
h1,h2,.big{font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;font-weight:400}
h1{font-size:27px;line-height:1.15;margin-top:4px;text-wrap:balance}
h2{font-size:17px;margin:20px 0 6px}
small{display:block;font-size:12px;color:var(--mute);font-weight:400}
header{display:flex;justify-content:space-between;gap:24px;align-items:flex-end;border-bottom:1.5px solid var(--ink);padding-bottom:12px}
header p{font-size:13px;color:var(--mute)}header .r{text-align:right;flex:none}header b{color:var(--ink);font-weight:600}
.call{display:flex;flex-wrap:wrap;gap:8px 28px;align-items:baseline;margin:14px 0 4px}
.big{font-size:30px;line-height:1.1}
.call p{flex:1 1 300px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px}
thead th{white-space:nowrap;font-size:12px;color:var(--mute);font-weight:400;text-align:left;padding:8px 10px 4px 0;border-bottom:1px solid var(--line);vertical-align:bottom}
tbody th,tbody td{text-align:left;font-weight:400;padding:6px 10px 6px 0;border-bottom:1px solid var(--line)}
tbody td{white-space:nowrap}tbody th{overflow-wrap:anywhere}
i{font-style:normal;color:var(--mute)}.q{color:var(--mute)}.plot{width:17%}
.state,thead th:last-child{text-align:right;padding-right:0}.state{font-weight:600}
svg{display:block;width:100%;height:16px;overflow:visible}
.line{stroke:var(--ink);stroke-width:1.2;fill:none}.beam{stroke:var(--mute);stroke-width:3;stroke-linecap:round;fill:none}
.dot{fill:var(--gold);stroke:var(--ink);stroke-width:1.3}
.blocked .state,.undefined .state{color:var(--red)}.not-settled .state{color:var(--deep)}.verified .state{color:var(--ok)}
ol{list-style:none}ol li{padding:5px 0;border-bottom:1px solid var(--line)}ol b{font-weight:600}
.rest{color:var(--mute);font-size:12.5px}.rest b{color:var(--ink);font-weight:500}
.sign{display:flex;gap:28px;margin-top:26px}.sign div{flex:2;border-top:1px solid var(--ink);padding-top:4px;font-size:12px;color:var(--mute)}
.sign div+div{flex:1}.sign strong{display:block;color:var(--ink);font-size:15px;font-weight:400;margin-top:-27px;height:23px}
footer{margin-top:14px;font-size:11px;color:var(--mute);overflow-wrap:anywhere}
@media (max-width:640px){header{display:block}header .r{text-align:left;margin-top:8px}
 thead{display:none}tbody tr{display:grid;grid-template-columns:auto 1fr auto;gap:2px 12px;border-bottom:1px solid var(--line);padding:9px 0}
 tbody th,tbody td{border:0;padding:0}tbody th{grid-column:1/3}.state{grid-column:3;grid-row:1}.plot{grid-column:1/-1;width:auto}}
@page{size:letter;margin:.45in .5in}
@media print{body{background:#fff;font-size:12px;line-height:1.4}main{padding:0;max-width:none}h1{font-size:23px}.big{font-size:25px}
 table{font-size:12px}tbody th,tbody td{padding:4px 9px 4px 0}ol li{padding:3px 0}h2{font-size:15px;margin:12px 0 3px}
 tr,li,.sign{break-inside:avoid}.rest{font-size:11px}.sign{margin-top:30px}footer{font-size:9.5px;margin-top:10px}}
"""


def build(reports: list, title: str, stage: str = "", date: str = "", by: str = "", signed: str = "") -> str:
    e = html.escape
    readings = [r for report in reports for r in report["readings"]]
    gated = sorted((r for r in readings if r.get("limit") is not None), key=lambda r: ORDER.index(r["state"]))
    if not gated:
        raise ValueError("no reading has a limit, so there is nothing to call. Set limits with the --fail options")
    tally = {s: sum(r["state"] == s for r in gated) for s in ORDER}
    worst = next(s for s in ORDER if tally[s])
    counts = ", ".join(f"{n} {WORDS[s].lower()}" for s, n in tally.items() if n)
    call = {"blocked": "Don't act on this score yet.", "undefined": "Part of this could not be measured.",
            "not settled": "Nothing is out of bounds, and the sample is too small to prove it.",
            "verified": "Every reading is inside its limit, interval and all."}[worst]
    truth = next(((r, s) for r in readings if r["check"] == "true pass rate" for s in readings
                  if s["check"] == "pass rate the judge reports" and s["subject"] == r["subject"]), None)
    if truth and truth[0]["value"] is not None:
        r, s = truth
        call = (f"The judge says {s['value']:.0%}. It is really about {r['value']:.0%}, and the 95% interval runs "
                f"from {r['low']:.0%} to {r['high']:.0%}. {call}")

    shown = gated if len(gated) <= 14 else [r for r in gated if r["state"] != "verified"][:14] or gated[:14]
    left = [r for r in gated if r not in shown]
    also = "" if not left else ('<p class="rest">Not shown: '
                                + ", ".join(f"{sum(r['state'] == s for r in left)} {WORDS[s].lower()}" for s in ORDER
                                            if any(r["state"] == s for r in left)) + ".</p>")
    steps = next_steps(gated)
    others = {}                                 # by check; a plain count of zero is no news
    for r in readings:
        if r.get("limit") is None and r.get("value") is not None and not (is_count(r) and r["value"] == 0):
            said = f"{round(r['value'] * r['n']):,} of {r['n']:,}" if is_count(r) else number(r["value"], r)
            others.setdefault(r["check"], []).append(f"{e(r['subject'])} <b>{said}</b>")
    rest = "" if not others else ('<h2>Measured, no limit set</h2><p class="rest">' + ". ".join(
        f"{e(check[:1].upper() + check[1:])}: " + ", ".join(found[:6]) + (f" and {len(found) - 6} more" if len(found) > 6 else "")
        for check, found in others.items()) + ".</p>")
    tools, files = {}, {}
    for report in reports:
        made = report.get("made_by") or {}
        if made.get("tool"):
            tools[made["tool"]] = made.get("version", "")
        files.update(made.get("inputs") or {})
    made = "Computed by " + " and ".join(f"{e(t)} {e(v)}".strip() for t, v in tools.items()) + ". " if tools else ""
    prints = ("Data, by SHA-256: " + ", ".join(f"{e(f)} {h[:12]}" for f, h in files.items()) + ". ") if files else ""
    right = "".join(f"<p>{x}</p>" for x in (e(stage), e(date), f"<b>{e(by)}</b>" if by else "") if x)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(title)}: Statistical Scorecard</title><style>{CSS}</style></head><body><main>
<header><div><p>Statistical Scorecard</p><h1>{e(title)}</h1></div><div class="r">{right}</div></header>
<div class="call"><span class="big">{WORDS[worst]}</span><p>{e(call)} <small>{len(gated)} gated reading{'s' if len(gated) > 1 else ''}: {counts}.</small></p></div>
<table><thead><tr><th scope="col">Check</th><th scope="col">Reading</th><th scope="col">95% interval</th><th scope="col">Sample</th><th scope="col">Limit</th><th scope="col">Right of line is out</th><th scope="col">Call</th></tr></thead>
<tbody>{''.join(row(r) for r in shown)}</tbody></table>{also}
{'<h2>What to do</h2><ol>' + ''.join(f'<li><b>{e(t)}.</b> {e(x)}</li>' for t, x in steps[:7]) + '</ol>' if steps else ''}
{rest}
<div class="sign"><div><strong>{e(signed)}</strong>Signed off by</div><div><strong></strong>Date</div></div>
<footer>Verified: the whole interval is inside the limit. Not settled: the estimate is inside and the interval isn't. Blocked: the estimate is outside. Each plot has its own scale. {made}{prints}</footer>
</main></body></html>
"""


@guarded
def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="scorecard", description=__doc__.split("\n\n")[0])
    p.add_argument("reports", nargs="+", metavar="JSON")
    p.add_argument("--title", required=True, help="what was measured, e.g. \"Support bot, December sample\"")
    p.add_argument("--stage", default="", help="e.g. \"As found\" or \"As left\"")
    p.add_argument("--date", default="")
    p.add_argument("--by", default="", metavar="NAME", help="who prepared it")
    p.add_argument("--signed", default="", metavar="NAME", help="who has read it and signs it off")
    p.add_argument("--out", required=True, metavar="HTML")
    args = p.parse_args(argv)
    page = build([load_report(f) for f in args.reports], args.title, args.stage, args.date, args.by, args.signed)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    print(f"Wrote {args.out}" + ("" if args.signed else " (not signed)"))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
