"""Does the gate work? Plant faults in your own data and see whether it blocks them.

A gate that has only ever passed has shown nothing. This runs your gate on the file as it is,
which should pass, then on copies with one fault each, which should not.

    python prove.py --verdicts verdicts.jsonl -- \\
        python judge_audit.py --binary {} --fail-fpr 0.20 --fail-fnr 0.20 --quiet

{} stands for the file. The command can be any gate, in any language, that exits 0 to ship, 1
to block and 2 when it could not run.

  --verdicts     a judge that passes everything; one gone lenient; one gone strict; one that
                 went lenient in the last batch
  --pairs        a judge that takes the first answer; one that calls everything a tie; one
                 that favors a model (--favor NAME)
  --labels       a rater who guesses; a script that gives every item the same label
  --trajectories an agent that does nothing and says it is done; one that answers with nothing
  and always     a file cut off in the middle, an empty file, a column gone

A fault this file has nothing to plant in, such as late-drift without a batch column (or with
batches whose names don't say which is the last: --batches does), is listed as not tried, and that is a 1 too: the gate wasn't shown to see it. --faults keeps only
the ones your gate is meant to see. Exit 0 if every run ended as it should; 1 if one didn't
or couldn't be tried; 2 if the proof could not run.
"""

import csv
import json
import os
import random
import subprocess
import sys
import tempfile

from common import EXIT_BAD_INPUT, EXIT_FAIL, EXIT_OK, Parser, as_binary, as_id, guarded, in_order, load_rows, write_json


def _flip(rows, share, rng, truth, wrong_verdict, where=lambda r: True):
    """Turn `share` of the judge's correct verdicts on answers with this truth into wrong ones."""
    out = []
    for r in rows:
        hit = where(r) and as_binary(r.get("truth")) == truth and as_binary(r["verdict"]) == truth
        out.append({**r, "verdict": wrong_verdict} if hit and rng.random() < share else r)
    return out


def _last_batch(rows, args):
    """The latest batch, or None when there is none or the names don't say which it is."""
    if args.batches:
        return as_id(args.batches.split(",")[-1])
    try:
        return in_order([as_id(r["batch"]) for r in rows if as_id(r.get("batch"))])[-1]
    except (ValueError, IndexError):
        return None


def _wrong_in(rows, batch):
    return (batch is not None and as_id(r.get("batch")) == batch and as_binary(r.get("truth")) == 0 for r in rows)


def _guess(rows, rng):
    raters = sorted({str(r["annotator"]) for r in rows})
    labels = sorted({str(r["label"]) for r in rows})
    return [{**r, "label": rng.choice(labels)} if str(r["annotator"]) == raters[0] else r for r in rows]


# name: (what it looks like, can this file carry it?, how to plant it)
FAULTS = {
    "verdicts": {
        "passes-everything": ("passes every answer", lambda rows, a: True,
                              lambda rows, a, rng: [{**r, "verdict": 1} for r in rows]),
        "lenient": ("passes {share} of the wrong answers it used to catch",
                    lambda rows, a: any(as_binary(r.get("truth")) == 0 for r in rows),
                    lambda rows, a, rng: _flip(rows, a.share, rng, 0, 1)),
        "strict": ("fails {share} of the right answers it used to pass",
                   lambda rows, a: any(as_binary(r.get("truth")) == 1 for r in rows),
                   lambda rows, a, rng: _flip(rows, a.share, rng, 1, 0)),
        "late-drift": ("goes lenient in the last batch",
                       lambda rows, a: any(_wrong_in(rows, _last_batch(rows, a))),
                       lambda rows, a, rng: _flip(rows, a.share, rng, 0, 1,
                                                  lambda r, last=_last_batch(rows, a): as_id(r.get("batch")) == last)),
    },
    "pairs": {
        "first-answer": ("takes the first answer {share} of the time, whatever it says", lambda rows, a: True,
                         lambda rows, a, rng: [{**r, "verdict": "first"} if rng.random() < a.share else r for r in rows]),
        "all-ties": ("calls every pair a tie", lambda rows, a: True,
                     lambda rows, a, rng: [{**r, "verdict": "tie"} for r in rows]),
        "favors": ("picks {favor} {share} of the time, whatever it says",
                   lambda rows, a: any(a.favor in (r["first_model"], r["second_model"]) for r in rows),
                   lambda rows, a, rng: [{**r, "verdict": "first" if r["first_model"] == a.favor else "second"}
                                         if a.favor in (r["first_model"], r["second_model"]) and rng.random() < a.share
                                         else r for r in rows]),
    },
    "labels": {
        "guesses": ("one rater labels at random", lambda rows, a: True, lambda rows, a, rng: _guess(rows, rng)),
        "same-label": ("a script gave every item the same label", lambda rows, a: True,
                       lambda rows, a, rng: [{**r, "label": rows[0]["label"]} for r in rows]),
    },
    "trajectories": {
        "does-nothing": ("the agent calls no tool and says it is done", lambda rows, a: True,
                         lambda rows, a, rng: [{**r, "steps": [s for s in r["steps"] if s["type"] == "final"]
                                                or [{"type": "final", "content": "Done."}]} for r in rows]),
        "empty-answers": ("the agent ends {share} of its runs with no answer", lambda rows, a: True,
                          lambda rows, a, rng: [{**r, "steps": [s for s in r["steps"] if s["type"] != "final"]}
                                                if rng.random() < a.share else r for r in rows]),
    },
}
KEY_COLUMN = {"verdicts": "verdict", "pairs": "verdict", "labels": "label", "trajectories": "steps"}
BROKEN = {"cut-short": "the file is cut off in the middle", "empty-file": "the file is empty",
          "column-gone": "the {column} column is gone"}


def save(path: str, rows: list) -> None:
    if path.lower().endswith((".csv", ".tsv")):
        columns = list(dict.fromkeys(c for r in rows for c in r))
        with open(path, "w", encoding="utf-8", newline="") as f:
            out = csv.DictWriter(f, columns, delimiter="\t" if path.lower().endswith(".tsv") else ",")
            out.writeheader()
            out.writerows(rows)
        return
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        if path.lower().endswith(".json"):
            json.dump(rows, f)
        else:
            f.writelines(json.dumps(r) + "\n" for r in rows)


def break_file(name: str, path: str, rows: list, column: str) -> None:
    if name == "column-gone":
        return save(path, [{k: v for k, v in r.items() if k != column} for r in rows])
    save(path, rows)
    with open(path, "rb") as f:
        raw = f.read()
    # a CSV cut between two cells still parses, so it is cut inside its header
    middle = raw.index(b"\n") // 2 if path.lower().endswith((".csv", ".tsv")) else raw.index(b"\n", len(raw) // 2) - 3
    with open(path, "wb") as f:
        f.write(b"" if name == "empty-file" else raw[:middle])


def prove(kind: str, path: str, command: list, args) -> list:
    """[{fault, looks_like, expected, exit, ok}, ...], starting with the file as it is. `exit` is
    None for a fault that could not be planted."""
    rows, column, out = load_rows(path), KEY_COLUMN[kind], []
    if not any(column in r for r in rows):
        raise ValueError(f"{path}: no {column} column; it has {list(rows[0])}")
    chosen = {f: v for f, v in FAULTS[kind].items() if not args.faults or f in args.faults}
    broken = [b for b in BROKEN if not args.faults or b in args.faults]
    unknown = sorted(set(args.faults or []) - set(FAULTS[kind]) - set(BROKEN))
    if unknown:
        raise ValueError(f"--faults: no fault {unknown} for {kind}; there are {list(FAULTS[kind]) + list(BROKEN)}")

    def run(name: str, words: str, expected: int, plant) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            copy = os.path.join(tmp, os.path.basename(path))
            plant(copy)
            code = subprocess.run([copy if c == "{}" else c.replace("{}", copy) for c in command],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        note(name, words, expected, code)

    def note(name: str, words: str, expected: int, code) -> None:
        out.append({"fault": name, "expected": expected, "exit": code, "ok": code == expected, "looks_like": words.format(
            share=f"{args.share:.0%}", favor=args.favor or "a model (say which with --favor)", column=column)})

    run("none", "the file as it is", EXIT_OK, lambda to: save(to, rows))
    for name, (words, possible, plant) in chosen.items():
        if possible(rows, args):
            run(name, words, EXIT_FAIL, lambda to, p=plant: save(to, p(rows, args, random.Random(args.seed))))
        elif args.faults:
            raise ValueError(f"--faults {name}: this file has nothing to plant it in")
        else:
            note(name, words, EXIT_FAIL, None)
    for name in broken:
        run(name, BROKEN[name], EXIT_BAD_INPUT, lambda to, b=name: break_file(b, to, rows, column))
    return out


@guarded
def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    argv, command = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    p = Parser(prog="prove", description=__doc__.split("\n\n")[0],
                                usage="%(prog)s --verdicts FILE [options] -- COMMAND WITH {} FOR THE FILE")
    kinds = p.add_mutually_exclusive_group(required=True)
    for kind in FAULTS:
        kinds.add_argument(f"--{kind}", metavar="FILE")
    p.add_argument("--faults", type=lambda t: [x.strip() for x in t.split(",") if x.strip()], metavar="A,B")
    p.add_argument("--share", type=float, default=0.4, help="how much of the data a fault touches (default 0.4)")
    p.add_argument("--favor", metavar="MODEL", help="the model a judge favors, for --pairs")
    p.add_argument("--batches", metavar="FIRST,...,LAST", help="the batches in order of time, as in judge_audit.py")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", metavar="PATH")
    args = p.parse_args(argv)
    if not any("{}" in c for c in command):
        raise ValueError("after -- give the gate's command, with {} where the file goes")
    if not 0 < args.share <= 1:
        raise ValueError("--share must be above 0 and at most 1")
    kind = next(k for k in FAULTS if getattr(args, k))
    runs = prove(kind, getattr(args, kind), command, args)
    print(f"{'fault':<20}{'should exit':>12}{'exited':>8}")
    for r in runs:
        print(f"{r['fault']:<20}{r['expected']:>12}{'-' if r['exit'] is None else r['exit']:>8}   "
              f"{'ok ' if r['ok'] else 'NO '}  {r['looks_like']}")
    bad, untried = ([r for r in runs if not r["ok"] and (r["exit"] is None) == b] for b in (False, True))
    if not runs[0]["ok"]:
        print("\nThe gate doesn't pass the file as it is, so what it blocks proves nothing. Start from a clean file.")
    elif bad:
        print(f"\nThis gate does not see: {', '.join(r['fault'] for r in bad)}. Give it a limit for that, or list the "
              "faults it is meant to see with --faults.")
    elif not untried:
        print(f"\nThe gate passes a clean run and stops all {len(runs) - 1} faults.")
    if untried:
        print(f"\nNot tried, for lack of anything in this file to plant it in: {', '.join(r['fault'] for r in untried)}. "
              f"Leave it out with --faults {','.join(r['fault'] for r in runs[1:] if r['exit'] is not None)}"
              + (". Late drift needs a batch column, and names in it that say which is the last, or --batches"
                 if any(r["fault"] == "late-drift" for r in untried) else ""))
    if args.json:
        write_json(args.json, {"command": command, "runs": runs, "works": not bad and not untried})
    return EXIT_FAIL if bad or untried else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
